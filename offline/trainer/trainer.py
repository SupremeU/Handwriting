import contextlib
import os
from itertools import islice

import torch
import torch.distributed as dist
from tqdm import tqdm

from parse_config import cfg
from utils.util import normalize_mean_std, reNormalize_img, save_images, to_device


class Trainer:
    def __init__(
        self,
        diffusion,
        model,
        vae,
        criterion,
        optimizer,
        train_loader,
        valid_loader,
        train_sampler,
        logs,
        logger,
        device,
        start_epoch=0,
        batch_offset=0,
        global_step=0,
    ):
        self.diffusion = diffusion
        self.model = model
        self.vae = vae
        self.recon_criterion = criterion["recon"]
        self.percep_criterion = criterion["vgg"]
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.train_sampler = train_sampler
        self.model_dir = logs["model"]
        self.sample_dir = logs["sample"]
        self.logger = logger
        self.device = device
        self.start_epoch = start_epoch
        self.batch_offset = batch_offset
        self.global_step = global_step
        self.use_bf16 = cfg.train.precision == "bf16"

    def _train_step(self, data, loss_scale):
        data = to_device(data, self.device)
        images = data["target_imgs"]
        target_images = data["nonorm_target_images"]

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            with torch.no_grad():
                latents = self.vae.encode(images).latent_dist.sample()
                latents = latents * self.vae.config.scaling_factor

            timesteps = self.diffusion.sample_timesteps(images.shape[0])
            noisy_latents, noise = self.diffusion.noise_images(latents, timesteps)
            predicted_noise = self.model(
                noisy_latents,
                timesteps,
                data["style_imgs"],
                data["target_chars"],
                data["style_chars"],
            )

            predicted_latents = self.diffusion.predict_start_from_noise(
                noisy_latents, timesteps, predicted_noise
            )
            predicted_images = self.vae.decode(
                predicted_latents / self.vae.config.scaling_factor
            ).sample
            predicted_images = normalize_mean_std(reNormalize_img(predicted_images))
            target_images = normalize_mean_std(target_images)

            perceptual_loss = self.percep_criterion(
                predicted_images, target_images
            )
            reconstruction_loss = self.recon_criterion(predicted_noise, noise)
            loss = reconstruction_loss + 0.01 * perceptual_loss

        (loss * loss_scale).backward()
        return loss.detach(), reconstruction_loss.detach(), perceptual_loss.detach()

    def _optimizer_step(self):
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1

    def _save_checkpoint(self, epoch, batch_offset):
        if dist.get_rank() != 0:
            return

        model = self.model.module if hasattr(self.model, "module") else self.model
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "batch_offset": batch_offset,
            "global_step": self.global_step,
        }
        checkpoint_path = os.path.join(self.model_dir, "latest.pt")
        temporary_path = checkpoint_path + ".tmp"
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, checkpoint_path)
        self.logger.info(
            "Step %d: saved checkpoint to %s (checkpoint epoch=%d, batch=%d)",
            self.global_step,
            checkpoint_path,
            epoch,
            batch_offset,
        )

    @torch.no_grad()
    def _validate(self, epoch):
        if dist.get_rank() != 0 or self.valid_loader is None:
            return

        model = self.model.module if hasattr(self.model, "module") else self.model
        model.eval()
        self.vae.eval()
        iterator = islice(self.valid_loader, cfg.test.validation_batches)
        for data in tqdm(iterator, total=cfg.test.validation_batches, desc="Validating"):
            data = to_device(data, self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                predictions = self.diffusion.sample(
                    model,
                    vae=self.vae,
                    style_imgs=data["style_imgs"],
                    target_chars=data["target_chars"],
                    style_chars=data["style_chars"],
                    sampling_steps=cfg.test.validation_sampling_steps,
                )

            targets = reNormalize_img(data["target_imgs"])
            for index, prediction in enumerate(predictions):
                filename = (
                    f"step-{self.global_step}-epoch-{epoch + 1}-"
                    f"{data['writers'][index].item()}-{data['target_chars'][index]}.png"
                )
                save_images(
                    prediction.unsqueeze(0),
                    os.path.join(self.sample_dir, filename),
                    originals=targets[index].unsqueeze(0),
                )
        model.train()

    def train(self):
        accumulation_steps = cfg.train.gradient_accumulation_steps
        checkpoint_interval = cfg.train.checkpoint_interval_steps
        self.optimizer.zero_grad(set_to_none=True)

        for epoch in range(self.start_epoch, cfg.solver.epochs):
            self.train_sampler.set_epoch(epoch)
            start_batch = self.batch_offset if epoch == self.start_epoch else 0
            batches = islice(self.train_loader, start_batch, None)
            batches = enumerate(batches, start=start_batch)

            if dist.get_rank() == 0:
                progress = tqdm(
                    batches,
                    total=len(self.train_loader),
                    initial=start_batch,
                    desc=f"Epoch {epoch + 1}",
                    dynamic_ncols=True,
                )
            else:
                progress = batches

            self.model.train()
            local_loss = torch.zeros(2, device=self.device)
            accumulation_count = 0
            group_size = accumulation_steps

            for batch_index, data in progress:
                if accumulation_count == 0:
                    group_size = min(
                        accumulation_steps, len(self.train_loader) - batch_index
                    )
                accumulation_count += 1
                should_step = accumulation_count == group_size
                sync_context = (
                    contextlib.nullcontext()
                    if should_step
                    else self.model.no_sync()
                )

                with sync_context:
                    loss, reconstruction_loss, perceptual_loss = self._train_step(
                        data, 1.0 / group_size
                    )

                local_loss[0] += loss
                local_loss[1] += 1
                if should_step:
                    self._optimizer_step()
                    accumulation_count = 0

                    if dist.get_rank() == 0:
                        progress.set_postfix(
                            loss=f"{loss.item():.6f}",
                            recon=f"{reconstruction_loss.item():.6f}",
                            percep=f"{perceptual_loss.item():.6f}",
                            step=self.global_step,
                        )

                    if self.global_step % checkpoint_interval == 0:
                        self._save_checkpoint(epoch, batch_index + 1)
                        self._validate(epoch)
                        dist.barrier()

            if hasattr(progress, "close"):
                progress.close()

            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            average_loss = (local_loss[0] / local_loss[1]).item()
            self.logger.info(
                "Epoch %d/%d - average loss: %.6f",
                epoch + 1,
                cfg.solver.epochs,
                average_loss,
            )

            self.batch_offset = 0
            self._save_checkpoint(epoch + 1, 0)
            if (epoch + 1) % cfg.train.validate_epochs == 0:
                self._validate(epoch)
            dist.barrier()

        self.logger.info("Done")
