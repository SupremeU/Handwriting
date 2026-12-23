import contextlib
import os
from itertools import islice

import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm

from parse_config import cfg
from utils.util import save_images


class Trainer:
    def __init__(
        self,
        diffusion,
        model,
        optimizer,
        train_loader,
        valid_loader,
        sampler,
        logs,
        logger,
        device,
        start_epoch=0,
        start_batch=0,
        global_step=0,
    ):
        self.diffusion = diffusion
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.sampler = sampler
        self.model_dir = logs["model"]
        self.sample_dir = logs["sample"]
        self.logger = logger
        self.device = device
        self.start_epoch = start_epoch
        self.start_batch = start_batch
        self.global_step = global_step
        self.last_saved_step = -1
        self.gradient_accumulation_steps = max(
            1, int(cfg.train.get("gradient_accumulation_steps", 1))
        )
        self.checkpoint_interval_steps = int(
            cfg.train.get("checkpoint_interval_steps", 0)
        )

    def _train_step(self, batch, loss_scale=1.0):
        images, _, _, _, _, _, _, meta = batch
        images = images.to(self.device, non_blocking=True)
        boxes = meta["obj_bbox"].to(self.device, non_blocking=True)
        classes = meta["obj_class"].to(self.device, non_blocking=True)
        valid = meta["is_valid_obj"].to(self.device, non_blocking=True)

        timesteps = self.diffusion.sample_timesteps(images.shape[0])
        noisy_images, noise = self.diffusion.noise_images(images, timesteps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted_noise = self.model(
                noisy_images, timesteps, boxes, classes, valid
            )
            loss = F.mse_loss(predicted_noise, noise)

        (loss * loss_scale).backward()
        return loss.detach()

    def _optimizer_step(self, gradient_scale=1.0):
        if gradient_scale != 1.0:
            for group in self.optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.mul_(gradient_scale)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _save_checkpoint(self, epoch, batch_offset):
        checkpoint = {
            "model": self.model.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "batch_offset": batch_offset,
            "global_step": self.global_step,
        }
        path = os.path.join(self.model_dir, "latest.pt")
        tmp_path = path + ".tmp"
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
        self.logger.info(
            f"Step {self.global_step}: saved checkpoint to {path} "
            f"(epoch {epoch + 1}, batch {batch_offset})"
        )

    @torch.no_grad()
    def _validate(self, epoch, step=None):
        for batch in islice(self.valid_loader, cfg.test.validation_batches):
            images, _, _, _, _, _, names, meta = batch
            images = images.to(self.device, non_blocking=True)
            boxes = meta["obj_bbox"].to(self.device, non_blocking=True)
            classes = meta["obj_class"].to(self.device, non_blocking=True)
            valid = meta["is_valid_obj"].to(self.device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                samples = self.diffusion.sample(
                    self.model.module,
                    torch.randn_like(images),
                    boxes,
                    classes,
                    valid,
                    sampling_steps=cfg.test.validation_sampling_steps,
                )
            for sample, name in zip(samples, names):
                if step is not None:
                    filename = f"epoch-{epoch}-step-{step}-{name}.png"
                else:
                    filename = f"epoch-{epoch}-{name}.png"
                path = os.path.join(self.sample_dir, filename)
                save_images(sample.unsqueeze(0), path)

    def train(self):
        rank = dist.get_rank()
        accumulation_steps = self.gradient_accumulation_steps
        for epoch in range(self.start_epoch, cfg.solver.epochs):
            self.sampler.set_epoch(epoch)
            loader = (
                tqdm(self.train_loader, dynamic_ncols=True, desc=f"Epoch {epoch + 1}")
                if rank == 0
                else self.train_loader
            )

            self.optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            processed_batches = 0
            pending = 0
            num_batches = len(self.train_loader)
            start_index = self.start_batch if epoch == self.start_epoch else 0
            batches = enumerate(loader)
            if start_index:
                batches = islice(batches, start_index, None)
            for batch_index, batch in batches:
                is_last_batch = batch_index + 1 == num_batches
                use_no_sync = (
                    pending + 1 < accumulation_steps
                    and not is_last_batch
                    and hasattr(self.model, "no_sync")
                )
                sync_context = (
                    self.model.no_sync()
                    if use_no_sync
                    else contextlib.nullcontext()
                )
                with sync_context:
                    loss = self._train_step(
                        batch, loss_scale=1.0 / accumulation_steps
                    )
                total_loss += loss.item()
                processed_batches += 1
                pending += 1

                if pending == accumulation_steps or is_last_batch:
                    # The final window of an epoch may hold fewer micro-batches.
                    gradient_scale = (
                        accumulation_steps / pending
                        if pending < accumulation_steps
                        else 1.0
                    )
                    self._optimizer_step(gradient_scale)
                    self.global_step += 1
                    pending = 0

                    interval = self.checkpoint_interval_steps
                    if interval > 0 and self.global_step % interval == 0:
                        if rank == 0:
                            self._save_checkpoint(epoch, batch_index + 1)
                            self._validate(epoch + 1, self.global_step)
                        self.last_saved_step = self.global_step
                        dist.barrier()

                if rank == 0:
                    loader.set_postfix(
                        loss=f"{loss.item():.6f}", step=self.global_step
                    )

            metrics = torch.tensor(
                (total_loss, max(processed_batches, 1)), device=self.device
            )
            dist.all_reduce(metrics)
            self.logger.info(
                f"Epoch {epoch + 1}: loss={metrics[0].item() / metrics[1].item():.6f}"
            )

            if self.last_saved_step != self.global_step:
                if rank == 0:
                    self._save_checkpoint(epoch, num_batches)
                self.last_saved_step = self.global_step
                dist.barrier()
            if (epoch + 1) % cfg.train.validate_epochs == 0:
                if rank == 0:
                    self._validate(epoch + 1, self.global_step)
                dist.barrier()

        self.logger.info("Done")
