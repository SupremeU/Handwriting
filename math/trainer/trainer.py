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
        process,
        model,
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
        self.process = process
        self.model = model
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

    def _train_step(self, batch, loss_scale):
        images, _, _, _, _, _, _, meta = batch
        images = images.to(self.device, non_blocking=True)
        boxes = meta["obj_bbox"].to(self.device, non_blocking=True)
        classes = meta["obj_class"].to(self.device, non_blocking=True)
        valid = meta["is_valid_obj"].to(self.device, non_blocking=True)

        timesteps = self.process.sample_timesteps(images.shape[0])
        noisy_images, noise = self.process.noise_images(images, timesteps)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.use_bf16
        ):
            prediction = self.model(
                noisy_images, timesteps, boxes, classes, valid
            )
            target = self.process.training_target(
                images, noise, timesteps
            )
            loss = F.mse_loss(prediction, target)

        (loss * loss_scale).backward()
        return loss.detach()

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
            "gradient_accumulation_steps": (
                cfg.train.gradient_accumulation_steps
            ),
            "prediction_type": "flow_matching",
            "flow_convention": self.process.checkpoint_convention,
            "image_size": cfg.data_loader.image_size,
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
        batches = islice(self.valid_loader, cfg.test.validation_batches)
        for batch in tqdm(
            batches,
            total=cfg.test.validation_batches,
            desc="Validating",
        ):
            images, _, _, _, _, _, names, meta = batch
            images = images.to(self.device, non_blocking=True)
            boxes = meta["obj_bbox"].to(self.device, non_blocking=True)
            classes = meta["obj_class"].to(self.device, non_blocking=True)
            valid = meta["is_valid_obj"].to(self.device, non_blocking=True)

            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                samples = self.process.sample(
                    model,
                    torch.randn_like(images),
                    boxes,
                    classes,
                    valid,
                    sampling_steps=cfg.test.validation_sampling_steps,
                )
            targets = (images / 2 + 0.5).clamp(0, 1)
            for sample, target, name in zip(samples, targets, names):
                filename = (
                    f"step-{self.global_step}-epoch-{epoch + 1}-{name}.png"
                )
                save_images(
                    sample.unsqueeze(0),
                    os.path.join(self.sample_dir, filename),
                    originals=target.unsqueeze(0),
                )
        model.train()

    def train(self):
        accumulation_steps = cfg.train.gradient_accumulation_steps
        checkpoint_interval = cfg.train.checkpoint_interval_steps
        self.optimizer.zero_grad(set_to_none=True)

        for epoch in range(self.start_epoch, cfg.solver.epochs):
            self.train_sampler.set_epoch(epoch)
            start_batch = self.batch_offset if epoch == self.start_epoch else 0
            self.train_sampler.set_start_batch(start_batch)
            total_batches = start_batch + len(self.train_loader)
            batches = enumerate(self.train_loader, start=start_batch)

            if dist.get_rank() == 0:
                progress = tqdm(
                    batches,
                    total=total_batches,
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

            for batch_index, batch in progress:
                if accumulation_count == 0:
                    group_size = min(
                        accumulation_steps,
                        total_batches - batch_index,
                    )
                accumulation_count += 1
                should_step = accumulation_count == group_size
                sync_context = (
                    contextlib.nullcontext()
                    if should_step
                    else self.model.no_sync()
                )

                with sync_context:
                    loss = self._train_step(batch, 1.0 / group_size)

                local_loss[0] += loss
                local_loss[1] += 1
                if should_step:
                    self._optimizer_step()
                    accumulation_count = 0

                    if dist.get_rank() == 0:
                        progress.set_postfix(
                            loss=f"{loss.item():.6f}",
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
