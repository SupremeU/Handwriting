import contextlib
import os
from itertools import islice

import torch
import torch.distributed as dist
from tqdm import tqdm

from models.gmm import get_mixture_coef
from parse_config import cfg
from utils.util import to_device, vis_genarate_samples


class Trainer:
    def __init__(
        self,
        model,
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
        self.model = model
        self.pen_criterion = criterion["pen"]
        self.triplet_criterion = criterion["triplet"]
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
        trajectory = data["traj"]

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            predictions, anchor, positive, negative = self.model(
                data["style_imgs"],
                trajectory,
                data["writer_id"],
                data["char"],
                data["style_char"],
            )

        batch_size = trajectory.shape[0]
        end_token = trajectory.new_tensor([0, 0, 0, 0, 1])
        end_token = end_token.reshape(1, 1, 5).expand(batch_size, 1, 5)
        targets = torch.cat((trajectory, end_token), dim=1).reshape(-1, 5)

        predictions = predictions.reshape(-1, 123).float()
        mixture = get_mixture_coef(predictions)
        moving_loss_all, state_loss = self.pen_criterion(
            *mixture,
            targets[:, 0:1],
            targets[:, 1:2],
            targets[:, 2:],
        )
        moving_loss = moving_loss_all.sum() / data["traj_len"].sum()
        pen_loss = moving_loss + 2 * state_loss
        if anchor.numel():
            triplet_loss = self.triplet_criterion(
                anchor.float(), positive.float(), negative.float()
            )
        else:
            triplet_loss = predictions.new_zeros(())
        loss = pen_loss + triplet_loss

        (loss * loss_scale).backward()
        return loss.detach(), pen_loss.detach(), triplet_loss.detach()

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
        batches = islice(self.valid_loader, cfg.test.validation_batches)
        for data in tqdm(
            batches,
            total=cfg.test.validation_batches,
            desc="Validating",
        ):
            data = to_device(data, self.device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                predictions = model(
                    data["style_imgs"],
                    target_chars=data["char"],
                    style_chars=data["style_char"],
                    max_len=cfg.test.max_len,
                    train=False,
                )

            batch_size = predictions.shape[0]
            start_token = predictions.new_tensor([0, 0, 1, 0, 0])
            start_token = start_token.reshape(1, 1, 5).expand(
                batch_size, 1, 5
            )
            targets = torch.cat((start_token, data["traj"]), dim=1)
            predictions = torch.cat((start_token, predictions), dim=1)
            vis_genarate_samples(
                targets.float().cpu().numpy(),
                predictions.float().cpu().numpy(),
                self.global_step,
                epoch,
                data["char"],
                self.sample_dir,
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
            local_loss = torch.zeros(4, device=self.device)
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
                    loss, pen_loss, triplet_loss = self._train_step(
                        data, 1.0 / group_size
                    )

                local_loss[0] += loss
                local_loss[1] += pen_loss
                local_loss[2] += triplet_loss
                local_loss[3] += 1
                if should_step:
                    self._optimizer_step()
                    accumulation_count = 0

                    if dist.get_rank() == 0:
                        progress.set_postfix(
                            loss=f"{loss.item():.6f}",
                            pen=f"{pen_loss.item():.6f}",
                            triplet=f"{triplet_loss.item():.6f}",
                            step=self.global_step,
                        )

                    if self.global_step % checkpoint_interval == 0:
                        self._save_checkpoint(epoch, batch_index + 1)
                        self._validate(epoch)
                        dist.barrier()

            if hasattr(progress, "close"):
                progress.close()

            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            averages = local_loss[:3] / local_loss[3]
            self.logger.info(
                "Epoch %d/%d - loss: %.6f, pen: %.6f, triplet: %.6f",
                epoch + 1,
                cfg.solver.epochs,
                *averages.tolist(),
            )

            self.batch_offset = 0
            self._save_checkpoint(epoch + 1, 0)
            if (epoch + 1) % cfg.train.validate_epochs == 0:
                self._validate(epoch)
            dist.barrier()

        self.logger.info("Done")
