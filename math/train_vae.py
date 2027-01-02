"""Train a fourfold VAE on the full formula image dataset."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import zlib

from PIL import Image
import torch
import torch.distributed as dist
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from tqdm import tqdm

from formula_dataset.read_dataset import FormulaDataset
from parse_config import cfg, cfg_from_file
from utils.util import fix_seed, save_images
from vae.autoencoder_kl import AutoencoderKL
from vae.autoencoder_loss import AutoencoderLoss


PROJECT_ROOT = Path(__file__).resolve().parent


def get_vae_options():
    vae_cfg = cfg.vae
    return {
        "config": vae_cfg.config,
        "output_dir": vae_cfg.output_dir,
        "batch_size": vae_cfg.batch_size,
        "epochs": vae_cfg.epochs,
        "lr": vae_cfg.lr,
        "num_workers": cfg.data_loader.num_workers,
        "checkpoint_interval": vae_cfg.checkpoint_interval,
        "gradient_accumulation_steps": vae_cfg.gradient_accumulation_steps,
        "gradient_checkpointing": vae_cfg.gradient_checkpointing,
        "precision": vae_cfg.precision,
        "foreground_weight": vae_cfg.foreground_weight,
        "background_weight": vae_cfg.background_weight,
        "kl_weight": vae_cfg.kl_weight,
        "val_batch_size": vae_cfg.val_batch_size,
        "val_batches": vae_cfg.val_batches,
        "max_steps": vae_cfg.max_steps,
    }


def split_sample_ids(dataset_dir: Path) -> tuple[list[str], list[str]]:
    """Hold out the main model's validation IDs and a small corpus-wide set."""
    index_path = dataset_dir / "index.sqlite"
    uri = f"{index_path.resolve().as_uri()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        rows = list(db.execute("SELECT sample_id, symbol_count, has_matrix FROM samples ORDER BY rowid"))
    all_ids = [row[0] for row in rows]
    main_candidates = [row[0] for row in rows if row[1] <= 25 and row[2] == 0]
    main_validation = set(
        sorted(main_candidates, key=lambda name: (zlib.crc32(name.encode(), 1001), name))[:10_000]
    )
    extra_validation = set(
        sorted(all_ids, key=lambda name: (zlib.crc32(name.encode(), 2001), name))[:2_000]
    )
    validation_ids = main_validation | extra_validation
    train_ids = [name for name in all_ids if name not in validation_ids]
    val_ids = sorted(validation_ids, key=lambda name: (zlib.crc32(name.encode(), 3001), name))
    return train_ids, val_ids


class VAEImageDataset(Dataset):
    """Read images without parsing the LG graph or limiting symbol count."""

    def __init__(self, dataset_dir: Path, sample_ids: list[str], image_size: int):
        self.dataset_dir = dataset_dir
        self.samples = sample_ids
        self.member_type = f"image_{image_size}"
        self.transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
        )
        self._reader = None
        self._reader_pid = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id = self.samples[index]
        pid = os.getpid()
        if self._reader_pid != pid:
            if self._reader is not None:
                self._reader.close()
            self._reader = FormulaDataset(self.dataset_dir)
            self._reader_pid = pid
        payload = self._reader.read_member(sample_id, self.member_type)
        with Image.open(io.BytesIO(payload)) as image:
            image = self.transform(image.convert("RGB"))
        return image, sample_id

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reader"] = None
        state["_reader_pid"] = None
        return state

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._reader_pid = None


class EpochSampler(Sampler[int]):
    """Shard shuffled full batches across ranks without repeating samples."""

    def __init__(self, dataset: Dataset, seed: int, batch_size: int = 1,
                 rank: int = 0, world_size: int = 1):
        self.dataset = dataset
        self.seed = seed
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.num_batches = len(dataset) // (batch_size * world_size)
        self.epoch = 0
        self.start_batch = 0

    def set_epoch(self, epoch: int, start_batch: int = 0):
        if not 0 <= start_batch <= self.num_batches:
            raise ValueError("start_batch must be within the epoch")
        self.epoch = epoch
        self.start_batch = start_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        usable = self.num_batches * self.world_size * self.batch_size
        order = torch.randperm(len(self.dataset), generator=generator)[:usable]
        batches = order.view(self.num_batches, self.world_size, self.batch_size)
        return iter(batches[self.start_batch:, self.rank].reshape(-1).tolist())

    def __len__(self):
        return (self.num_batches - self.start_batch) * self.batch_size


class VAETrainingModel(nn.Module):
    """Keep the VAE and learned loss parameter in one DDP forward pass."""

    def __init__(self, vae: AutoencoderKL, loss_fn: AutoencoderLoss):
        super().__init__()
        self.vae = vae
        self.loss_fn = loss_fn

    def forward(self, images):
        posterior = self.vae.encode(images).latent_dist
        latent = posterior.sample()
        reconstructions = self.vae.decode(latent).sample
        return self.loss_fn(images, latent, reconstructions, posterior)


def load_vae(config_path: str, device: torch.device) -> AutoencoderKL:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as handle:
        model_config = json.load(handle)
    return AutoencoderKL.from_config(model_config).to(device)


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def save_checkpoint(path, vae, loss_fn, optimizer, scaler, epoch, batch_offset, step,
                    image_size, batch_size, accumulation, world_size, rng_states):
    checkpoint = {
        "model": vae.state_dict(),
        "loss": loss_fn.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "batch_offset": batch_offset,
        "step": step,
        "image_size": image_size,
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation,
        "world_size": world_size,
        "rng_states": rng_states,
        "torch_rng_state": rng_states[0]["torch"],
        "cuda_rng_states": ([rng_states[0]["cuda"]] if rng_states[0]["cuda"] is not None else []),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


@torch.no_grad()
def validate(vae, loss_fn, loader, device, precision, sample_dir, epoch, step, max_batches):
    vae.eval()
    total = 0.0
    count = 0
    previews = 0
    white_error_total = 0.0
    white_channel_count = 0.0
    for batch_number, (images, names) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        with autocast_context(device, precision):
            posterior = vae.encode(images).latent_dist
            z = posterior.mode()
            reconstructions = vae.decode(z).sample
            loss = loss_fn(images, z, reconstructions, posterior)
        total += loss.item() * len(images)
        count += len(images)
        white = images.float().mean(dim=1, keepdim=True) >= 0.98
        white_error_total += (
            (reconstructions.float() - images.float()).abs() * white
        ).sum().item()
        white_channel_count += white.sum().item() * images.shape[1]
        if previews < 4:
            pred = (reconstructions.float() / 2 + 0.5).clamp(0, 1)
            gt = (images.float() / 2 + 0.5).clamp(0, 1)
            for image, target, name in zip(pred, gt, names):
                if previews == 4:
                    break
                save_images(
                    image.unsqueeze(0),
                    str(sample_dir / f"epoch-{epoch + 1}-step-{step}-{name}.png"),
                    originals=target.unsqueeze(0),
                )
                previews += 1
        if batch_number + 1 >= max_batches:
            break
    vae.train()
    white_mae_px = 127.5 * white_error_total / max(white_channel_count, 1.0)
    return total / count, white_mae_px


def main(opt):
    config_path = Path(opt.cfg_file)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    cfg_from_file(config_path)
    options = get_vae_options()
    if opt.max_steps is not None:
        options["max_steps"] = opt.max_steps
    if options["precision"] not in ("fp32", "fp16", "bf16"):
        raise ValueError("vae.precision must be fp32, fp16, or bf16")
    if options["batch_size"] < 1 or options["gradient_accumulation_steps"] < 1:
        raise ValueError("VAE batch size and accumulation steps must be positive")
    if options["val_batches"] < 1 or options["val_batch_size"] < 1 or options["max_steps"] < 0:
        raise ValueError("VAE validation sizes must be positive and max_steps non-negative")
    if cfg.data_loader.image_size not in (512, 1024):
        raise ValueError("data_loader.image_size must be 512 or 1024")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if distributed:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    fix_seed(cfg.train.seed + rank)

    if device.type == "cuda" and options["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16; set vae.precision to fp16")
    if device.type == "cpu" and options["precision"] != "fp32":
        if rank == 0:
            print("CUDA unavailable; using fp32 on CPU")
        options["precision"] = "fp32"
    dataset_dir = Path(cfg.data_loader.data_dir)
    train_ids, val_ids = split_sample_ids(dataset_dir)
    train_dataset = VAEImageDataset(dataset_dir, train_ids, cfg.data_loader.image_size)
    val_dataset = (
        VAEImageDataset(dataset_dir, val_ids, cfg.data_loader.image_size)
        if rank == 0 else None
    )
    sampler = EpochSampler(
        train_dataset, cfg.train.seed, options["batch_size"], rank, world_size
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=options["batch_size"],
        sampler=sampler,
        drop_last=True,
        num_workers=options["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=options["num_workers"] > 0,
        generator=torch.Generator().manual_seed(cfg.train.seed + rank),
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=options["val_batch_size"],
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(cfg.train.seed + 1),
        )
        if rank == 0 else None
    )

    vae = load_vae(options["config"], device)
    factor = 2 ** (len(vae.config.block_out_channels) - 1)
    if factor != 4 or cfg.data_loader.image_size % factor:
        raise ValueError(f"Expected a fourfold VAE and divisible image size; got factor={factor}")
    if options["gradient_checkpointing"]:
        vae.enable_gradient_checkpointing()
    loss_fn = AutoencoderLoss(
        kl_weight=options["kl_weight"],
        foreground_weight=options["foreground_weight"],
        background_weight=options["background_weight"],
    ).to(device)
    optimizer = optim.AdamW(
        list(vae.parameters()) + list(loss_fn.parameters()), lr=options["lr"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and options["precision"] == "fp16")

    total_batches = sampler.num_batches
    if total_batches == 0:
        raise ValueError("VAE training dataset has fewer images than one global batch")
    accumulation = options["gradient_accumulation_steps"]
    start_epoch = 0
    start_batch = 0
    global_step = 0
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("image_size", cfg.data_loader.image_size) != cfg.data_loader.image_size:
            raise ValueError("Checkpoint image size differs from the current dataset image size")
        saved_batch_size = checkpoint.get("batch_size", options["batch_size"])
        if saved_batch_size != options["batch_size"]:
            raise ValueError("Checkpoint batch size differs from the current setting")
        if checkpoint.get("gradient_accumulation_steps", accumulation) != accumulation:
            raise ValueError("Checkpoint gradient accumulation setting differs from the current setting")
        saved_world_size = checkpoint.get("world_size", 1)
        vae.load_state_dict(checkpoint["model"])
        if "loss" in checkpoint:
            loss_fn.load_state_dict(checkpoint["loss"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        saved_states = checkpoint.get("rng_states")
        if saved_states is not None and rank < len(saved_states):
            state = saved_states[rank]
            torch.set_rng_state(state["torch"])
            if device.type == "cuda" and state["cuda"] is not None:
                torch.cuda.set_rng_state(state["cuda"], device=device)
        elif rank == 0:
            if "torch_rng_state" in checkpoint:
                torch.set_rng_state(checkpoint["torch_rng_state"])
            if device.type == "cuda" and checkpoint.get("cuda_rng_states"):
                torch.cuda.set_rng_state(checkpoint["cuda_rng_states"][0], device=device)
        start_epoch = checkpoint.get("epoch", 0)
        saved_total_batches = len(train_dataset) // (saved_batch_size * saved_world_size)
        saved_batch_offset = checkpoint.get("batch_offset", saved_total_batches)
        global_step = checkpoint.get("step", 0)
        if saved_batch_offset >= saved_total_batches:
            start_epoch += 1
        else:
            processed_images = saved_batch_offset * saved_batch_size * saved_world_size
            global_batch = options["batch_size"] * world_size
            start_batch = math.ceil(processed_images / global_batch)
            start_batch = math.ceil(start_batch / accumulation) * accumulation
            if start_batch >= total_batches:
                start_epoch += 1
                start_batch = 0
            elif rank == 0 and saved_world_size != world_size:
                skipped = start_batch * global_batch - processed_images
                print(
                    f"Resuming with {saved_world_size}->{world_size} GPUs; "
                    f"skipping {skipped} images to align the next global batch",
                    flush=True,
                )

    training_model = VAETrainingModel(vae, loss_fn)
    if distributed:
        training_model = DDP(
            training_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            broadcast_buffers=False,
        )

    output_dir = Path(options["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    model_dir = output_dir / "model"
    sample_dir = output_dir / "sample"
    if rank == 0:
        model_dir.mkdir(parents=True, exist_ok=True)
        sample_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"GPUs={world_size} device={device} precision={options['precision']} "
            f"image={cfg.data_loader.image_size} "
            f"latent={cfg.data_loader.image_size // factor}x{cfg.data_loader.image_size // factor} "
            f"train={len(train_dataset)} val={len(val_dataset)} "
            f"batch_per_gpu={options['batch_size']} accumulation={accumulation} "
            f"effective_batch={options['batch_size'] * world_size * accumulation} "
            f"foreground_weight={options['foreground_weight']} "
            f"background_weight={options['background_weight']} "
            f"VAE parameters={sum(p.numel() for p in vae.parameters()):,}",
            flush=True,
        )
    if distributed:
        dist.barrier()

    def checkpoint_and_validate(epoch, batch_offset):
        local_state = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        rng_states = [None] * world_size
        if distributed:
            dist.all_gather_object(rng_states, local_state)
        else:
            rng_states[0] = local_state
        if rank == 0:
            path = model_dir / f"{global_step}-ckpt.pt"
            save_checkpoint(
                path, vae, loss_fn, optimizer, scaler, epoch, batch_offset,
                global_step, cfg.data_loader.image_size, options["batch_size"],
                accumulation, world_size, rng_states,
            )
            val_loss, white_mae_px = validate(
                vae, loss_fn, val_loader, device, options["precision"],
                sample_dir, epoch, global_step, options["val_batches"],
            )
            print(
                f"step={global_step} epoch={epoch + 1} "
                f"val_loss={val_loss:.5f} val_white_mae_px={white_mae_px:.2f} "
                f"checkpoint={path}",
                flush=True,
            )
        if distributed:
            dist.barrier()

    try:
        if options["max_steps"] > 0 and global_step >= options["max_steps"]:
            if rank == 0:
                print(f"Checkpoint already reached max_steps={options['max_steps']}")
            return
        for epoch in range(start_epoch, options["epochs"]):
            training_model.train()
            batch_start = start_batch if epoch == start_epoch else 0
            sampler.set_epoch(epoch, batch_start)
            batches = enumerate(train_loader, start=batch_start)
            pbar = (
                tqdm(
                    batches, total=total_batches, initial=batch_start,
                    desc=f"VAE {epoch + 1}/{options['epochs']}", dynamic_ncols=True,
                )
                if rank == 0 else batches
            )
            total_loss = torch.zeros((), device=device)
            processed = 0
            for batch_index, (images, _) in pbar:
                images = images.to(device, non_blocking=True)
                if batch_index % accumulation == 0:
                    optimizer.zero_grad(set_to_none=True)
                group_size = min(accumulation, total_batches - (batch_index // accumulation) * accumulation)
                should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == total_batches
                sync_context = (
                    training_model.no_sync() if distributed and not should_step
                    else nullcontext()
                )
                with sync_context:
                    with autocast_context(device, options["precision"]):
                        loss = training_model(images)
                    scaler.scale(loss / group_size).backward()
                total_loss += loss.detach()
                processed += 1
                if not should_step:
                    continue
                scaler.step(optimizer)
                scaler.update()
                global_step += 1
                if rank == 0 and global_step % 20 == 0:
                    pbar.set_postfix(loss=f"{(total_loss / processed).item():.4f}", step=global_step)
                saved = options["checkpoint_interval"] > 0 and global_step % options["checkpoint_interval"] == 0
                if saved:
                    checkpoint_and_validate(epoch, batch_index + 1)
                if options["max_steps"] > 0 and global_step >= options["max_steps"]:
                    if not saved:
                        checkpoint_and_validate(epoch, batch_index + 1)
                    if rank == 0:
                        pbar.close()
                    return
            if rank == 0:
                pbar.close()
            epoch_stats = torch.stack((total_loss, total_loss.new_tensor(processed)))
            if distributed:
                dist.all_reduce(epoch_stats, op=dist.ReduceOp.SUM)
            if rank == 0:
                print(
                    f"epoch={epoch + 1} train_loss="
                    f"{(epoch_stats[0] / epoch_stats[1]).item():.5f}",
                    flush=True,
                )
            if options["checkpoint_interval"] <= 0 or global_step % options["checkpoint_interval"]:
                checkpoint_and_validate(epoch, total_batches)
    finally:
        train_dataset.close()
        if val_dataset is not None:
            val_dataset.close()
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", dest="cfg_file", default="configs/VAE.yml")
    parser.add_argument("--resume", default="", help="VAE checkpoint to resume")
    parser.add_argument("--max-steps", type=int, default=None, help="Override vae.max_steps")
    main(parser.parse_args())
