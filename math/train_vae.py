"""Train a fourfold VAE on the full formula image dataset."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import sqlite3
import zlib

from PIL import Image
import torch
from torch import optim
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
    """Deterministic shuffle with an efficient mid-epoch resume offset."""

    def __init__(self, dataset: Dataset, seed: int):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch: int, start_index: int = 0):
        self.epoch = epoch
        self.start_index = start_index

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.dataset), generator=generator).tolist()
        return iter(order[self.start_index:])

    def __len__(self):
        return len(self.dataset) - self.start_index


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
                    image_size, batch_size, accumulation):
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
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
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
    for batch_number, (images, names) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        with autocast_context(device, precision):
            posterior = vae.encode(images).latent_dist
            z = posterior.mode()
            reconstructions = vae.decode(z).sample
            loss = loss_fn(images, z, reconstructions, posterior)
        total += loss.item() * len(images)
        count += len(images)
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
    return total / count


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
    fix_seed(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and options["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16; set vae.precision to fp16")
    if device.type == "cpu" and options["precision"] != "fp32":
        print("CUDA unavailable; using fp32 on CPU")
        options["precision"] = "fp32"
    dataset_dir = Path(cfg.data_loader.data_dir)
    train_ids, val_ids = split_sample_ids(dataset_dir)
    train_dataset = VAEImageDataset(dataset_dir, train_ids, cfg.data_loader.image_size)
    val_dataset = VAEImageDataset(dataset_dir, val_ids, cfg.data_loader.image_size)
    sampler = EpochSampler(train_dataset, cfg.train.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=options["batch_size"],
        sampler=sampler,
        drop_last=True,
        num_workers=options["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=options["num_workers"] > 0,
        generator=torch.Generator().manual_seed(cfg.train.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=options["val_batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(cfg.train.seed + 1),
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
    ).to(device)
    optimizer = optim.AdamW(
        list(vae.parameters()) + list(loss_fn.parameters()), lr=options["lr"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and options["precision"] == "fp16")

    total_batches = len(train_dataset) // options["batch_size"]
    accumulation = options["gradient_accumulation_steps"]
    start_epoch = 0
    start_batch = 0
    global_step = 0
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("image_size", cfg.data_loader.image_size) != cfg.data_loader.image_size:
            raise ValueError("Checkpoint image size differs from the current dataset image size")
        if checkpoint.get("batch_size", options["batch_size"]) != options["batch_size"]:
            raise ValueError("Checkpoint batch size differs from the current setting")
        if checkpoint.get("gradient_accumulation_steps", accumulation) != accumulation:
            raise ValueError("Checkpoint gradient accumulation setting differs from the current setting")
        vae.load_state_dict(checkpoint["model"])
        if "loss" in checkpoint:
            loss_fn.load_state_dict(checkpoint["loss"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        start_epoch = checkpoint.get("epoch", 0)
        start_batch = checkpoint.get("batch_offset", total_batches)
        global_step = checkpoint.get("step", 0)
        if start_batch >= total_batches:
            start_epoch += 1
            start_batch = 0
        elif start_batch % accumulation:
            raise ValueError("Checkpoint batch offset is not an optimizer-step boundary")

    output_dir = Path(options["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    model_dir = output_dir / "model"
    sample_dir = output_dir / "sample"
    model_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Device={device} precision={options['precision']} image={cfg.data_loader.image_size} "
        f"latent={cfg.data_loader.image_size // factor}x{cfg.data_loader.image_size // factor} "
        f"train={len(train_dataset)} val={len(val_dataset)} "
        f"batch={options['batch_size']} accumulation={accumulation} "
        f"VAE parameters={sum(p.numel() for p in vae.parameters()):,}",
        flush=True,
    )

    def checkpoint_and_validate(epoch, batch_offset):
        path = model_dir / f"{global_step}-ckpt.pt"
        save_checkpoint(path, vae, loss_fn, optimizer, scaler, epoch, batch_offset,
                        global_step, cfg.data_loader.image_size, options["batch_size"], accumulation)
        val_loss = validate(vae, loss_fn, val_loader, device, options["precision"],
                            sample_dir, epoch, global_step, options["val_batches"])
        print(f"step={global_step} epoch={epoch + 1} val_loss={val_loss:.5f} checkpoint={path}", flush=True)

    try:
        if options["max_steps"] > 0 and global_step >= options["max_steps"]:
            print(f"Checkpoint already reached max_steps={options['max_steps']}")
            return
        for epoch in range(start_epoch, options["epochs"]):
            vae.train()
            batch_start = start_batch if epoch == start_epoch else 0
            sampler.set_epoch(epoch, batch_start * options["batch_size"])
            pbar = tqdm(enumerate(train_loader, start=batch_start),
                        total=total_batches, initial=batch_start,
                        desc=f"VAE {epoch + 1}/{options['epochs']}", dynamic_ncols=True)
            total_loss = 0.0
            processed = 0
            for batch_index, (images, _) in pbar:
                images = images.to(device, non_blocking=True)
                if batch_index % accumulation == 0:
                    optimizer.zero_grad(set_to_none=True)
                group_size = min(accumulation, total_batches - (batch_index // accumulation) * accumulation)
                with autocast_context(device, options["precision"]):
                    posterior = vae.encode(images).latent_dist
                    z = posterior.sample()
                    reconstructions = vae.decode(z).sample
                    loss = loss_fn(images, z, reconstructions, posterior)
                scaler.scale(loss / group_size).backward()
                total_loss += loss.detach().item()
                processed += 1
                if (batch_index + 1) % accumulation != 0 and batch_index + 1 < total_batches:
                    continue
                scaler.step(optimizer)
                scaler.update()
                global_step += 1
                pbar.set_postfix(loss=f"{total_loss / processed:.4f}", step=global_step)
                saved = options["checkpoint_interval"] > 0 and global_step % options["checkpoint_interval"] == 0
                if saved:
                    checkpoint_and_validate(epoch, batch_index + 1)
                if options["max_steps"] > 0 and global_step >= options["max_steps"]:
                    if not saved:
                        checkpoint_and_validate(epoch, batch_index + 1)
                    pbar.close()
                    return
            if options["checkpoint_interval"] <= 0 or global_step % options["checkpoint_interval"]:
                checkpoint_and_validate(epoch, total_batches)
    finally:
        train_dataset.close()
        val_dataset.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", dest="cfg_file", default="configs/VAE1024_4x.yml")
    parser.add_argument("--resume", default="", help="VAE checkpoint to resume")
    parser.add_argument("--max-steps", type=int, default=None, help="Override vae.max_steps")
    main(parser.parse_args())
