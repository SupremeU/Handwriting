import argparse
import json
import os
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.loader import LGDataset, lg_collate_fn
from parse_config import cfg, cfg_from_file
from utils.util import fix_seed, save_images
from vae.autoencoder_kl import AutoencoderKL
from vae.autoencoder_loss import AutoencoderLoss


PROJECT_ROOT = Path(__file__).resolve().parent


def get_vae_options():
    vae_cfg = cfg.get("vae", {})
    return {
        "config": vae_cfg.get("config", "vae/VAE_64x768.json"),
        "output_dir": vae_cfg.get("output_dir", "vae_output"),
        "batch_size": vae_cfg.get("batch_size", cfg.train.batch_size),
        "epochs": vae_cfg.get("epochs", 10),
        "lr": vae_cfg.get("lr", cfg.solver.base_lr),
        "num_workers": vae_cfg.get("num_workers", cfg.data_loader.num_workers),
        "checkpoint_interval": vae_cfg.get("checkpoint_interval", 10000),
        "val_batch_size": vae_cfg.get("val_batch_size", cfg.test.batch_size),
    }


def make_train_loader(dataset, batch_size, num_workers, pin_memory):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lg_collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def load_vae(config_path, device):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open(encoding="utf-8") as config_file:
        model_config = json.load(config_file)
    return AutoencoderKL.from_config(model_config).to(device)


def save_checkpoint(path, vae, loss_fn, optimizer, epoch, step):
    checkpoint = {
        "model": vae.state_dict(),
        "loss": loss_fn.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
    }
    torch.save(checkpoint, path)


@torch.no_grad()
def validate(vae, loss_fn, images, names, device, sample_dir, epoch, step):
    vae.eval()
    images = images.to(device, non_blocking=True)
    posterior = vae.encode(images).latent_dist
    z = posterior.sample()
    reconstructions = vae.decode(z).sample

    val_loss = loss_fn(
        images=images, z=z, reconstructions=reconstructions, posteriors=posterior
    )
    pred = (reconstructions / 2 + 0.5).clamp(0, 1)
    gt = (images / 2 + 0.5).clamp(0, 1)
    for i, name in enumerate(names):
        out_path = os.path.join(sample_dir, f"{epoch}-{step}-{name}.png")
        save_images(pred[i].unsqueeze(0), out_path, originals=gt[i].unsqueeze(0))
    return val_loss.item()


def main(opt):
    cfg_from_file(opt.cfg_file)
    options = get_vae_options()
    fix_seed(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_dataset = LGDataset(training=True)
    train_loader = make_train_loader(
        train_dataset,
        options["batch_size"],
        options["num_workers"],
        pin_memory,
    )

    # Use a fixed validation batch throughout training so reconstructions are
    # comparable between checkpoints.
    val_dataset = LGDataset(training=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=options["val_batch_size"],
        shuffle=False,
        collate_fn=lg_collate_fn,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_images, _, _, _, _, _, val_names, _ = next(iter(val_loader))

    vae = load_vae(options["config"], device)
    vae.train()
    vae.requires_grad_(True)
    loss_fn = AutoencoderLoss().to(device)
    optimizer = optim.AdamW(
        list(vae.parameters()) + list(loss_fn.parameters()), lr=options["lr"]
    )

    start_epoch = 0
    global_step = 0
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location="cpu")
        vae.load_state_dict(checkpoint["model"])
        if "loss" in checkpoint:
            loss_fn.load_state_dict(checkpoint["loss"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        global_step = checkpoint.get("step", 0)

    save_model_dir = os.path.join(options["output_dir"], "model")
    save_sample_dir = os.path.join(options["output_dir"], "sample")
    os.makedirs(save_model_dir, exist_ok=True)
    os.makedirs(save_sample_dir, exist_ok=True)

    num_params = sum(p.numel() for p in vae.parameters())
    print(
        f"Device: {device}, VAE parameters: {num_params:,}, "
        f"train batches: {len(train_loader)}, epochs: {options['epochs']}"
    )

    for epoch in range(start_epoch, options["epochs"]):
        vae.train()
        pbar = tqdm(train_loader, leave=True, mininterval=0.5, dynamic_ncols=True)
        total_loss = 0.0
        total_steps = 0

        for data in pbar:
            images = data[0].to(device, non_blocking=True)

            posterior = vae.encode(images).latent_dist
            z = posterior.sample()
            reconstructions = vae.decode(z).sample

            loss = loss_fn(
                images=images,
                z=z,
                reconstructions=reconstructions,
                posteriors=posterior,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1
            global_step += 1
            pbar.set_postfix({"loss": f"{(total_loss / total_steps):.4f}"})

            interval = options["checkpoint_interval"]
            if interval > 0 and global_step % interval == 0:
                checkpoint_path = os.path.join(
                    save_model_dir, f"{global_step}-ckpt.pt"
                )
                save_checkpoint(
                    checkpoint_path, vae, loss_fn, optimizer, epoch, global_step
                )
                val_loss = validate(
                    vae,
                    loss_fn,
                    val_images,
                    val_names,
                    device,
                    save_sample_dir,
                    epoch + 1,
                    global_step,
                )
                print(f"[Step {global_step}] Validation Loss: {val_loss:.4f}")
                vae.train()

        checkpoint_path = os.path.join(save_model_dir, f"{global_step}-ckpt.pt")
        save_checkpoint(checkpoint_path, vae, loss_fn, optimizer, epoch, global_step)
        val_loss = validate(
            vae,
            loss_fn,
            val_images,
            val_names,
            device,
            save_sample_dir,
            epoch + 1,
            global_step,
        )
        print(
            f"[Epoch {epoch + 1}/{options['epochs']}] "
            f"train loss: {total_loss / max(total_steps, 1):.4f}, "
            f"validation loss: {val_loss:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        dest="cfg_file",
        default="configs/IAM64_scratch.yml",
        help="Config file for training (and optionally testing)",
    )
    parser.add_argument(
        "--resume", default="", help="Checkpoint to resume training from"
    )
    opt = parser.parse_args()
    main(opt)
