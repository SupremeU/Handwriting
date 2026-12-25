import argparse
import os

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers import AutoencoderKL
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_loader.loader import ScriptDataset
from models.diffusion import Diffusion
from models.loss import ContentPerceptualLoss
from models.model import FontDiffuserModel
from models.unet import UNetModel
from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from trainer.trainer import Trainer
from utils.logger import create_logger, set_log
from utils.util import fix_seed


def build_model():
    unet = UNetModel(
        in_channels=cfg.model.in_channels,
        model_channels=cfg.model.model_channels,
        out_channels=cfg.model.out_channels,
        num_res_blocks=cfg.model.num_res_blocks,
        attention_ds=cfg.model.attention_ds,
        channel_mult=cfg.model.channel_mult,
        num_heads=cfg.model.num_heads,
        context_dim=cfg.model.model_channels,
    )
    return FontDiffuserModel(unet=unet)


def load_vae(device):
    vae_config = AutoencoderKL.load_config(cfg.vae.config)
    vae = AutoencoderKL.from_config(vae_config).to(device)
    checkpoint = torch.load(cfg.vae.checkpoint, map_location="cpu", weights_only=True)
    vae.load_state_dict(checkpoint["model"], strict=True)
    vae.requires_grad_(False).eval()
    return vae


def make_loader(training, batch_size):
    dataset = ScriptDataset(training)
    sampler = DistributedSampler(dataset, shuffle=True) if training else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        drop_last=training,
        collate_fn=dataset.collate_fn,
        num_workers=cfg.data_loader.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data_loader.num_workers > 0,
    )
    return loader, sampler


def load_style_encoder(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = {
        key.replace("feature_extracter.", "", 1): value
        for key, value in checkpoint["model"].items()
        if key.startswith("feature_extracter.")
    }
    model.style_encoder.load_state_dict(state_dict, strict=True)


def load_training_state(checkpoint_path, model, optimizer, loader_length):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])

    if "batch_offset" in checkpoint:
        epoch = checkpoint["epoch"]
        batch_offset = checkpoint["batch_offset"]
        if batch_offset >= loader_length:
            epoch += 1
            batch_offset = 0
        return epoch, batch_offset, checkpoint["global_step"]

    total_step = checkpoint.get("total_step", -1)
    epoch = checkpoint.get("epoch", 0)
    batch_offset = total_step % loader_length + 1
    if batch_offset >= loader_length:
        epoch += 1
        batch_offset = 0
    return epoch, batch_offset, total_step + 1


def main(options):
    cfg_from_file(options.cfg_file)
    assert_and_infer_cfg()
    fix_seed(cfg.train.seed)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()

    logs = [set_log(cfg.train.out_dir) if rank == 0 else None]
    dist.broadcast_object_list(logs, src=0)
    logs = logs[0]
    logger = create_logger(logs["log"])

    train_loader, train_sampler = make_loader(True, cfg.train.batch_size)
    valid_loader = None
    if rank == 0:
        valid_loader, _ = make_loader(False, cfg.test.batch_size)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=cfg.solver.base_lr,
    )

    start_epoch = 0
    batch_offset = 0
    global_step = 0
    if options.resume:
        start_epoch, batch_offset, global_step = load_training_state(
            options.resume, model, optimizer, len(train_loader)
        )
    elif cfg.pretrained.style_encoder:
        load_style_encoder(model, cfg.pretrained.style_encoder)

    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
    )
    vae = load_vae(device)
    criterion = {
        "recon": nn.MSELoss(),
        "vgg": ContentPerceptualLoss().to(device).eval(),
    }

    world_size = dist.get_world_size()
    effective_batch = (
        cfg.train.batch_size
        * world_size
        * cfg.train.gradient_accumulation_steps
    )
    logger.info(
        "GPUs=%d, train=%d, validation=%d, micro_batch=%d, grad_accum=%d, "
        "effective_batch=%d, precision=%s",
        world_size,
        len(train_loader.dataset),
        len(valid_loader.dataset) if valid_loader is not None else 0,
        cfg.train.batch_size,
        cfg.train.gradient_accumulation_steps,
        effective_batch,
        cfg.train.precision,
    )
    if options.resume:
        logger.info(
            "Resuming from %s: epoch=%d, batch_offset=%d, global_step=%d",
            options.resume,
            start_epoch + 1,
            batch_offset,
            global_step,
        )
    else:
        logger.info("Loaded style encoder from %s", cfg.pretrained.style_encoder)
    logger.info("Model parameters: %s", f"{sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(
        diffusion=Diffusion(device, noise_offset=cfg.model.noise_offset),
        model=model,
        vae=vae,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        train_sampler=train_sampler,
        logs=logs,
        logger=logger,
        device=device,
        start_epoch=start_epoch,
        batch_offset=batch_offset,
        global_step=global_step,
    )
    try:
        trainer.train()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", dest="cfg_file", default="configs/IAM64_scratch.yml")
    parser.add_argument("--resume", default="")
    main(parser.parse_args())
