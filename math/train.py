import argparse
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_loader.loader import LGDataset, lg_collate_fn, load_dataset_vocab
from models.diffusion import Diffusion
from models.unet import UNetModel
from parse_config import cfg, cfg_from_file
from trainer.trainer import Trainer
from utils.logger import create_logger, set_log
from utils.util import fix_seed


def make_loader(training, batch_size):
    dataset = LGDataset(training=training)
    sampler = DistributedSampler(dataset, shuffle=training)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=lg_collate_fn,
        num_workers=cfg.data_loader.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data_loader.num_workers > 0,
    )
    return loader, sampler


def main(args):
    cfg_from_file(args.cfg)
    fix_seed(cfg.train.seed)

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    logs = set_log(cfg.train.out_dir)
    logger = create_logger(logs["log"])
    vocab = load_dataset_vocab()

    train_loader, train_sampler = make_loader(True, cfg.train.batch_size)
    valid_loader, _ = make_loader(False, cfg.test.batch_size)
    logger.info(
        f"GPUs={dist.get_world_size()}, train={len(train_loader.dataset)}, "
        f"validation={len(valid_loader.dataset)}, "
        f"micro_batch={cfg.train.batch_size}, "
        f"grad_accum={cfg.train.get('gradient_accumulation_steps', 1)}, "
        "precision=bf16"
    )

    model = UNetModel(
        in_channels=cfg.model.in_channels,
        model_channels=cfg.model.model_channels,
        out_channels=cfg.model.out_channels,
        num_res_blocks=cfg.model.num_res_blocks,
        attention_ds=cfg.model.attention_ds,
        channel_mult=cfg.model.channel_mult,
        num_heads=cfg.model.num_heads,
        num_classes=len(vocab["object_idx_to_name"]),
        gradient_checkpointing=cfg.model.get("gradient_checkpointing", False),
    ).to(device)
    model = DDP(model, device_ids=[local_rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.solver.base_lr)
    start_epoch = 0
    start_batch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.module.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "batch_offset" in checkpoint:
            start_epoch = checkpoint["epoch"]
            start_batch = checkpoint["batch_offset"]
            global_step = checkpoint.get("global_step", 0)
            if start_batch >= len(train_loader):
                start_epoch += 1
                start_batch = 0
        else:
            # Older checkpoints are only written at the end of an epoch.
            start_epoch = checkpoint["epoch"] + 1
        logger.info(
            f"Resuming from {args.resume}: epoch={start_epoch + 1}, "
            f"batch_offset={start_batch}, global_step={global_step}"
        )

    trainer = Trainer(
        diffusion=Diffusion(device, noise_offset=cfg.model.noise_offset),
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        sampler=train_sampler,
        logs=logs,
        logger=logger,
        device=device,
        start_epoch=start_epoch,
        start_batch=start_batch,
        global_step=global_step,
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/IAM64_scratch.yml")
    parser.add_argument("--resume", default="")
    main(parser.parse_args())
