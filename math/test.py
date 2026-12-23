import argparse
import os

import torch
import torch.distributed as dist
import torchvision
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from data_loader.loader import LGDataset, lg_collate_fn, load_dataset_vocab
from models.diffusion import Diffusion
from models.unet import UNetModel
from parse_config import cfg, cfg_from_file
from utils.util import fix_seed


SPLIT_TO_TRAINING = {"train": True, "val": False, "all": None}


def build_dataset(args):
    if args.sample_ids:
        dataset = LGDataset(training=None)
        available = set(dataset.samples)
        missing = [sid for sid in args.sample_ids if sid not in available]
        if missing:
            raise SystemExit(f"Unknown or filtered-out sample ids: {missing}")
        dataset.samples = list(dict.fromkeys(args.sample_ids))
        return dataset

    dataset = LGDataset(training=SPLIT_TO_TRAINING[args.split])
    if args.num_samples > 0:
        dataset.samples = dataset.samples[: args.num_samples]
    return dataset


def main(args):
    cfg_from_file(args.cfg)
    seed = args.seed if args.seed is not None else cfg.train.seed
    fix_seed(seed)

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        rank = dist.get_rank()
    else:
        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank = 0

    dataset = build_dataset(args)
    sampler = DistributedSampler(dataset, shuffle=False) if distributed else None
    num_workers = cfg.data_loader.num_workers
    loader = DataLoader(
        dataset,
        batch_size=cfg.test.batch_size,
        shuffle=False,
        sampler=sampler,
        collate_fn=lg_collate_fn,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0 and len(dataset) > 0,
    )

    vocab = load_dataset_vocab()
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
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    diffusion = Diffusion(device, noise_offset=cfg.model.noise_offset)
    os.makedirs(args.output, exist_ok=True)
    if rank == 0:
        print(
            f"Generating {len(dataset)} samples on {device} "
            f"conditioned on GT bbox/class from LG annotations, "
            f"output: {args.output}"
        )

    iterator = tqdm(loader, dynamic_ncols=True) if rank == 0 else loader
    with torch.no_grad():
        for images, _, _, _, _, _, names, meta in iterator:
            images = images.to(device, non_blocking=True)
            # Ground-truth layout: symbol classes and bboxes come from the LG
            # annotation of each sample (no box predictor involved).
            boxes = meta["obj_bbox"].to(device, non_blocking=True)
            classes = meta["obj_class"].to(device, non_blocking=True)
            valid = meta["is_valid_obj"].to(device, non_blocking=True)
            samples = diffusion.sample(
                model,
                torch.randn_like(images),
                boxes,
                classes,
                valid,
                sampling_steps=args.sampling_steps,
            )
            originals = (images / 2 + 0.5).clamp(0, 1)

            for original, sample, name in zip(originals, samples, names):
                grid = torchvision.utils.make_grid(
                    torch.stack((original, sample)), nrow=1
                )
                torchvision.transforms.ToPILImage()(grid.cpu()).save(
                    os.path.join(args.output, f"{name}.png")
                )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/IAM64_scratch.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="generated")
    parser.add_argument("--split", choices=sorted(SPLIT_TO_TRAINING), default="val")
    parser.add_argument("--sample-ids", nargs="+", default=None)
    parser.add_argument(
        "--num-samples", type=int, default=0, help="0 means all samples"
    )
    parser.add_argument("--sampling-steps", type=int, default=28)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    main(parser.parse_args())
