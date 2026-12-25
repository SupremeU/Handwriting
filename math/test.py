import argparse
import os
from itertools import islice

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.loader import LGDataset, lg_collate_fn
from models.diffusion import Diffusion
from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from train import build_model
from utils.logger import create_logger, set_log
from utils.util import fix_seed, save_images


CHECK_TIMESTEPS = (0, 36, 71, 143, 250, 500, 750, 900, 999)


def make_test_loader(split, batch_size):
    training = split == "train"
    dataset = LGDataset(training=training)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        drop_last=False,
        collate_fn=lg_collate_fn,
        num_workers=cfg.data_loader.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data_loader.num_workers > 0,
    )


@torch.no_grad()
def report_timestep_mse(model, loader, diffusion, device, use_bf16):
    batch = next(iter(loader))
    images, _, _, _, _, _, _, meta = batch
    images = images.to(device, non_blocking=True)
    boxes = meta["obj_bbox"].to(device, non_blocking=True)
    classes = meta["obj_class"].to(device, non_blocking=True)
    valid = meta["is_valid_obj"].to(device, non_blocking=True)

    results = {}
    for timestep in CHECK_TIMESTEPS:
        seed = cfg.train.seed + timestep
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        timesteps = torch.full(
            (images.shape[0],), timestep, device=device, dtype=torch.long
        )
        noisy_images, noise = diffusion.noise_images(images, timesteps)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_bf16
        ):
            predicted_noise = model(
                noisy_images, timesteps, boxes, classes, valid
            )
        mse = F.mse_loss(predicted_noise.float(), noise.float()).item()
        results[timestep] = mse
        print(f"t={timestep:3d}  mse={mse:.6f}", flush=True)
    return results


@torch.no_grad()
def main(options):
    cfg_from_file(options.cfg_file)
    assert_and_infer_cfg()
    fix_seed(cfg.train.seed)

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if rank != 0:
        dist.barrier()
        dist.destroy_process_group()
        return

    logs = set_log(cfg.test.out_dir)
    logger = create_logger(logs["log"])
    loader = make_test_loader(options.split, cfg.test.batch_size)
    num_batches = (
        options.batches
        if options.batches is not None
        else cfg.test.validation_batches
    )
    logger.info(
        "Testing split=%s, batches=%d (%d images)",
        options.split,
        num_batches,
        num_batches * cfg.test.batch_size,
    )

    model = build_model().to(device)
    checkpoint = torch.load(
        options.checkpoint, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    diffusion = Diffusion(device, noise_offset=cfg.model.noise_offset)
    use_bf16 = cfg.train.precision == "bf16"

    if options.timestep_mse:
        print(
            f"Timestep MSE on split={options.split}, batch_size={cfg.test.batch_size}",
            flush=True,
        )
        report_timestep_mse(
            model, loader, diffusion, device, use_bf16
        )
        dist.barrier()
        dist.destroy_process_group()
        return

    batches = islice(loader, num_batches)
    for batch in tqdm(
        batches,
        total=num_batches,
        desc="Testing",
    ):
        images, _, _, _, _, _, names, meta = batch
        images = images.to(device, non_blocking=True)
        boxes = meta["obj_bbox"].to(device, non_blocking=True)
        classes = meta["obj_class"].to(device, non_blocking=True)
        valid = meta["is_valid_obj"].to(device, non_blocking=True)

        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_bf16
        ):
            predictions = diffusion.sample(
                model,
                torch.randn_like(images),
                boxes,
                classes,
                valid,
                sampling_steps=cfg.test.validation_sampling_steps,
            )

        targets = (images / 2 + 0.5).clamp(0, 1)
        for index, prediction in enumerate(predictions):
            save_images(
                prediction.unsqueeze(0),
                os.path.join(logs["sample"], f"{names[index]}.png"),
                originals=targets[index].unsqueeze(0),
            )

    logger.info("Saved samples to %s", logs["sample"])
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", dest="cfg_file", default="configs/IAM64_scratch.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--split",
        choices=("validation", "train"),
        default="validation",
        help="Dataset split to generate samples from (default: validation)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=None,
        help="Number of batches to generate; defaults to test.validation_batches",
    )
    parser.add_argument(
        "--timestep-mse",
        action="store_true",
        help="Print noise-prediction MSE at fixed timesteps instead of generating images",
    )
    main(parser.parse_args())
