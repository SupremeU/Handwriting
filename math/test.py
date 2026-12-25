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
    print(
        "    t  target_rmse  eps_rmse  x0_clip_mae  x0_clip_rmse",
        flush=True,
    )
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
            model_output = model(
                noisy_images, timesteps, boxes, classes, valid
            )
        target = diffusion.training_target(images, noise, timesteps)
        target_rmse = F.mse_loss(model_output.float(), target.float()).sqrt().item()
        predicted_noise = diffusion.to_epsilon(
            model_output.float(), noisy_images, timesteps
        )
        eps_rmse = F.mse_loss(predicted_noise, noise.float()).sqrt().item()
        predicted_x0 = diffusion.to_x0(
            model_output.float(), noisy_images, timesteps
        ).clamp(-1, 1)
        x0_mae = (predicted_x0 - images).abs().mean().item()
        x0_rmse = F.mse_loss(predicted_x0, images).sqrt().item()
        results[timestep] = target_rmse ** 2
        print(
            f"t={timestep:3d}  {target_rmse:.6f}     {eps_rmse:.6f}  "
            f"{x0_mae:.6f}     {x0_rmse:.6f}",
            flush=True,
        )
    return results


@torch.no_grad()
def main(options):
    cfg_from_file(options.cfg_file)
    assert_and_infer_cfg()
    fix_seed(cfg.train.seed)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()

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

    diffusion = Diffusion(
        device,
        noise_offset=cfg.model.noise_offset,
        sampler_type=options.sampler,
        prediction_type=cfg.model.prediction_type,
    )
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

    sampling_steps = options.steps or cfg.test.validation_sampling_steps
    logger.info(
        "Sampling with %s, prediction=%s, steps=%d, clamp_x0=%s, "
        "init=%s, start_timestep=%s",
        options.sampler,
        cfg.model.prediction_type,
        sampling_steps,
        options.clamp_x0,
        options.init_mode,
        options.start_timestep,
    )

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
                sampling_steps=sampling_steps,
                clamp_x0=options.clamp_x0,
                start_timestep=options.start_timestep,
                init_mode=options.init_mode,
                trace=options.trace_sampling,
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
        help="Print fixed-timestep target and x0 errors instead of generating images",
    )
    parser.add_argument(
        "--sampler",
        choices=("dpm++", "ddim"),
        default="dpm++",
        help="Reverse sampler (default: dpm++)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of reverse sampling steps",
    )
    parser.add_argument(
        "--clamp-x0",
        action="store_true",
        help="Clamp the implied clean image to [-1, 1] during sampling",
    )
    parser.add_argument(
        "--trace-sampling",
        action="store_true",
        help="Print latent statistics after each reverse step",
    )
    parser.add_argument(
        "--init-mode",
        choices=("random", "white"),
        default="random",
        help="Initial latent distribution (default: random Gaussian noise)",
    )
    parser.add_argument(
        "--start-timestep",
        type=int,
        default=None,
        help="Start reverse sampling at the first scheduler step <= this timestep",
    )
    main(parser.parse_args())
