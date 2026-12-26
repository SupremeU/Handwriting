import argparse
import math
import os
from itertools import islice

import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.loader import EvaluationGridDataset
from models.diffusion import Diffusion
from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from train import build_model, load_vae, make_loader
from utils.logger import create_logger, set_log
from utils.util import fix_seed, reNormalize_img, save_images, to_device


def save_tensor_image(image, path):
    array = (
        (image.detach().cpu().clamp(0, 1) * 255)
        .round()
        .to(torch.uint8)
    )
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    elif array.ndim == 3 and array.shape[0] == 3:
        array = array.permute(1, 2, 0)
    Image.fromarray(array.numpy()).save(path)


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
    grid_mode = options.sample_size == "grid"
    if grid_mode:
        dataset = EvaluationGridDataset()
        loader = DataLoader(
            dataset,
            batch_size=cfg.test.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=dataset.collate_fn,
            num_workers=0,
            pin_memory=True,
        )
        logger.info(
            "Metric grid: writers=%d, characters=%d, images=%d",
            len(dataset.writer_ids),
            len(dataset.all_character),
            len(dataset),
        )
    else:
        loader, _ = make_loader(False, cfg.test.batch_size)

    model = build_model().to(device)
    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    vae = load_vae(device)

    diffusion = Diffusion(device, noise_offset=cfg.model.noise_offset)
    use_bf16 = cfg.train.precision == "bf16"
    fake_dir = os.path.join(logs["sample"], "fake")
    gt_dir = os.path.join(logs["sample"], "gt")
    os.makedirs(fake_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    if grid_mode or options.sample_size == "all":
        num_batches = len(loader)
    elif options.sample_size is not None:
        requested = int(options.sample_size) * 60
        num_batches = min(
            len(loader), math.ceil(requested / cfg.test.batch_size)
        )
    else:
        num_batches = (
            options.batches
            if options.batches is not None
            else cfg.test.validation_batches
        )
    batches = islice(loader, num_batches)
    image_count = 0
    gt_count = 0
    for data in tqdm(batches, total=num_batches, desc="Testing"):
        data = to_device(data, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            predictions = diffusion.sample(
                model,
                vae=vae,
                style_imgs=data["style_imgs"],
                target_chars=data["target_chars"],
                style_chars=data["style_chars"],
                sampling_steps=cfg.test.validation_sampling_steps,
            )

        if grid_mode:
            targets = [
                None if target is None else reNormalize_img(target)
                for target in data["target_imgs"]
            ]
        else:
            targets = reNormalize_img(data["target_imgs"])
        for index, prediction in enumerate(predictions):
            filename = (
                f"{data['writers'][index].item()}-{data['target_chars'][index]}.png"
            )
            if not grid_mode:
                save_images(
                    prediction.unsqueeze(0),
                    os.path.join(logs["sample"], filename),
                    originals=(
                        None
                        if targets[index] is None
                        else targets[index].unsqueeze(0)
                    ),
                )
            save_tensor_image(
                prediction,
                os.path.join(fake_dir, filename),
            )
            image_count += 1
            if targets[index] is not None:
                save_tensor_image(
                    targets[index],
                    os.path.join(gt_dir, filename),
                )
                gt_count += 1

    logger.info(
        "Saved generated images=%d and paired GT images=%d to %s",
        image_count,
        gt_count,
        os.path.dirname(logs["sample"]),
    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", dest="cfg_file", default="configs/IAM64_scratch.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--batches",
        type=int,
        default=None,
        help="Number of test batches to generate",
    )
    parser.add_argument(
        "--sample-size",
        default=None,
        help=(
            "Characters per 60 writers for a quick random sample, 'all' for "
            "all existing test pairs, or 'grid' for the deterministic "
            "60x3755 metric grid"
        ),
    )
    main(parser.parse_args())
