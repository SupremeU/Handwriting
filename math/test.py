import argparse
import os
from itertools import islice

import torch
import torch.distributed as dist
from tqdm import tqdm

from models.diffusion import Diffusion
from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from train import build_model, make_loader
from utils.logger import create_logger, set_log
from utils.util import save_images


@torch.no_grad()
def main(options):
    cfg_from_file(options.cfg_file)
    assert_and_infer_cfg()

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
    loader, _ = make_loader(False, cfg.test.batch_size)

    model = build_model().to(device)
    checkpoint = torch.load(
        options.checkpoint, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    diffusion = Diffusion(device, noise_offset=cfg.model.noise_offset)
    use_bf16 = cfg.train.precision == "bf16"

    batches = islice(loader, cfg.test.validation_batches)
    for batch in tqdm(
        batches,
        total=cfg.test.validation_batches,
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
    main(parser.parse_args())
