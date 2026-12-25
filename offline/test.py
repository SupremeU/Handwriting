import argparse
import os
from itertools import islice

import torch
import torch.distributed as dist
from tqdm import tqdm

from models.diffusion import Diffusion
from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from train import build_model, load_vae, make_loader
from utils.logger import create_logger, set_log
from utils.util import reNormalize_img, save_images, to_device


@torch.no_grad()
def main(options):
    cfg_from_file(options.cfg_file)
    assert_and_infer_cfg()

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
    loader, _ = make_loader(False, cfg.test.batch_size)

    model = build_model().to(device)
    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    vae = load_vae(device)

    diffusion = Diffusion(device, noise_offset=cfg.model.noise_offset)
    use_bf16 = cfg.train.precision == "bf16"

    batches = islice(loader, cfg.test.validation_batches)
    for data in tqdm(batches, total=cfg.test.validation_batches, desc="Testing"):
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

        targets = reNormalize_img(data["target_imgs"])
        for index, prediction in enumerate(predictions):
            filename = (
                f"{data['writers'][index].item()}-{data['target_chars'][index]}.png"
            )
            save_images(
                prediction.unsqueeze(0),
                os.path.join(logs["sample"], filename),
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
