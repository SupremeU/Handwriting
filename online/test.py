import argparse
import math
import os
import pickle
from itertools import islice

import torch
import torch.distributed as dist
from tqdm import tqdm

from parse_config import assert_and_infer_cfg, cfg, cfg_from_file
from train import build_model, make_loader
from utils.logger import create_logger, set_log
from utils.util import coords_render, dxdynp_to_list, to_device, writeCache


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
    checkpoint = torch.load(
        options.checkpoint, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    if options.sample_size == "all":
        batch_count = len(loader)
    else:
        requested = int(options.sample_size) * 60
        batch_count = min(
            len(loader), math.ceil(requested / cfg.test.batch_size)
        )

    write_online = options.store_type in ("online", "all")
    write_images = options.store_type in ("img", "all")
    output_env = None
    sample_count = 0
    if write_online:
        import lmdb

        output_path = os.path.join(logs["log"], "test")
        output_env = lmdb.open(output_path, map_size=1 << 40)
        with open(os.path.join(logs["log"], "character_dict.pkl"), "wb") as file:
            pickle.dump(loader.dataset.all_character, file)

    use_bf16 = cfg.train.precision == "bf16"
    batches = islice(loader, batch_count)
    for data in tqdm(batches, total=batch_count, desc="Testing"):
        data = to_device(data, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            predictions = model(
                data["style_imgs"],
                target_chars=data["char"],
                style_chars=data["style_char"],
                max_len=cfg.test.max_len,
                train=False,
            )

        predictions = predictions.float().cpu().numpy()
        trajectories = data["traj"].float().cpu().numpy()
        if write_online:
            cache = {}
            for index, prediction in enumerate(predictions):
                prediction, _ = dxdynp_to_list(prediction)
                target, _ = dxdynp_to_list(trajectories[index])
                record = {
                    "coordinates": prediction,
                    "writer_id": data["writer_id"][index].item(),
                    "character_id": data["char_id"][index].item(),
                    "coords_gt": target,
                }
                cache[str(sample_count).encode("utf-8")] = pickle.dumps(record)
                sample_count += 1
            cache[b"num_sample"] = str(sample_count).encode("utf-8")
            writeCache(output_env, cache)
        if write_images:
            for index, prediction in enumerate(predictions):
                image = coords_render(
                    prediction,
                    split=True,
                    width=64,
                    height=64,
                    thickness=1,
                )
                filename = (
                    f"{data['writer_id'][index].item()}_"
                    f"{data['char'][index]}.png"
                )
                image.save(os.path.join(logs["sample"], filename))

    if output_env is not None:
        output_env.close()
    logger.info("Saved samples to %s", logs["sample"])
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", dest="cfg_file", default="configs/IAM64_scratch.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--store-type",
        choices=("online", "img", "all"),
        default="all",
        help="Generated outputs to save (default: both)",
    )
    parser.add_argument("--sample-size", default="50")
    main(parser.parse_args())
