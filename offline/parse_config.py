from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_DIR = Path(__file__).resolve().parent


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


cfg = AttrDict(
    model=AttrDict(
        stable_dif_path="/data/wjp/Handwriting/offline/stable-diffusion-v1-5",
        device="cuda",
        in_channels=3,
        out_channels=3,
        num_res_blocks=1,
        num_heads=4,
        model_channels=128,
        resolution=64,
        noise_offset=0.0,
        channel_mult=[1, 1, 2, 3, 4],
        attention_ds=[16, 8, 4],
    ),
    solver=AttrDict(
        base_lr=0.0001,
        epochs=1000,
        warmup_iters=20000,
        type="AdamW",
        grad_l2_clip=5.0,
    ),
    train=AttrDict(
        type=True,
        log_name="debug",
        out_dir="train_output",
        batch_size=64,
        validate_epochs=1,
        seed=1001,
        gradient_accumulation_steps=1,
        checkpoint_interval_steps=10000,
        precision="bf16",
    ),
    test=AttrDict(
        type=False,
        batch_size=32,
        out_dir="test_output",
        validation_batches=1,
        validation_sampling_steps=20,
    ),
    data_loader=AttrDict(
        num_workers=8,
        num_samples=15,
        data_dir=str(PROJECT_DIR / "offline_data"),
    ),
    vae=AttrDict(
        config="models/vae/VAE_64x768.json",
        checkpoint="vae_output/model/280000-ckpt.pt",
    ),
    pretrained=AttrDict(
        style_encoder="style_output/model/337013-ckpt.pt",
    ),
)


def _to_attr_dict(value):
    if isinstance(value, dict):
        return AttrDict({key: _to_attr_dict(item) for key, item in value.items()})
    return value


def _merge(source, target, prefix=""):
    for key, value in source.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if key not in target:
            raise KeyError(f"Non-existent config key: {full_key}")

        current = target[key]
        if isinstance(current, dict):
            if not isinstance(value, dict):
                raise TypeError(f"Config section must be a mapping: {full_key}")
            _merge(value, current, full_key)
        else:
            if isinstance(current, list) and isinstance(value, tuple):
                value = list(value)
            elif type(value) is not type(current):
                raise TypeError(
                    f"Type mismatch for {full_key}: "
                    f"expected {type(current).__name__}, got {type(value).__name__}"
                )
            target[key] = deepcopy(value)


def cfg_from_file(filename):
    with open(filename, "r", encoding="utf-8") as file:
        values = _to_attr_dict(yaml.safe_load(file))
    _merge(values, cfg)
    data_dir = Path(cfg.data_loader.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = PROJECT_DIR / data_dir
    cfg.data_loader.data_dir = str(data_dir.resolve())


merge_cfg_from_file = cfg_from_file


def assert_and_infer_cfg():
    return cfg
