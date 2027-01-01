from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_DIR = Path(__file__).resolve().parent


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


cfg = AttrDict(
    model=AttrDict(
        in_channels=3,
        out_channels=3,
        num_res_blocks=1,
        num_heads=4,
        model_channels=128,
        embedding_dim=128,
        noise_offset=0.0,
        prediction_type="epsilon",
        channel_mult=[1, 2, 4, 4],
        attention_ds=[8],
        gradient_checkpointing=True,
    ),
    solver=AttrDict(
        base_lr=0.0001,
        epochs=5000,
        warmup_iters=20000,
        type="AdamW",
        grad_l2_clip=5.0,
    ),
    train=AttrDict(
        type=True,
        log_name="debug",
        out_dir="train_output",
        batch_size=5,
        validate_epochs=1,
        seed=1001,
        gradient_accumulation_steps=2,
        checkpoint_interval_steps=1000,
        precision="bf16",
    ),
    test=AttrDict(
        type=False,
        batch_size=4,
        out_dir="test_output",
        validation_batches=4,
        validation_sampling_steps=28,
    ),
    vae=AttrDict(
        config="vae/VAE_64x768.json",
        output_dir="vae_output",
        batch_size=2,
        epochs=10,
        lr=0.0001,
        checkpoint_interval=10000,
        gradient_accumulation_steps=1,
        gradient_checkpointing=False,
        precision="fp32",
        foreground_weight=0.0,
        kl_weight=0.000001,
        val_batch_size=2,
        val_batches=8,
        max_steps=0,
    ),
    data_loader=AttrDict(
        num_workers=4,
        data_dir=str(PROJECT_DIR / "formula_dataset"),
        image_size=1024,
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
