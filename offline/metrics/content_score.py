import argparse
import io
import math
import os
import pickle
import random
import sys
from array import array
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm

try:
    from .generated_grid import (
        GeneratedImageGrid,
        gb2312_level1_characters,
    )
except ImportError:
    from generated_grid import (
        GeneratedImageGrid,
        gb2312_level1_characters,
    )


OFFLINE_DIR = Path(__file__).resolve().parents[1]
if str(OFFLINE_DIR) not in sys.path:
    sys.path.insert(0, str(OFFLINE_DIR))

from models.image_classifier import Content_Cls


IMAGE_SIZE = 64
BACKBONE_NAME = "vit_s8"
WARMUP_STEPS = 2000
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


def _resolve_checkpoint_path(path):
    path = Path(path)
    candidates = []
    pattern = (
        f"{path.stem}_{BACKBONE_NAME}_train*_val*{path.suffix}"
    )
    for candidate in path.parent.glob(pattern):
        try:
            val_accuracy = float(candidate.stem.rsplit("_val", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((val_accuracy, candidate))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    return path


def _read_lmdb_image(env, key):
    with env.begin() as transaction:
        value = transaction.get(key.encode("utf-8"))
    if value is None:
        raise KeyError(f"Missing LMDB key: {key}")
    with Image.open(io.BytesIO(value)) as image:
        return IMAGE_TRANSFORM(image.convert("RGB"))


def _load_checkpoint(model, path):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        expected_backbone = state.get("backbone", BACKBONE_NAME)
        if expected_backbone != model.backbone_name:
            raise ValueError(
                f"Checkpoint expects {expected_backbone}, "
                f"model uses {model.backbone_name}"
            )
        expected = state.get("num_classes")
        if (
            expected is not None
            and expected != model.cls_head.out_features
        ):
            raise ValueError(
                f"Checkpoint expects {expected} classes, "
                f"model has {model.cls_head.out_features}"
            )
        state = state["state_dict"]
    model.load_state_dict(state)


def build_content_classifier(
    num_classes=3755, pretrained_model="", device=None
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = Content_Cls(
        num_classes=num_classes,
        in_channels=3,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=False,
    ).to(device)
    if pretrained_model:
        _load_checkpoint(model, _resolve_checkpoint_path(pretrained_model))
    return model.eval()


class ContentScore:
    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, logits, targets):
        targets = targets.reshape(-1).to(logits.device).long()
        predictions = logits.argmax(dim=1)
        self.correct += (predictions == targets).sum().item()
        self.total += targets.numel()

    def compute(self):
        return self.correct / self.total if self.total else 0.0


@torch.no_grad()
def evaluate_content_score(model, data_loader, device=None):
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    was_training = model.training
    model.eval()
    metric = ContentScore()
    try:
        for images, labels in data_loader:
            images = images.to(device)
            if images.ndim == 3:
                images = images.unsqueeze(0)
            metric.update(model(images), labels.to(device))
    finally:
        model.train(was_training)
    return metric.compute()


class LmdbContentDataset(Dataset):
    def __init__(self, data_dir, *, max_writers=None):
        self.data_dir = Path(data_dir)
        self.characters = gb2312_level1_characters()
        self.char_to_id = {
            character: index
            for index, character in enumerate(self.characters)
        }
        writer_file = self.data_dir / "writer_train.pkl"
        if not writer_file.exists():
            writer_file = self.data_dir / "writer_test.pkl"
        with writer_file.open("rb") as file:
            writer_index = pickle.load(file)

        writer_items = sorted(
            writer_index.items(), key=lambda item: int(item[0])
        )
        if max_writers is not None:
            writer_items = writer_items[:max_writers]
        self.writer_ids = [writer for writer, _ in writer_items]
        self.sample_writers = array("H")
        self.sample_chars = array("H")
        for writer_index_value, (_, characters) in enumerate(writer_items):
            for character in characters:
                character_id = self.char_to_id.get(character)
                if character_id is None:
                    continue
                self.sample_writers.append(writer_index_value)
                self.sample_chars.append(character_id)
        if not self.sample_chars:
            raise ValueError("No images from the 3755 target classes found")
        self.labels = self.sample_chars
        self.num_classes = len(self.characters)
        self.env = None
        self.env_pid = None

    def _get_env(self):
        pid = os.getpid()
        if self.env is None or self.env_pid != pid:
            import lmdb

            self.env = lmdb.open(
                str(self.data_dir),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
            self.env_pid = pid
        return self.env

    def __len__(self):
        return len(self.sample_chars)

    def __getitem__(self, index):
        writer = self.writer_ids[self.sample_writers[index]]
        character_id = int(self.sample_chars[index])
        character = self.characters[character_id]
        image = _read_lmdb_image(
            self._get_env(), f"{writer}_{character}"
        )
        return image, character_id


def _writer_holdout_split(dataset, validation_writers, seed):
    writer_count = len(dataset.writer_ids)
    if not 0 <= validation_writers < writer_count:
        raise ValueError(
            "validation_writers must be between 0 and "
            f"{writer_count - 1}"
        )

    rng = random.Random(seed)
    validation_writer_indices = set(
        rng.sample(range(writer_count), validation_writers)
    )
    train_indices = []
    validation_indices = []
    for sample_index, writer_index in enumerate(dataset.sample_writers):
        if writer_index in validation_writer_indices:
            validation_indices.append(sample_index)
        else:
            train_indices.append(sample_index)
    validation_writer_ids = [
        dataset.writer_ids[index]
        for index in sorted(validation_writer_indices)
    ]
    return train_indices, validation_indices, validation_writer_ids


def _build_lr_scheduler(optimizer, epochs, steps_per_epoch):
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup_steps = min(WARMUP_STEPS, total_steps)

    def lr_multiplier(step):
        if warmup_steps and step < warmup_steps:
            return max(step / warmup_steps, 1e-3)
        cosine_steps = total_steps - warmup_steps
        if cosine_steps <= 0:
            return 1.0
        progress = min(
            (step - warmup_steps) / cosine_steps, 1.0
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_multiplier
    )


def _vit_optimizer_groups(model):
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            parameter.ndim == 1
            or name.endswith(".bias")
            or name.endswith(".cls_token")
            or name.endswith(".pos_embed")
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _scored_checkpoint_path(output_path, train_accuracy, val_accuracy):
    return output_path.with_name(
        f"{output_path.stem}_{BACKBONE_NAME}"
        f"_train{train_accuracy:.4f}"
        f"_val{val_accuracy:.4f}{output_path.suffix}"
    )


def _save_best_checkpoint(
    checkpoint,
    output_path,
    train_accuracy,
    val_accuracy,
    previous_path=None,
):
    checkpoint_path = _scored_checkpoint_path(
        output_path, train_accuracy, val_accuracy
    )
    torch.save(checkpoint, checkpoint_path)
    if previous_path is not None and previous_path != checkpoint_path:
        previous_path.unlink(missing_ok=True)
    return checkpoint_path


def train_content_classifier(
    data_dir,
    output_path,
    *,
    epochs=100,
    batch_size=128,
    learning_rate=3e-4,
    workers=8,
    validation_writers=5,
    seed=1001,
    device=None,
    max_writers=None,
    pretrained_backbone=False,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    data_dir = Path(data_dir)
    source_train_dataset = LmdbContentDataset(
        data_dir / "train", max_writers=max_writers
    )
    target_dataset = LmdbContentDataset(data_dir / "test")
    (
        target_train_indices,
        validation_indices,
        validation_writer_ids,
    ) = _writer_holdout_split(
        target_dataset, validation_writers, seed
    )
    train_dataset = ConcatDataset(
        [
            source_train_dataset,
            Subset(target_dataset, target_train_indices),
        ]
    )
    validation_dataset = (
        Subset(target_dataset, validation_indices)
        if validation_indices
        else None
    )
    if validation_dataset is None:
        raise ValueError(
            "validation_writers must hold out at least one writer"
        )
    print(
        "Content split: "
        f"source_train={len(source_train_dataset)} "
        f"target_train={len(target_train_indices)} "
        f"validation={len(validation_indices)} "
        f"validation_writers={validation_writer_ids}",
        flush=True,
    )

    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_dataset, shuffle=True, **common
    )
    validation_loader = (
        DataLoader(validation_dataset, shuffle=False, **common)
        if validation_dataset is not None
        else None
    )

    model = Content_Cls(
        num_classes=source_train_dataset.num_classes,
        in_channels=3,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    optimizer = torch.optim.AdamW(
        _vit_optimizer_groups(model),
        lr=learning_rate,
    )
    scheduler = _build_lr_scheduler(
        optimizer, epochs, len(train_loader)
    )
    use_amp = (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    best_checkpoint_path = None

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        total_loss = 0.0
        progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Content {epoch + 1}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
        )
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                logits = model(images)
                loss = F.cross_entropy(
                    logits,
                    labels,
                    label_smoothing=LABEL_SMOOTHING,
                )
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * labels.numel()
            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            total += labels.numel()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / max(total, 1):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )
        train_accuracy = correct / max(total, 1)
        validation_accuracy = evaluate_content_score(
            model, validation_loader, device
        )
        print(
            f"epoch={epoch + 1} "
            f"loss={total_loss / max(total, 1):.4f} "
            f"train_acc={train_accuracy:.4f} "
            f"val_acc={validation_accuracy}",
            flush=True,
        )
        checkpoint = {
            "state_dict": model.state_dict(),
            "num_classes": source_train_dataset.num_classes,
            "in_channels": 3,
            "backbone": BACKBONE_NAME,
            "image_size": IMAGE_SIZE,
            "patch_size": 8,
            "embed_dim": 384,
            "depth": 12,
            "num_heads": 6,
            "drop_path": 0.1,
            "warmup_steps": WARMUP_STEPS,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "epoch": epoch + 1,
            "train_accuracy": train_accuracy,
            "val_accuracy": validation_accuracy,
            "validation_writer_ids": validation_writer_ids,
            "split_seed": seed,
        }
        if validation_accuracy > best_accuracy:
            checkpoint_path = _save_best_checkpoint(
                checkpoint,
                output_path,
                train_accuracy,
                validation_accuracy,
                best_checkpoint_path,
            )
            best_accuracy = validation_accuracy
            best_checkpoint_path = checkpoint_path
            print(
                f"saved best checkpoint: {checkpoint_path}", flush=True
            )
    return best_accuracy


class FilePathContentDataset(Dataset):
    def __init__(self, files, characters, *, require_complete=True):
        self.grid = GeneratedImageGrid(
            files,
            characters=characters,
            require_complete=require_complete,
        )
        self.samples = [
            (path, character_id)
            for path, _, character_id in self.grid.samples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = IMAGE_TRANSFORM(image.convert("RGB"))
        return image, label


def compute_content_score(
    files,
    model,
    device,
    *,
    batch_size=32,
    num_workers=4,
):
    dataset = FilePathContentDataset(
        files,
        gb2312_level1_characters(),
        require_complete=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.device(device).type == "cuda",
    )
    accuracy = evaluate_content_score(model, loader, device)
    return {
        "accuracy": accuracy,
        "correct": round(accuracy * len(dataset)),
        "images": len(dataset),
        "writers": len(dataset.grid.writer_ids),
        "characters": len(dataset.grid.characters),
        "classes": 3755,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=OFFLINE_DIR / "offline_data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OFFLINE_DIR / "model_zoo" / "content_score.pth",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--validation-writers",
        type=int,
        default=5,
        help="Number of target writers held out exclusively for validation",
    )
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--max-writers", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    train_content_classifier(
        args.data_dir,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        validation_writers=args.validation_writers,
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
    )
