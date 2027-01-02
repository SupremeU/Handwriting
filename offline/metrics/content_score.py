import argparse
import inspect
import io
import os
import pickle
import sys
from array import array
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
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

try:
    from .content_split import (
        VALIDATION_SAMPLES_PER_CLASS,
        VALIDATION_SPLIT_SEED,
        split_content_test_indices,
    )
except ImportError:
    from content_split import (
        VALIDATION_SAMPLES_PER_CLASS,
        VALIDATION_SPLIT_SEED,
        split_content_test_indices,
    )


OFFLINE_DIR = Path(__file__).resolve().parents[1]
if str(OFFLINE_DIR) not in sys.path:
    sys.path.insert(0, str(OFFLINE_DIR))

from models.image_classifier import (
    CONTENT_BACKBONE_NAME,
    CONTENT_DEPTHS,
    CONTENT_EMBED_DIM,
    CONTENT_FEATURE_DIM,
    CONTENT_HEADS,
    CONTENT_PATCH_SIZE,
    CONTENT_WINDOW_SIZE,
    Content_Cls,
)


IMAGE_SIZE = 64
BACKBONE_NAME = CONTENT_BACKBONE_NAME
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.0
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


def _resolve_checkpoint_path(path):
    path = Path(path)
    for pattern in (
        f"{path.stem}_{BACKBONE_NAME}_val10_train*_val*{path.suffix}",
        f"{path.stem}_{BACKBONE_NAME}_train*_val*{path.suffix}",
    ):
        candidates = []
        for candidate in path.parent.glob(pattern):
            try:
                val_accuracy = float(candidate.stem.rsplit("_val", 1)[1])
            except (IndexError, ValueError):
                continue
            candidates.append((val_accuracy, candidate))
        if candidates:
            return max(candidates, key=lambda item: item[0])[1]
    return path


def _read_lmdb_images(env, keys):
    with env.begin(write=False) as transaction:
        values = [transaction.get(key.encode("utf-8")) for key in keys]
    images = []
    for key, value in zip(keys, values):
        if value is None:
            raise KeyError(f"Missing LMDB key: {key}")
        with Image.open(io.BytesIO(value)) as image:
            if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} for {key}, got {image.size}")
            array = np.array(image.convert("L"), dtype=np.uint8, copy=True)
        images.append(torch.from_numpy(array))
    return images


def _prepare_content_batch(images, device, *, channels_last=False):
    if images.dtype == torch.uint8:
        if images.ndim != 3:
            raise ValueError(f"Expected a batch of grayscale images, got {images.shape}")
        # Decode and transfer one uint8 channel per image. The score model still
        # receives the same three normalized channels as before.
        images = images.to(device, non_blocking=True)
        images = images.unsqueeze(1).float().div_(127.5).sub_(1.0)
        images = images.expand(-1, 3, -1, -1)
    else:
        images = images.to(device, non_blocking=True)
        if images.ndim == 3:
            images = images.unsqueeze(0)
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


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
            images = _prepare_content_batch(
                images, device, channels_last=device.type == "cuda"
            )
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

            if self.env is not None:
                self.env.close()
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
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        labels = [int(self.sample_chars[index]) for index in indices]
        keys = [
            f"{self.writer_ids[self.sample_writers[index]]}_"
            f"{self.characters[label]}"
            for index, label in zip(indices, labels)
        ]
        images = _read_lmdb_images(self._get_env(), keys)
        return list(zip(images, labels))


class _CombinedContentDataset(Dataset):
    """Keep batched LMDB reads when mixing source and target samples."""

    def __init__(self, source, target):
        self.source = source
        self.target = target
        self.source_length = len(source)

    def __len__(self):
        return self.source_length + len(self.target)

    def _check_index(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return index

    def __getitem__(self, index):
        index = self._check_index(index)
        if index < self.source_length:
            return self.source[index]
        return self.target[index - self.source_length]

    def __getitems__(self, indices):
        indices = [self._check_index(index) for index in indices]
        results = [None] * len(indices)
        for dataset, items in (
            (
                self.source,
                [
                    (position, index)
                    for position, index in enumerate(indices)
                    if index < self.source_length
                ],
            ),
            (
                self.target,
                [
                    (position, index - self.source_length)
                    for position, index in enumerate(indices)
                    if index >= self.source_length
                ],
            ),
        ):
            if not items:
                continue
            sample_indices = [index for _, index in items]
            get_batch = getattr(dataset, "__getitems__", None)
            samples = (
                get_batch(sample_indices)
                if callable(get_batch)
                else [dataset[index] for index in sample_indices]
            )
            for (position, _), sample in zip(items, samples):
                results[position] = sample
        return results


def _build_lr_scheduler(optimizer, epochs):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )


def _scored_checkpoint_path(output_path, train_accuracy, val_accuracy):
    return output_path.with_name(
        f"{output_path.stem}_{BACKBONE_NAME}_val10"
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
    learning_rate=1e-4,
    workers=8,
    seed=1001,
    device=None,
    max_writers=None,
    pretrained_backbone=False,
):
    if batch_size < 2:
        raise ValueError("Content Score with BatchNorm requires batch_size >= 2")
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
    test_dataset = LmdbContentDataset(data_dir / "test")
    validation_indices, target_train_indices = split_content_test_indices(
        test_dataset.labels,
        test_dataset.sample_writers,
        test_dataset.writer_ids,
        test_dataset.num_classes,
    )
    validation_dataset = Subset(test_dataset, validation_indices)
    target_train_dataset = Subset(test_dataset, target_train_indices)
    train_dataset = _CombinedContentDataset(
        source_train_dataset, target_train_dataset
    )
    if len(train_dataset) % batch_size == 1:
        raise ValueError(
            "The final train batch would contain one image; "
            "choose a different batch_size for BatchNorm"
        )
    validation_writer_ids = list(test_dataset.writer_ids)
    print(
        "Content split: "
        f"source_train={len(source_train_dataset)} "
        f"target_train={len(target_train_dataset)} "
        f"train_total={len(train_dataset)} "
        f"validation={len(validation_dataset)} "
        f"validation_writers={validation_writer_ids}",
        flush=True,
    )

    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    if workers > 0:
        common["prefetch_factor"] = 4
    train_loader = DataLoader(
        train_dataset, shuffle=True, **common
    )
    validation_loader = DataLoader(
        validation_dataset, shuffle=False, **common
    )

    model = Content_Cls(
        num_classes=source_train_dataset.num_classes,
        in_channels=3,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    use_fused_adamw = (
        device.type == "cuda"
        and "fused" in inspect.signature(torch.optim.AdamW).parameters
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
        **({"fused": True} if use_fused_adamw else {}),
    )
    scheduler = _build_lr_scheduler(optimizer, epochs)
    use_amp = (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    best_checkpoint_path = None

    for epoch in range(epochs):
        model.train()
        correct = torch.zeros((), device=device, dtype=torch.int64)
        total = 0
        total_loss = torch.zeros((), device=device)
        progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Content {epoch + 1}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
        )
        for batch_index, (images, labels) in enumerate(progress, 1):
            images = _prepare_content_batch(
                images, device, channels_last=device.type == "cuda"
            )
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

            total_loss += loss.detach() * labels.numel()
            correct += (
                logits.argmax(dim=1) == labels
            ).sum()
            total += labels.numel()
            if batch_index % 25 == 0 or batch_index == len(train_loader):
                progress.set_postfix(
                    loss=f"{loss.item():.4f}",
                    acc=f"{correct.item() / max(total, 1):.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )
        scheduler.step()
        train_accuracy = correct.item() / max(total, 1)
        validation_accuracy = evaluate_content_score(
            model, validation_loader, device
        )
        print(
            f"epoch={epoch + 1} "
            f"loss={total_loss.item() / max(total, 1):.4f} "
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
            "swin_patch_size": CONTENT_PATCH_SIZE,
            "swin_window_size": CONTENT_WINDOW_SIZE,
            "swin_embed_dim": CONTENT_EMBED_DIM,
            "swin_depths": CONTENT_DEPTHS,
            "swin_heads": CONTENT_HEADS,
            "feature_dim": CONTENT_FEATURE_DIM,
            "feature_norm": "batchnorm1d",
            "pretrained_backbone": False,
            "warmup_steps": 0,
            "learning_rate": learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "weight_decay_scope": "all_parameters",
            "fused_adamw": use_fused_adamw,
            "channels_last": device.type == "cuda",
            "scheduler_interval": "epoch",
            "label_smoothing": LABEL_SMOOTHING,
            "epoch": epoch + 1,
            "train_accuracy": train_accuracy,
            "val_accuracy": validation_accuracy,
            "validation_writer_ids": validation_writer_ids,
            "validation_scope": "ten_writers_per_class",
            "validation_samples_per_class": VALIDATION_SAMPLES_PER_CLASS,
            "validation_samples": len(validation_dataset),
            "source_train_samples": len(source_train_dataset),
            "target_train_samples": len(target_train_dataset),
            "validation_split_seed": VALIDATION_SPLIT_SEED,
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
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=8)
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
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
    )
