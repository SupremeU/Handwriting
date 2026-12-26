import argparse
import io
import os
import pickle
import random
import sys
from array import array
from collections import defaultdict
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


OFFLINE_DIR = Path(__file__).resolve().parents[1]
if str(OFFLINE_DIR) not in sys.path:
    sys.path.insert(0, str(OFFLINE_DIR))

from models.image_classifier import Content_Cls


IMAGE_SIZE = 64
BACKBONE_NAME = "resnet50"
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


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
        expected_backbone = state.get("backbone", "resnet18")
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
        _load_checkpoint(model, pretrained_model)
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


def _stratified_split(labels, validation_fraction, seed):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for index, label in enumerate(labels):
        grouped[int(label)].append(index)

    train_indices = []
    validation_indices = []
    for label in sorted(grouped):
        indices = grouped[label]
        rng.shuffle(indices)
        count = max(1, round(len(indices) * validation_fraction))
        count = min(count, max(len(indices) - 1, 0))
        validation_indices.extend(indices[:count])
        train_indices.extend(indices[count:])
    return train_indices, validation_indices


def train_content_classifier(
    data_dir,
    output_path,
    *,
    epochs=20,
    batch_size=128,
    learning_rate=3e-4,
    workers=8,
    validation_fraction=1.0,
    seed=1001,
    device=None,
    max_writers=None,
    pretrained_backbone=False,
    save_every=5,
):
    if not 0 <= validation_fraction <= 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    data_dir = Path(data_dir)
    train_dataset = LmdbContentDataset(
        data_dir / "train", max_writers=max_writers
    )
    validation_dataset = None
    if validation_fraction > 0:
        validation_full = LmdbContentDataset(data_dir / "test")
        if validation_fraction == 1:
            validation_dataset = validation_full
        else:
            _, validation_indices = _stratified_split(
                validation_full.labels, validation_fraction, seed
            )
            validation_dataset = Subset(
                validation_full, validation_indices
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
        num_classes=train_dataset.num_classes,
        in_channels=3,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    use_amp = (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if save_every < 0:
        raise ValueError("save_every must be non-negative")
    latest_path = output_path.with_name(
        f"{output_path.stem}_last{output_path.suffix}"
    )
    best_accuracy = -1.0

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
                loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.numel()
            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            total += labels.numel()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / max(total, 1):.4f}",
            )
        scheduler.step()

        validation_accuracy = None
        if validation_loader is not None:
            validation_accuracy = evaluate_content_score(
                model, validation_loader, device
            )
            score = validation_accuracy
        else:
            score = correct / max(total, 1)
        print(
            f"epoch={epoch + 1} "
            f"loss={total_loss / max(total, 1):.4f} "
            f"train_acc={correct / max(total, 1):.4f} "
            f"val_acc={validation_accuracy}",
            flush=True,
        )
        checkpoint = {
            "state_dict": model.state_dict(),
            "num_classes": train_dataset.num_classes,
            "in_channels": 3,
            "backbone": BACKBONE_NAME,
            "image_size": IMAGE_SIZE,
            "epoch": epoch + 1,
            "val_accuracy": validation_accuracy,
        }
        torch.save(checkpoint, latest_path)
        if save_every and (
            (epoch + 1) % save_every == 0 or epoch + 1 == epochs
        ):
            epoch_path = output_path.with_name(
                f"{output_path.stem}_epoch{epoch + 1:03d}"
                f"{output_path.suffix}"
            )
            torch.save(checkpoint, epoch_path)
            print(f"saved epoch checkpoint: {epoch_path}", flush=True)
        if score > best_accuracy:
            best_accuracy = score
            torch.save(checkpoint, output_path)
            print(f"saved best checkpoint: {output_path}", flush=True)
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
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--max-writers", type=int, default=None)
    parser.add_argument(
        "--pretrained-backbone",
        action="store_true",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    train_content_classifier(
        args.data_dir,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
        pretrained_backbone=args.pretrained_backbone,
        save_every=args.save_every,
    )
