import argparse
import io
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import lmdb
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm


OFFLINE_DIR = Path(__file__).resolve().parents[1]
if str(OFFLINE_DIR) not in sys.path:
    sys.path.insert(0, str(OFFLINE_DIR))

from models.image_classifier import Content_Cls


IMAGE_SIZE = 64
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
        expected = state.get("num_classes")
        if (
            expected is not None
            and expected != model.cls_head.out_features
        ):
            raise ValueError(
                f"Checkpoint expects {expected} writers, "
                f"model has {model.cls_head.out_features}"
            )
        state = state["state_dict"]
    model.load_state_dict(state)


def build_style_classifier(
    num_classes=60, pretrained_model="", device=None
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = Content_Cls(
        num_classes=num_classes,
        in_channels=3,
        pretrained_backbone=False,
    ).to(device)
    if pretrained_model:
        _load_checkpoint(model, pretrained_model)
    return model.eval()


class StyleScore:
    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, logits, targets):
        if logits.ndim == 3:
            logits = logits.mean(dim=1)
        targets = targets.reshape(-1).to(logits.device).long()
        predictions = logits.argmax(dim=1)
        self.correct += (predictions == targets).sum().item()
        self.total += targets.numel()

    def compute(self):
        return self.correct / self.total if self.total else 0.0


@torch.no_grad()
def evaluate_style_score(model, data_loader, device=None):
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    was_training = model.training
    model.eval()
    metric = StyleScore()
    try:
        for images, labels in data_loader:
            images = images.to(device)
            if images.ndim == 3:
                images = images.unsqueeze(0)
            if images.ndim == 4:
                logits = model(images)
            elif images.ndim == 5:
                batch, group_size, channels, height, width = images.shape
                logits = model(
                    images.reshape(
                        batch * group_size, channels, height, width
                    )
                ).reshape(batch, group_size, -1)
            else:
                raise ValueError(
                    f"Expected image shape [B, C, H, W] or "
                    f"[B, K, C, H, W], got {images.shape}"
                )
            metric.update(logits, labels.to(device))
    finally:
        model.train(was_training)
    return metric.compute()


class LmdbStyleDataset(Dataset):
    def __init__(self, data_dir, *, max_writers=None):
        self.data_dir = Path(data_dir)
        writer_file = self.data_dir / "writer_test.pkl"
        if not writer_file.exists():
            writer_file = self.data_dir / "writer_train.pkl"
        with writer_file.open("rb") as file:
            writer_index = pickle.load(file)
        items = sorted(writer_index.items(), key=lambda item: int(item[0]))
        if max_writers is not None:
            items = items[:max_writers]

        self.samples = []
        self.labels = []
        for writer, characters in items:
            label = int(writer)
            for character in characters:
                self.samples.append((f"{writer}_{character}", label))
                self.labels.append(label)
        if not self.samples:
            raise ValueError(f"No images found under {data_dir}")
        self.num_classes = max(self.labels) + 1
        self.env = None
        self.env_pid = None

    def _get_env(self):
        pid = os.getpid()
        if self.env is None or self.env_pid != pid:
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
        return len(self.samples)

    def __getitem__(self, index):
        key, label = self.samples[index]
        return _read_lmdb_image(self._get_env(), key), label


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


def train_style_classifier(
    data_dir,
    output_path,
    *,
    epochs=30,
    batch_size=128,
    learning_rate=1e-3,
    workers=8,
    validation_fraction=0.05,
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

    dataset = LmdbStyleDataset(data_dir, max_writers=max_writers)
    if validation_fraction > 0 and len(dataset) > 1:
        train_indices, validation_indices = _stratified_split(
            dataset.labels, validation_fraction, seed
        )
        train_dataset = Subset(dataset, train_indices)
        validation_dataset = Subset(dataset, validation_indices)
    else:
        train_dataset = dataset
        validation_dataset = None

    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    validation_loader = (
        DataLoader(validation_dataset, shuffle=False, **common)
        if validation_dataset is not None
        else None
    )

    model = Content_Cls(
        num_classes=dataset.num_classes,
        in_channels=3,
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
    best_accuracy = -1.0

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        total_loss = 0.0
        progress = tqdm(
            train_loader,
            desc=f"Style {epoch + 1}/{epochs}",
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
            validation_accuracy = evaluate_style_score(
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
        if score >= best_accuracy:
            best_accuracy = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "num_classes": dataset.num_classes,
                    "in_channels": 3,
                    "image_size": IMAGE_SIZE,
                },
                output_path,
            )
    return best_accuracy


@torch.no_grad()
def compute_style_score(
    files,
    model,
    device,
    *,
    style_images=5,
):
    groups = defaultdict(list)
    for path in files:
        stem = Path(path).stem
        if "-" not in stem:
            continue
        writer_text = stem.split("-", 1)[0]
        if writer_text.isdigit():
            groups[int(writer_text)].append(Path(path))
    if not groups:
        raise ValueError("No writer-labeled generated images found")

    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    used_images = 0
    try:
        for writer, paths in sorted(groups.items()):
            paths = sorted(paths)
            if len(paths) > style_images:
                if style_images == 1:
                    paths = paths[:1]
                else:
                    indices = [
                        round(i * (len(paths) - 1) / (style_images - 1))
                        for i in range(style_images)
                    ]
                    paths = [paths[index] for index in indices]
            images = []
            for path in paths:
                with Image.open(path) as image:
                    images.append(
                        IMAGE_TRANSFORM(image.convert("RGB"))
                    )
            images = torch.stack(images).to(device)
            logits = model(images).mean(dim=0)
            correct += int(logits.argmax().item() == writer)
            total += 1
            used_images += len(images)
    finally:
        model.train(was_training)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "writers": total,
        "images": used_images,
        "images_per_writer": style_images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=OFFLINE_DIR / "offline_data" / "test",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OFFLINE_DIR / "model_zoo" / "style_score.pth",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--max-writers", type=int, default=None)
    parser.add_argument(
        "--pretrained-backbone",
        action="store_true",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    train_style_classifier(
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
    )
