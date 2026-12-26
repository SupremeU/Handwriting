import argparse
import io
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm

try:
    from .generated_grid import GeneratedImageGrid
except ImportError:
    from generated_grid import GeneratedImageGrid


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
    checkpoint_metadata = {}
    backbone_name = BACKBONE_NAME
    if pretrained_model:
        state = torch.load(pretrained_model, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            checkpoint_metadata = state
            if state.get("num_classes") is not None:
                num_classes = int(state["num_classes"])
            # Checkpoints saved before the backbone metadata was added were
            # trained with ResNet18.
            backbone_name = str(state.get("backbone", "resnet18"))
    model = Content_Cls(
        num_classes=num_classes,
        in_channels=3,
        backbone_name=backbone_name,
        pretrained_backbone=False,
    ).to(device)
    if pretrained_model:
        _load_checkpoint(model, pretrained_model)
    target_class_ids = checkpoint_metadata.get("target_class_ids")
    model.target_class_ids = (
        tuple(target_class_ids) if target_class_ids else None
    )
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
            target_class_ids = getattr(model, "target_class_ids", None)
            if target_class_ids is not None:
                class_index = torch.tensor(
                    target_class_ids, dtype=torch.long, device=logits.device
                )
                logits = logits.index_select(-1, class_index)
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
        return len(self.samples)

    def __getitem__(self, index):
        key, label = self.samples[index]
        return _read_lmdb_image(self._get_env(), key), label


class _OffsetLabelDataset(Dataset):
    def __init__(self, dataset, indices, label_offset):
        self.dataset = dataset
        self.indices = list(indices)
        self.label_offset = int(label_offset)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return image, label + self.label_offset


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
    learning_rate=3e-4,
    workers=8,
    validation_fraction=0.01,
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
    if (data_dir / "train").is_dir() and (data_dir / "test").is_dir():
        source_dataset = LmdbStyleDataset(
            data_dir / "train", max_writers=max_writers
        )
        target_dataset = LmdbStyleDataset(data_dir / "test")
        if validation_fraction > 0 and len(target_dataset) > 1:
            target_train_indices, validation_indices = _stratified_split(
                target_dataset.labels, validation_fraction, seed
            )
            validation_dataset = Subset(target_dataset, validation_indices)
        else:
            target_train_indices = list(range(len(target_dataset)))
            validation_dataset = None
        target_offset = source_dataset.num_classes
        train_dataset = ConcatDataset(
            [
                source_dataset,
                _OffsetLabelDataset(
                    target_dataset, target_train_indices, target_offset
                ),
            ]
        )
        num_classes = target_offset + target_dataset.num_classes
        target_class_ids = tuple(
            range(target_offset, num_classes)
        )
    else:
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
        num_classes = dataset.num_classes
        target_class_ids = None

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
        num_classes=num_classes,
        in_channels=3,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    model.target_class_ids = target_class_ids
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
            desc=f"Style {epoch + 1}/{epochs}",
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
        checkpoint = {
            "state_dict": model.state_dict(),
            "num_classes": num_classes,
            "in_channels": 3,
            "backbone": BACKBONE_NAME,
            "target_class_ids": (
                list(target_class_ids)
                if target_class_ids is not None
                else None
            ),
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


class FilePathStyleDataset(Dataset):
    def __init__(self, files, *, require_complete=True):
        self.grid = GeneratedImageGrid(
            files, require_complete=require_complete
        )
        self.samples = [
            (path, writer_id)
            for path, writer_id, _ in self.grid.samples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = IMAGE_TRANSFORM(image.convert("RGB"))
        return image, label


@torch.no_grad()
def compute_style_score(
    files,
    model,
    device,
    *,
    batch_size=32,
    num_workers=4,
):
    dataset = FilePathStyleDataset(files, require_complete=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.device(device).type == "cuda",
    )
    accuracy = evaluate_style_score(model, loader, device)
    return {
        "accuracy": accuracy,
        "correct": round(accuracy * len(dataset)),
        "images": len(dataset),
        "writers": len(dataset.grid.writer_ids),
        "characters": len(dataset.grid.characters),
        "classes": 60,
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
        default=OFFLINE_DIR / "model_zoo" / "style_score.pth",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.01)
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
        save_every=args.save_every,
    )
