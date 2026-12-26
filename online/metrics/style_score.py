import argparse
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm

from metrics.generated_grid import GeneratedImageGrid
from models.image_classifier import Content_Cls


IMAGE_SIZE = 64
BACKBONE_NAME = "resnet50"
ONLINE_DIR = Path(__file__).resolve().parents[1]
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)


def _normalize(images):
    return images.to(torch.float32) / 127.5 - 1.0


def _stratified_split(labels, validation_fraction, seed):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for index, label in enumerate(labels):
        grouped[label].append(index)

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
    """Writer-classification accuracy for handwriting images or groups."""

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


class GeneratedStyleImageDataset(Dataset):
    """All images in the deterministic 60-writer by 3755-character grid."""

    def __init__(self, image_dir, *, require_complete=True):
        self.grid = GeneratedImageGrid(
            image_dir, require_complete=require_complete
        )
        self.samples = [
            (path, writer_id)
            for path, writer_id, _ in self.grid.samples
        ]
        self.num_classes = len(self.grid.writer_ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = IMAGE_TRANSFORM(image.convert("L"))
        return image, label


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
                images = images.unsqueeze(1)
            if images.ndim != 4:
                raise ValueError(
                    f"Expected image shape [B, K, H, W], got {images.shape}"
                )
            batch, group_size, height, width = images.shape
            if group_size == 1:
                logits = model(images)
            else:
                logits = model(
                    images.reshape(batch * group_size, 1, height, width)
                ).reshape(batch, group_size, -1)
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


class StyleImageDataset(Dataset):
    def __init__(
        self,
        image_dir,
        *,
        max_writers=None,
        max_samples=None,
    ):
        paths = sorted(
            Path(image_dir).glob("*.pkl"),
            key=lambda path: int(path.stem),
        )
        if max_writers is not None:
            paths = paths[:max_writers]
        if not paths:
            raise FileNotFoundError(
                f"No writer pkl files found under {image_dir}"
            )

        self.images = []
        self.labels = []
        for path in paths:
            writer_id = int(path.stem)
            with path.open("rb") as file:
                images = pickle.load(file)
            for array in images.values():
                array = np.asarray(array, dtype=np.uint8)
                if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(
                        f"Expected 64x64 image in {path}, got {array.shape}"
                    )
                self.images.append(array)
                self.labels.append(writer_id)
                if max_samples is not None and len(self.images) >= max_samples:
                    break
            if max_samples is not None and len(self.images) >= max_samples:
                break

        self.num_classes = max(self.labels) + 1

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).float().unsqueeze(0)
        image = _normalize(image)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return image, label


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


def train_style_classifier(
    image_dir,
    output_path,
    *,
    target_image_dir=None,
    epochs=30,
    batch_size=128,
    learning_rate=3e-4,
    workers=8,
    validation_fraction=0.01,
    seed=1001,
    device=None,
    max_writers=None,
    max_samples=None,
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

    if target_image_dir is not None:
        source_dataset = StyleImageDataset(
            image_dir,
            max_writers=max_writers,
            max_samples=max_samples,
        )
        target_dataset = StyleImageDataset(target_image_dir)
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
        dataset = StyleImageDataset(
            image_dir,
            max_writers=max_writers,
            max_samples=max_samples,
        )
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

    pin_memory = device.type == "cuda"
    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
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
        num_classes=num_classes,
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
        train_correct = 0
        train_total = 0
        train_loss = 0.0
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

            train_loss += loss.item() * labels.numel()
            train_correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            train_total += labels.numel()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{train_correct / train_total:.4f}",
            )
        scheduler.step()

        validation_accuracy = None
        if validation_loader is not None:
            validation_accuracy = evaluate_style_score(
                model, validation_loader, device
            )
            score = validation_accuracy
        else:
            score = train_correct / max(train_total, 1)

        print(
            f"epoch={epoch + 1} "
            f"train_loss={train_loss / max(train_total, 1):.4f} "
            f"train_acc={train_correct / max(train_total, 1):.4f} "
            f"val_acc={validation_accuracy}",
            flush=True,
        )
        checkpoint = {
            "state_dict": model.state_dict(),
            "num_classes": num_classes,
            "in_channels": 1,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=ONLINE_DIR / "online_data" / "train_img",
    )
    parser.add_argument(
        "--target-image-dir",
        type=Path,
        default=ONLINE_DIR / "online_data" / "test_img",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--max-writers", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--pretrained-backbone",
        action="store_true",
        help="Use ImageNet-pretrained ResNet50 layers for the classifier",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    train_style_classifier(
        args.image_dir,
        args.output,
        target_image_dir=args.target_image_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
        max_samples=args.max_samples,
        pretrained_backbone=args.pretrained_backbone,
        save_every=args.save_every,
    )
