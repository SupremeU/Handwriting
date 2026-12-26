import pickle
import random
from array import array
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
STYLE_SAMPLES = 15
TRIPLET_MARGIN = 1.0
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
    if pretrained_model:
        state = torch.load(pretrained_model, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            checkpoint_metadata = state
            if state.get("num_classes") is not None:
                num_classes = int(state["num_classes"])
    model = Content_Cls(
        num_classes=num_classes,
        backbone_name=BACKBONE_NAME,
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
    """Group generated images into fixed-size writer samples."""

    def __init__(
        self,
        image_dir,
        *,
        require_complete=False,
        samples_per_writer=STYLE_SAMPLES,
    ):
        self.grid = GeneratedImageGrid(
            image_dir, require_complete=require_complete
        )
        grouped = defaultdict(list)
        for path, writer_id, _ in self.grid.samples:
            grouped[writer_id].append(path)

        self.samples = []
        for writer_id in range(len(self.grid.writer_ids)):
            paths = grouped[writer_id]
            if len(paths) < samples_per_writer:
                raise ValueError(
                    f"Writer {writer_id} has {len(paths)} generated images; "
                    f"Style_score needs at least {samples_per_writer}"
                )
            self.samples.append(
                (self._evenly_spaced(paths, samples_per_writer), writer_id)
            )
        self.samples_per_writer = samples_per_writer
        self.num_classes = len(self.grid.writer_ids)

    @staticmethod
    def _evenly_spaced(items, count):
        if count == 1:
            return [items[0]]
        indices = [
            round(index * (len(items) - 1) / (count - 1))
            for index in range(count)
        ]
        return [items[index] for index in indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        paths, label = self.samples[index]
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(IMAGE_TRANSFORM(image.convert("L")))
        return torch.stack(images), torch.tensor(label, dtype=torch.long)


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
                    target_class_ids,
                    dtype=torch.long,
                    device=logits.device,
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
        self.writer_ranges = {}
        for path in paths:
            writer_id = int(path.stem)
            start = len(self.images)
            with path.open("rb") as file:
                images = pickle.load(file)
            for array in images.values():
                image = np.asarray(array, dtype=np.uint8)
                if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(
                        f"Expected 64x64 image in {path}, got {image.shape}"
                    )
                self.images.append(image)
                self.labels.append(writer_id)
                if max_samples is not None and len(self.images) >= max_samples:
                    break
            self.writer_ranges[writer_id] = (start, len(self.images))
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


class _PairedStyleDataset(Dataset):
    """Group two images from the same writer for triplet training."""

    def __init__(self, dataset, *, indices=None, label_offset=0):
        self.dataset = dataset
        self.label_offset = int(label_offset)
        self.first_indices = array("I")
        self.second_indices = array("I")
        self.labels = array("I")

        if indices is None:
            for label in sorted(dataset.writer_ranges):
                start, end = dataset.writer_ranges[label]
                for index in range(start, end - 1, 2):
                    self.first_indices.append(index)
                    self.second_indices.append(index + 1)
                    self.labels.append(label + self.label_offset)
            return

        grouped = defaultdict(list)
        for index in indices:
            grouped[int(dataset.labels[index])].append(index)
        for label in sorted(grouped):
            grouped_indices = grouped[label]
            for start in range(0, len(grouped_indices) - 1, 2):
                self.first_indices.append(grouped_indices[start])
                self.second_indices.append(grouped_indices[start + 1])
                self.labels.append(label + self.label_offset)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        first_image, _ = self.dataset[int(self.first_indices[index])]
        second_image, _ = self.dataset[int(self.second_indices[index])]
        return (
            torch.stack((first_image, second_image)),
            torch.tensor(int(self.labels[index]), dtype=torch.long),
        )


def _triplet_loss(anchor, positive, labels, criterion):
    if labels.numel() < 2:
        return anchor.new_zeros(())
    different_writer = labels[:, None] != labels[None, :]
    valid_rows = different_writer.any(dim=1)
    if not valid_rows.any():
        return anchor.new_zeros(())
    scores = torch.rand(
        labels.numel(), labels.numel(), device=anchor.device
    ).masked_fill(~different_writer, -1)
    negative_index = scores.argmax(dim=1)
    return criterion(
        anchor[valid_rows],
        positive[valid_rows],
        anchor[negative_index[valid_rows]],
    )


def train_style_classifier(
    image_dir,
    output_path,
    *,
    target_image_dir=None,
    epochs=30,
    batch_size=64,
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
        num_classes = target_offset + target_dataset.num_classes
        target_class_ids = tuple(range(target_offset, num_classes))
        train_dataset = ConcatDataset(
            [
                _PairedStyleDataset(source_dataset),
                _PairedStyleDataset(
                    target_dataset,
                    indices=target_train_indices,
                    label_offset=target_offset,
                ),
            ]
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
            validation_dataset = Subset(dataset, validation_indices)
        else:
            train_indices = None
            validation_dataset = None
        train_dataset = _PairedStyleDataset(dataset, indices=train_indices)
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
    triplet_criterion = torch.nn.TripletMarginLoss(
        margin=TRIPLET_MARGIN, p=2
    )

    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        train_pairs = 0
        train_loss = 0.0
        train_cls_loss = 0.0
        train_triplet_loss = 0.0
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
            pair_count = images.shape[1]
            flat_images = images.flatten(0, 1)
            class_targets = labels.repeat_interleave(pair_count)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                logits, embeddings = model.forward_with_features(
                    flat_images
                )
            classification_loss = F.cross_entropy(
                logits.float(), class_targets
            )
            anchor = embeddings[0::pair_count].float()
            positive = embeddings[1::pair_count].float()
            triplet_loss = _triplet_loss(
                anchor, positive, labels, triplet_criterion
            )
            loss = classification_loss + triplet_loss
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.numel()
            train_pairs += labels.numel()
            train_cls_loss += classification_loss.item() * labels.numel()
            train_triplet_loss += triplet_loss.item() * labels.numel()
            train_correct += (
                logits.argmax(dim=1) == class_targets
            ).sum().item()
            train_total += class_targets.numel()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                cls=f"{classification_loss.item():.4f}",
                tri=f"{triplet_loss.item():.4f}",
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
            f"train_loss={train_loss / max(train_pairs, 1):.4f} "
            f"cls_loss={train_cls_loss / max(train_pairs, 1):.4f} "
            f"triplet_loss="
            f"{train_triplet_loss / max(train_pairs, 1):.4f} "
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
    train_style_classifier(
        ONLINE_DIR / "online_data" / "train_img",
        ONLINE_DIR / "model_zoo" / "style_score.pth",
        target_image_dir=ONLINE_DIR / "online_data" / "test_img",
        epochs=30,
        batch_size=64,
        learning_rate=3e-4,
        workers=8,
        validation_fraction=0.01,
        seed=1001,
        device=None,
        max_writers=None,
        max_samples=None,
        pretrained_backbone=False,
        save_every=5,
    )
