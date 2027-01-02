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
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    from .generated_grid import GeneratedImageGrid
except ImportError:
    from generated_grid import GeneratedImageGrid


OFFLINE_DIR = Path(__file__).resolve().parents[1]
if str(OFFLINE_DIR) not in sys.path:
    sys.path.insert(0, str(OFFLINE_DIR))

from models.image_classifier import Style_Cls


IMAGE_SIZE = 64
BACKBONE_NAME = "multiscaleformer_style"
TRAIN_GROUP_SIZE = 10
STYLE_GROUP_SIZE = 5
STYLE_IMAGES_PER_WRITER = 50
TRIPLET_MARGIN = 1.0
TRIPLET_WEIGHT = 0.1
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


def _prepare_style_batch(images, device):
    if images.dtype == torch.uint8:
        images = images.to(device, non_blocking=True)
        if images.ndim == 4:
            images = images.unsqueeze(2).float().div_(127.5).sub_(1.0)
            return images.expand(-1, -1, 3, -1, -1).contiguous()
        if images.ndim == 3:
            images = images.unsqueeze(1).float().div_(127.5).sub_(1.0)
            return images.expand(-1, 3, -1, -1).contiguous()
        raise ValueError(f"Expected grayscale images, got {images.shape}")
    return images.to(device, non_blocking=True)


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
        pretrained_model = _resolve_checkpoint_path(pretrained_model)
        state = torch.load(pretrained_model, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            checkpoint_metadata = state
            if state.get("num_classes") is not None:
                num_classes = int(state["num_classes"])
    model = Style_Cls(
        num_classes=num_classes,
        in_channels=3,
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
            images = _prepare_style_batch(images, device)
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
                    target_class_ids,
                    dtype=torch.long,
                    device=logits.device,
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

        self.characters = sorted({character for _, characters in items for character in characters})
        char_to_index = {character: index for index, character in enumerate(self.characters)}
        self.writer_ids = [writer for writer, _ in items]
        self.sample_writers = array("H")
        self.sample_chars = array("H")
        self.labels = array("H")
        self.writer_ranges = {}
        for writer_index, (writer, characters) in enumerate(items):
            label = int(writer)
            start = len(self.sample_chars)
            for character in characters:
                self.sample_writers.append(writer_index)
                self.sample_chars.append(char_to_index[character])
                self.labels.append(label)
            self.writer_ranges[label] = (start, len(self.sample_chars))
        if not self.sample_chars:
            raise ValueError(f"No images found under {data_dir}")
        self.num_classes = max(self.labels) + 1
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
        return self.read_many([index])[0]

    def read_many(self, indices):
        indices = [int(index) for index in indices]
        keys = [
            f"{self.writer_ids[self.sample_writers[index]]}_"
            f"{self.characters[self.sample_chars[index]]}"
            for index in indices
        ]
        images = _read_lmdb_images(self._get_env(), keys)
        return list(zip(images, (int(self.labels[index]) for index in indices)))


class _GroupedStyleDataset(Dataset):
    """Group same-writer images for triplet and classification training."""

    def __init__(
        self,
        dataset,
        *,
        indices=None,
        label_offset=0,
        group_size=TRAIN_GROUP_SIZE,
    ):
        self.dataset = dataset
        self.label_offset = int(label_offset)
        self.group_size = int(group_size)
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2")
        self.member_indices = array("I")
        self.labels = array("I")

        if indices is None:
            for label in sorted(dataset.writer_ranges):
                start, end = dataset.writer_ranges[label]
                for group_start in range(
                    start, end - self.group_size + 1, self.group_size
                ):
                    self.member_indices.extend(
                        range(group_start, group_start + self.group_size)
                    )
                    self.labels.append(label + self.label_offset)
            return

        grouped = defaultdict(list)
        for index in indices:
            grouped[int(dataset.labels[index])].append(index)
        for label in sorted(grouped):
            grouped_indices = grouped[label]
            for start in range(
                0,
                len(grouped_indices) - self.group_size + 1,
                self.group_size,
            ):
                self.member_indices.extend(
                    grouped_indices[start : start + self.group_size]
                )
                self.labels.append(label + self.label_offset)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        start = index * self.group_size
        members = self.member_indices[start : start + self.group_size]
        images = [image for image, _ in self.dataset.read_many(members)]
        return (
            torch.stack(images),
            torch.tensor(int(self.labels[index]), dtype=torch.long),
        )


def _triplet_loss(group_embeddings, labels, criterion):
    batch_size, group_size, _ = group_embeddings.shape
    half = group_size // 2
    if batch_size < 2 or half == 0 or group_size % 2:
        return group_embeddings.new_zeros(())
    group_embeddings = F.normalize(group_embeddings, dim=-1)
    different_writer = labels[:, None] != labels[None, :]
    valid_rows = different_writer.any(dim=1)
    if not valid_rows.any():
        return group_embeddings.new_zeros(())
    scores = torch.rand(
        batch_size, batch_size, device=group_embeddings.device
    ).masked_fill(~different_writer, -1)
    negative_group = scores.argmax(dim=1)
    anchor = F.normalize(
        group_embeddings[valid_rows, :half].mean(dim=1), dim=-1
    )
    positive = F.normalize(
        group_embeddings[valid_rows, half:].mean(dim=1), dim=-1
    )
    negative = F.normalize(
        group_embeddings[negative_group[valid_rows], :half].mean(dim=1),
        dim=-1,
    )
    return criterion(anchor, positive, negative)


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
    epochs=100,
    batch_size=16,
    learning_rate=3e-4,
    workers=8,
    validation_fraction=0.01,
    seed=1001,
    device=None,
    max_writers=None,
    pretrained_backbone=False,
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
            validation_dataset = _GroupedStyleDataset(
                target_dataset,
                indices=validation_indices,
                group_size=STYLE_GROUP_SIZE,
            )
        else:
            target_train_indices = list(range(len(target_dataset)))
            validation_dataset = None

        target_offset = source_dataset.num_classes
        num_classes = target_offset + target_dataset.num_classes
        target_class_ids = tuple(range(target_offset, num_classes))
        train_dataset = ConcatDataset(
            [
                _GroupedStyleDataset(source_dataset),
                _GroupedStyleDataset(
                    target_dataset,
                    indices=target_train_indices,
                    label_offset=target_offset,
                ),
            ]
        )
    else:
        dataset = LmdbStyleDataset(data_dir, max_writers=max_writers)
        if validation_fraction > 0 and len(dataset) > 1:
            train_indices, validation_indices = _stratified_split(
                dataset.labels, validation_fraction, seed
            )
            validation_dataset = _GroupedStyleDataset(
                dataset,
                indices=validation_indices,
                group_size=STYLE_GROUP_SIZE,
            )
        else:
            train_indices = None
            validation_dataset = None
        train_dataset = _GroupedStyleDataset(
            dataset, indices=train_indices
        )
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
    if validation_loader is None:
        raise ValueError(
            "validation_fraction must reserve validation samples"
        )

    model = Style_Cls(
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
    best_accuracy = -1.0
    best_checkpoint_path = None
    triplet_criterion = torch.nn.TripletMarginLoss(
        margin=TRIPLET_MARGIN, p=2
    )

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        total_loss = 0.0
        classification_loss_total = 0.0
        triplet_loss_total = 0.0
        loss_group_total = 0
        progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Style {epoch + 1}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
        )
        for images, labels in progress:
            images = _prepare_style_batch(images, device)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            group_count = images.shape[1]
            flat_images = images.flatten(0, 1)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                logits, embeddings = model.forward_with_features(
                    flat_images
                )
            logits = logits.reshape(labels.numel(), group_count, -1)
            embeddings = embeddings.reshape(
                labels.numel(), group_count, -1
            )
            if group_count % STYLE_GROUP_SIZE:
                raise ValueError(
                    f"Training group size {group_count} must be divisible "
                    f"by scoring group size {STYLE_GROUP_SIZE}"
                )
            groups_per_pair = group_count // STYLE_GROUP_SIZE
            grouped_logits = logits.reshape(
                labels.numel(),
                groups_per_pair,
                STYLE_GROUP_SIZE,
                -1,
            ).float().mean(dim=2)
            class_targets = labels[:, None].expand(
                -1, groups_per_pair
            ).reshape(-1)
            classification_loss = F.cross_entropy(
                grouped_logits.flatten(0, 1), class_targets
            )
            triplet_loss = _triplet_loss(
                embeddings.float(), labels, triplet_criterion
            )
            loss = classification_loss + TRIPLET_WEIGHT * triplet_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.numel()
            classification_loss_total += (
                classification_loss.item() * labels.numel()
            )
            triplet_loss_total += triplet_loss.item() * labels.numel()
            loss_group_total += labels.numel()
            correct += (
                grouped_logits.flatten(0, 1).argmax(dim=1)
                == class_targets
            ).sum().item()
            total += class_targets.numel()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                cls=f"{classification_loss.item():.4f}",
                tri=f"{triplet_loss.item():.4f}",
                acc=f"{correct / max(total, 1):.4f}",
            )
        scheduler.step()

        train_accuracy = correct / max(total, 1)
        validation_accuracy = evaluate_style_score(
            model, validation_loader, device
        )

        print(
            f"epoch={epoch + 1} "
            f"loss={total_loss / max(loss_group_total, 1):.4f} "
            f"cls_loss="
            f"{classification_loss_total / max(loss_group_total, 1):.4f} "
            f"triplet_loss="
            f"{triplet_loss_total / max(loss_group_total, 1):.4f} "
            f"train_acc={train_accuracy:.4f} "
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
            "style_group_size": STYLE_GROUP_SIZE,
            "train_group_size": TRAIN_GROUP_SIZE,
            "triplet_weight": TRIPLET_WEIGHT,
            "image_size": IMAGE_SIZE,
            "epoch": epoch + 1,
            "train_accuracy": train_accuracy,
            "val_accuracy": validation_accuracy,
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


class FilePathStyleDataset(Dataset):
    def __init__(
        self,
        files,
        *,
        require_complete=False,
        group_size=STYLE_GROUP_SIZE,
        images_per_writer=STYLE_IMAGES_PER_WRITER,
    ):
        self.grid = GeneratedImageGrid(
            files, require_complete=require_complete
        )
        grouped = defaultdict(list)
        for path, writer_id, _ in self.grid.samples:
            grouped[writer_id].append(path)

        self.group_size = int(group_size)
        self.images_per_writer = int(images_per_writer)
        if self.images_per_writer % self.group_size:
            raise ValueError(
                "images_per_writer must be divisible by group_size"
            )
        self.samples = []
        for writer_id in range(len(self.grid.writer_ids)):
            paths = grouped[writer_id]
            if len(paths) < self.images_per_writer:
                raise ValueError(
                    f"Writer {writer_id} has {len(paths)} generated images; "
                    f"Style_score needs at least {self.images_per_writer}"
                )
            selected = self._evenly_spaced(
                paths, self.images_per_writer
            )
            for start in range(0, len(selected), self.group_size):
                self.samples.append(
                    (
                        selected[start : start + self.group_size],
                        writer_id,
                    )
                )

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
                images.append(IMAGE_TRANSFORM(image.convert("RGB")))
        return torch.stack(images), torch.tensor(label, dtype=torch.long)


@torch.no_grad()
def compute_style_score(
    files,
    model,
    device,
    *,
    batch_size=32,
    num_workers=4,
):
    dataset = FilePathStyleDataset(files, require_complete=False)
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
        "groups": len(dataset),
        "images": len(dataset) * dataset.group_size,
        "images_per_group": dataset.group_size,
        "images_per_writer": dataset.images_per_writer,
        "writers": len(dataset.grid.writer_ids),
        "characters": len(dataset.grid.characters),
        "classes": 60,
    }


if __name__ == "__main__":
    train_style_classifier(
        OFFLINE_DIR / "offline_data",
        OFFLINE_DIR / "model_zoo" / "style_score.pth",
        epochs=100,
        batch_size=16,
        learning_rate=3e-4,
        workers=8,
        validation_fraction=0.01,
        seed=1001,
        device=None,
        max_writers=None,
        pretrained_backbone=False,
    )
