import argparse
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, IterableDataset, Subset
from torchvision import transforms
from tqdm import tqdm

from metrics.generated_grid import (
    GeneratedImageGrid,
    gb2312_level1_characters,
)
from metrics.content_split import (
    VALIDATION_SAMPLES_PER_CLASS,
    VALIDATION_SPLIT_SEED,
    split_content_test_indices,
)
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
ONLINE_DIR = Path(__file__).resolve().parents[1]
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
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
    num_classes, pretrained_model="", device=None
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = Content_Cls(
        num_classes=num_classes,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=False,
    ).to(device)
    if pretrained_model:
        _load_checkpoint(model, _resolve_checkpoint_path(pretrained_model))
    return model.eval()


class ContentScore:
    """Character-classification accuracy for rendered handwriting images."""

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
                images = images.unsqueeze(1)
            logits = model(images)
            metric.update(logits, labels.to(device))
    finally:
        model.train(was_training)
    return metric.compute()


def load_characters(path=None):
    canonical = gb2312_level1_characters()
    if path is None:
        return canonical
    with Path(path).open("rb") as file:
        characters = pickle.load(file)
    if isinstance(characters, (str, dict)):
        characters = list(characters)
    else:
        characters = list(characters)
    if set(canonical) - set(characters):
        raise ValueError(
            "The content character list must contain all 3755 "
            "GB2312 level-1 characters"
        )
    return canonical


class GeneratedContentImageDataset(Dataset):
    def __init__(
        self,
        image_dir,
        character_file=None,
        *,
        require_complete=True,
    ):
        self.characters = load_characters(character_file)
        self.grid = GeneratedImageGrid(
            image_dir,
            characters=self.characters,
            require_complete=require_complete,
        )
        self.samples = [
            (path, character_id)
            for path, _, character_id in self.grid.samples
        ]
        self.num_classes = len(self.characters)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = IMAGE_TRANSFORM(image.convert("L"))
        return image, label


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


class ContentImageDataset(Dataset):
    def __init__(self, image_dir, *, max_writers=None):
        self.characters = gb2312_level1_characters()
        self.char_to_id = {
            character: index
            for index, character in enumerate(self.characters)
        }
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
        self.writer_ids = [path.stem for path in paths]
        self.sample_writers = []
        for writer_index, path in enumerate(paths):
            with path.open("rb") as file:
                images = pickle.load(file)
            for character, array in images.items():
                label = self.char_to_id.get(character)
                if label is None:
                    continue
                array = np.asarray(array, dtype=np.uint8)
                if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(
                        f"Expected 64x64 image in {path}, got {array.shape}"
                    )
                self.images.append(array)
                self.labels.append(label)
                self.sample_writers.append(writer_index)
        if not self.images:
            raise ValueError("No images from the 3755 target classes found")
        self.num_classes = len(self.characters)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).float().unsqueeze(0)
        image = image / 127.5 - 1.0
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return image, label


class ContentTrainBatches(IterableDataset):
    def __init__(
        self,
        image_dir,
        *,
        batch_size=128,
        seed=1001,
        max_writers=None,
        num_workers=1,
        writer_pool_size=4,
    ):
        self.paths = sorted(
            Path(image_dir).glob("*.pkl"),
            key=lambda path: int(path.stem),
        )
        if max_writers is not None:
            self.paths = self.paths[:max_writers]
        if not self.paths:
            raise FileNotFoundError(
                f"No writer pkl files found under {image_dir}"
            )
        self.characters = gb2312_level1_characters()
        self.char_to_id = {
            character: index
            for index, character in enumerate(self.characters)
        }
        self.num_classes = len(self.characters)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")
        if writer_pool_size < 1:
            raise ValueError("writer_pool_size must be at least 1")
        self.num_workers = int(num_workers)
        self.writer_pool_size = int(writer_pool_size)
        self.num_samples = 0
        writer_counts = []
        for path in self.paths:
            with path.open("rb") as file:
                images = pickle.load(file)
            count = sum(
                character in self.char_to_id for character in images
            )
            self.num_samples += count
            writer_counts.append(count)
        self.total_batches = sum(
            math.ceil(
                sum(writer_counts[worker_id :: self.num_workers])
                / self.batch_size
            )
            for worker_id in range(self.num_workers)
        )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total_batches

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            worker_count = 1
        else:
            worker_id = worker_info.id
            worker_count = worker_info.num_workers

        paths = self.paths[worker_id::worker_count]
        rng = random.Random(
            self.seed + self.epoch * 100003 + worker_id * 97
        )
        rng.shuffle(paths)
        path_iterator = iter(paths)
        active_writers = []

        def refill_writers():
            while (
                len(active_writers) < self.writer_pool_size
            ):
                try:
                    path = next(path_iterator)
                except StopIteration:
                    return
                with path.open("rb") as file:
                    images = pickle.load(file)
                samples = []
                for character, array in images.items():
                    label = self.char_to_id.get(character)
                    if label is None:
                        continue
                    array = np.asarray(array, dtype=np.uint8)
                    if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
                        raise ValueError(
                            f"Expected 64x64 image in {path}, "
                            f"got {array.shape}"
                        )
                    samples.append((array, label))
                if samples:
                    rng.shuffle(samples)
                    active_writers.append([samples, 0])

        def make_batch(chunk):
            stacked = np.stack([array for array, _ in chunk], axis=0)
            batch = (
                torch.from_numpy(stacked)
                .float()
                .unsqueeze(1)
                .div_(127.5)
                .sub_(1.0)
            )
            labels = torch.tensor(
                [label for _, label in chunk],
                dtype=torch.long,
            )
            return batch, labels

        batch_samples = []
        refill_writers()
        while active_writers:
            for cursor in active_writers:
                samples, sample_index = cursor
                batch_samples.append(samples[sample_index])
                cursor[1] = sample_index + 1
                if len(batch_samples) == self.batch_size:
                    yield make_batch(batch_samples)
                    batch_samples = []
            active_writers = [
                cursor
                for cursor in active_writers
                if cursor[1] < len(cursor[0])
            ]
            refill_writers()
        if batch_samples:
            yield make_batch(batch_samples)


def train_content_classifier(
    image_dir,
    output_path,
    *,
    validation_dir=None,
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

    source_train_dataset = ContentImageDataset(
        image_dir,
        max_writers=max_writers,
    )
    pin_memory = device.type == "cuda"
    if validation_dir is None:
        raise ValueError(
            "validation_dir is required to select the best checkpoint"
        )
    test_dataset = ContentImageDataset(validation_dir)
    validation_indices, target_train_indices = split_content_test_indices(
        test_dataset.labels,
        test_dataset.sample_writers,
        test_dataset.writer_ids,
        test_dataset.num_classes,
    )
    validation_dataset = Subset(test_dataset, validation_indices)
    target_train_dataset = Subset(test_dataset, target_train_indices)
    train_dataset = ConcatDataset(
        [source_train_dataset, target_train_dataset]
    )
    if len(train_dataset) % batch_size == 1:
        raise ValueError(
            "The final train batch would contain one image; "
            "choose a different batch_size for BatchNorm"
        )
    validation_writer_ids = list(test_dataset.writer_ids)
    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **common,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common,
    )
    print(
        "Content split: "
        f"source_train={len(source_train_dataset)} "
        f"target_train={len(target_train_dataset)} "
        f"train_total={len(train_dataset)} "
        f"validation={len(validation_dataset)} "
        f"validation_writers={validation_writer_ids}",
        flush=True,
    )

    model = Content_Cls(
        num_classes=source_train_dataset.num_classes,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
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
        scheduler.step()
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
            "in_channels": 1,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=ONLINE_DIR / "online_data" / "train_img",
        help="Training images; defaults to the training split",
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=ONLINE_DIR / "online_data" / "test_img",
        help="Held-out validation images; defaults to the test split",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ONLINE_DIR / "model_zoo" / "content_score.pth",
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
        args.image_dir,
        args.output,
        validation_dir=args.validation_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
    )
