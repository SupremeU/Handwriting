import argparse
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset
from torchvision import transforms
from tqdm import tqdm

from metrics.generated_grid import (
    GeneratedImageGrid,
    gb2312_level1_characters,
)
from models.image_classifier import Content_Cls


IMAGE_SIZE = 64
BACKBONE_NAME = "vit_s8"
WARMUP_STEPS = 2000
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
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


def _interleave_loaders(loaders, seed):
    schedule = []
    for loader_index, loader in enumerate(loaders):
        schedule.extend([loader_index] * len(loader))
    random.Random(seed).shuffle(schedule)
    iterators = [iter(loader) for loader in loaders]
    for loader_index in schedule:
        yield next(iterators[loader_index])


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

    source_train_dataset = ContentTrainBatches(
        image_dir,
        batch_size=batch_size,
        seed=seed,
        max_writers=max_writers,
        num_workers=max(workers, 1),
    )
    pin_memory = device.type == "cuda"
    target_train_dataset = None
    validation_loader = None
    validation_writer_ids = []
    if validation_dir is None:
        raise ValueError(
            "validation_dir is required to select the best checkpoint"
        )
    if validation_dir is not None:
        validation_full = ContentImageDataset(validation_dir)
        (
            target_train_indices,
            validation_indices,
            validation_writer_ids,
        ) = _writer_holdout_split(
            validation_full, validation_writers, seed
        )
        target_train_dataset = Subset(
            validation_full, target_train_indices
        )
        if validation_indices:
            validation_loader = DataLoader(
                Subset(validation_full, validation_indices),
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=pin_memory,
            )
        print(
            "Content split: "
            f"source_train={source_train_dataset.num_samples} "
            f"target_train={len(target_train_indices)} "
            f"validation={len(validation_indices)} "
            f"validation_writers={validation_writer_ids}",
            flush=True,
        )
    if validation_loader is None:
        raise ValueError(
            "validation_writers must hold out at least one writer"
        )

    model = Content_Cls(
        num_classes=source_train_dataset.num_classes,
        backbone_name=BACKBONE_NAME,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    optimizer = torch.optim.AdamW(
        _vit_optimizer_groups(model),
        lr=learning_rate,
    )
    steps_per_epoch = len(source_train_dataset)
    if target_train_dataset is not None and len(target_train_dataset):
        steps_per_epoch += math.ceil(
            len(target_train_dataset) / batch_size
        )
    scheduler = _build_lr_scheduler(
        optimizer, epochs, steps_per_epoch
    )
    use_amp = (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    best_checkpoint_path = None

    for epoch in range(epochs):
        source_train_dataset.set_epoch(epoch)
        source_train_loader = DataLoader(
            source_train_dataset,
            batch_size=None,
            num_workers=workers,
            pin_memory=pin_memory,
        )
        train_loaders = [source_train_loader]
        if target_train_dataset is not None and len(target_train_dataset):
            generator = torch.Generator().manual_seed(seed + epoch)
            train_loaders.append(
                DataLoader(
                    target_train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=0,
                    pin_memory=pin_memory,
                    generator=generator,
                )
            )
        total_batches = sum(len(loader) for loader in train_loaders)
        train_batches = _interleave_loaders(
            train_loaders, seed + epoch * 100003
        )
        model.train()
        correct = 0
        total = 0
        total_loss = 0.0
        progress = tqdm(
            train_batches,
            total=total_batches,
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
            "in_channels": 1,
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
        args.image_dir,
        args.output,
        validation_dir=args.validation_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        validation_writers=args.validation_writers,
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
    )
