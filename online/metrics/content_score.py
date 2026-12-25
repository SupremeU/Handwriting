import argparse
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, IterableDataset
from torchvision import models, transforms
from tqdm import tqdm


IMAGE_SIZE = 64
ONLINE_DIR = Path(__file__).resolve().parents[1]
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("encoding", encoding.unsqueeze(1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.encoding[:x.size(0)]
        return self.dropout(x)


class Content_TR(nn.Module):
    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=True,
        pretrained_backbone=False,
    ):
        super().__init__()
        if pretrained_backbone:
            weights = (
                models.ResNet18_Weights.DEFAULT
                if hasattr(models, "ResNet18_Weights")
                else "DEFAULT"
            )
        else:
            weights = None
        backbone = models.resnet18(weights=weights)
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            *list(backbone.children())[1:-2],
        )
        self.projection = (
            nn.Identity() if d_model == 512 else nn.Linear(512, d_model)
        )
        self.position = PositionalEncoding(
            d_model=d_model, dropout=dropout
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=normalize_before,
            batch_first=False,
        )
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=encoder_norm,
            enable_nested_tensor=False,
        )

    def forward(self, x):
        x = self.feature_encoder(x)
        x = x.flatten(2).permute(2, 0, 1)
        x = self.projection(x)
        x = self.position(x)
        return self.encoder(x)


class Content_Cls(nn.Module):
    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=3,
        num_classes=3755,
        pretrained_backbone=False,
    ):
        super().__init__()
        self.feature_ext = Content_TR(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            pretrained_backbone=pretrained_backbone,
        )
        self.cls_head = nn.Linear(d_model, num_classes)
        self._reset_non_backbone_parameters()

    def _reset_non_backbone_parameters(self):
        for module in (self.feature_ext.encoder, self.cls_head):
            for parameter in module.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        if self.cls_head.bias is not None:
            nn.init.zeros_(self.cls_head.bias)

    def forward(self, x):
        x = self.feature_ext(x)
        return self.cls_head(x.mean(dim=0))


def _load_checkpoint(model, path):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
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
        pretrained_backbone=False,
    ).to(device)
    if pretrained_model:
        _load_checkpoint(model, pretrained_model)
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
    metric = ContentScore()
    for images, labels in data_loader:
        images = images.to(device)
        if images.ndim == 3:
            images = images.unsqueeze(1)
        logits = model(images)
        metric.update(logits, labels.to(device))
    return metric.compute()


def gb2312_level1_characters():
    characters = []
    for high in range(0xB0, 0xD8):
        for low in range(0xA1, 0xFF):
            if high == 0xD7 and low > 0xF9:
                break
            characters.append(bytes([high, low]).decode("gb2312"))
    return characters


def load_characters(path=None):
    canonical = gb2312_level1_characters()
    if path is None:
        return canonical
    with Path(path).open("rb") as file:
        characters = pickle.load(file)
    if isinstance(characters, str):
        characters = list(characters)
    elif isinstance(characters, dict):
        characters = list(characters)
    else:
        characters = list(characters)
    missing = set(canonical) - set(characters)
    if missing:
        raise ValueError(
            "The content character list must contain all 3755 "
            "GB2312 level-1 characters"
        )
    return canonical


class GeneratedContentImageDataset(Dataset):
    def __init__(self, image_dir, character_file=None):
        self.characters = load_characters(character_file)
        self.char_to_id = {
            character: index
            for index, character in enumerate(self.characters)
        }
        self.samples = []
        for path in sorted(Path(image_dir).glob("*.png")):
            parts = path.stem.split("_", 1)
            if len(parts) != 2:
                continue
            character = parts[1]
            if character not in self.char_to_id:
                continue
            self.samples.append((path, self.char_to_id[character]))
        if not self.samples:
            raise FileNotFoundError(
                f"No labeled generated images found under {image_dir}"
            )
        self.num_classes = len(self.characters)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = IMAGE_TRANSFORM(image.convert("L"))
        return image, label


class ContentTrainBatches(IterableDataset):
    def __init__(
        self,
        image_dir,
        character_file=None,
        *,
        batch_size=128,
        seed=1001,
        max_writers=None,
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
        self.characters = load_characters(character_file)
        self.char_to_id = {
            character: index
            for index, character in enumerate(self.characters)
        }
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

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

        for path in paths:
            with path.open("rb") as file:
                images = pickle.load(file)
            samples = [
                (
                    np.asarray(array, dtype=np.uint8),
                    self.char_to_id[character],
                )
                for character, array in images.items()
                if character in self.char_to_id
            ]
            rng.shuffle(samples)
            for start in range(0, len(samples), self.batch_size):
                chunk = samples[start:start + self.batch_size]
                stacked = np.stack(
                    [array for array, _ in chunk], axis=0
                )
                if stacked.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(
                        f"Expected 64x64 images in {path}, "
                        f"got {stacked.shape[1:]}"
                    )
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
                yield batch, labels


def train_content_classifier(
    image_dir,
    character_file,
    output_path,
    *,
    epochs=5,
    batch_size=128,
    learning_rate=1e-3,
    workers=8,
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

    dataset = ContentTrainBatches(
        image_dir,
        character_file,
        batch_size=batch_size,
        seed=seed,
        max_writers=max_writers,
    )
    model = Content_Cls(
        num_classes=len(dataset.characters),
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

    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        model.train()
        correct = 0
        total = 0
        total_loss = 0.0
        progress = tqdm(
            loader,
            desc=f"Content {epoch + 1}/{epochs}",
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
        print(
            f"epoch={epoch + 1} "
            f"loss={total_loss / max(total, 1):.4f} "
            f"acc={correct / max(total, 1):.4f}",
            flush=True,
        )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_classes": len(dataset.characters),
            "image_size": IMAGE_SIZE,
        },
        output_path,
    )
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=ONLINE_DIR / "online_data" / "test_img",
    )
    parser.add_argument(
        "--character-file",
        type=Path,
        default=None,
        help=(
            "Optional character list; defaults to the 3755 GB2312 "
            "level-1 characters"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--max-writers", type=int, default=None)
    parser.add_argument(
        "--pretrained-backbone",
        action="store_true",
        help="Use ImageNet-pretrained ResNet18 layers for the content encoder",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    train_content_classifier(
        args.image_dir,
        args.character_file,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        max_writers=args.max_writers,
        pretrained_backbone=args.pretrained_backbone,
    )
