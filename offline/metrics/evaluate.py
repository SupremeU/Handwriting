#!/usr/bin/env python3
"""Evaluate offline handwriting metrics.

FID, SWD, Inception Score, and Geometry Score are distribution metrics and do
not require matching filenames. SSIM, RMSE, and LPIPS are evaluated only on
same-named pairs. Style and Content are image-classification accuracies.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

try:
    from .inception import InceptionV3
    from .swd import swd
    from .style_score import build_style_classifier, compute_style_score
    from .content_score import build_content_classifier, compute_content_score
except ImportError:
    from inception import InceptionV3
    from swd import swd
    from style_score import build_style_classifier, compute_style_score
    from content_score import build_content_classifier, compute_content_score


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    metric_dir = Path(__file__).resolve().parent
    offline_dir = metric_dir.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_path",
        type=Path,
        default=offline_dir / "test_output",
        help="test_output root or a timestamped run directory",
    )
    parser.add_argument("--real", type=Path, default=None)
    parser.add_argument("--fake", type=Path, default=None)
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=("fid", "swd", "is", "ssim", "rmse", "lpips", "geom",
                 "style", "content", "all"),
        default=("style", "content"),
        help="Metrics to compute (default: style content).",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fid-dims", type=int, choices=tuple(InceptionV3.BLOCK_INDEX_BY_DIM), default=2048
    )
    parser.add_argument("--is-splits", type=int, default=10)
    parser.add_argument(
        "--lpips-net", choices=("alex", "vgg", "squeeze"), default="alex"
    )
    parser.add_argument("--swd-batch-size", type=int, default=64)
    parser.add_argument("--swd-projections", type=int, default=512)
    parser.add_argument(
        "--style-model",
        type=Path,
        default=offline_dir / "model_zoo" / "style_score.pth",
    )
    parser.add_argument(
        "--content-model",
        type=Path,
        default=offline_dir / "model_zoo" / "content_score.pth",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory not found: {directory}")
    files = sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"no supported images found in: {directory}")
    return files


def resolve_test_output(data_path: Path) -> Path | None:
    root = Path(data_path).expanduser().resolve()
    if (root / "sample" / "fake").is_dir() and any(
        (root / "sample" / "fake").glob("*.png")
    ):
        return root
    if root.is_dir():
        runs = sorted(
            (path for path in root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )
        for run in runs:
            fake = run / "sample" / "fake"
            if fake.is_dir() and any(fake.glob("*.png")):
                return run
    return None


def select_files(files: Sequence[Path], limit: int | None, seed: int) -> list[Path]:
    files = list(files)
    if limit is None or len(files) <= limit:
        return files
    rng = random.Random(seed)
    return sorted(rng.sample(files, limit))


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
    return device


class ImageDataset(Dataset[torch.Tensor]):
    def __init__(self, files: Sequence[Path], size: tuple[int, int] | None = None):
        self.files = list(files)
        self.size = size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.files[index]) as image:
            image = image.convert("RGB")
            if self.size is not None:
                image = image.resize(self.size, Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32).copy()
        return torch.from_numpy(array).permute(2, 0, 1).div_(255.0)


def data_loader(
    files: Sequence[Path],
    batch_size: int,
    num_workers: int,
    device: torch.device,
    size: tuple[int, int] | None = None,
) -> DataLoader[torch.Tensor]:
    return DataLoader(
        ImageDataset(files, size=size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


@torch.inference_mode()
def inception_features(
    files: Sequence[Path],
    dims: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> torch.Tensor:
    block = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block]).eval().to(device)
    batches: list[torch.Tensor] = []
    loader = data_loader(files, batch_size, num_workers, device)
    for images in loader:
        features = model(images.to(device, non_blocking=True))[0]
        if features.shape[2:] != (1, 1):
            features = F.adaptive_avg_pool2d(features, (1, 1))
        batches.append(features.flatten(1).cpu())
    return torch.cat(batches).to(torch.float64)


def feature_statistics(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if features.shape[0] < 2:
        raise ValueError("FID requires at least two images per directory")
    mean = features.mean(dim=0)
    centered = features - mean
    covariance = centered.T @ centered / (features.shape[0] - 1)
    return mean, covariance


def fid_from_features(real: torch.Tensor, fake: torch.Tensor, device: torch.device) -> float:
    if real.shape == fake.shape and torch.equal(real, fake):
        return 0.0
    mean_real, cov_real = feature_statistics(real)
    mean_fake, cov_fake = feature_statistics(fake)
    # Keep the covariance distance in float64 on CPU. The covariance is often
    # rank-deficient when N <= feature dimensions, and a float32 eigensolver can
    # otherwise report a visibly non-zero FID even for identical feature sets.
    # CUDA is still used for the expensive Inception feature extraction.
    linalg_device = torch.device("cpu")
    mean_real = mean_real.to(device=linalg_device, dtype=torch.float64)
    mean_fake = mean_fake.to(device=linalg_device, dtype=torch.float64)
    cov_real = cov_real.to(device=linalg_device, dtype=torch.float64)
    cov_fake = cov_fake.to(device=linalg_device, dtype=torch.float64)

    # trace(sqrt(C1 C2)) is evaluated through the similar symmetric PSD
    # matrix sqrt(C1) C2 sqrt(C1), avoiding a SciPy dependency.
    eigvals, eigvecs = torch.linalg.eigh(cov_real)
    eigvals = eigvals.clamp_min(0)
    cov_real_sqrt = (eigvecs * eigvals.sqrt().unsqueeze(0)) @ eigvecs.T
    middle = cov_real_sqrt @ cov_fake @ cov_real_sqrt
    middle = (middle + middle.T) * 0.5
    trace_covmean = torch.linalg.eigvalsh(middle).clamp_min(0).sqrt().sum()
    mean_distance = (mean_real - mean_fake).square().sum()
    value = mean_distance + torch.trace(cov_real) + torch.trace(cov_fake) - 2 * trace_covmean
    return float(value.clamp_min(0).cpu())


def compute_fid(
    real_files: Sequence[Path],
    fake_files: Sequence[Path],
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    print(f"FID: extracting {args.fid_dims}-D real features...", flush=True)
    real = inception_features(real_files, args.fid_dims, args.batch_size, args.num_workers, device)
    print(f"FID: extracting {args.fid_dims}-D fake features...", flush=True)
    fake = inception_features(fake_files, args.fid_dims, args.batch_size, args.num_workers, device)
    print("FID: computing covariance distance...", flush=True)
    return fid_from_features(real, fake, device)


def compute_swd(
    real_files: Sequence[Path],
    fake_files: Sequence[Path],
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    count = min(len(real_files), len(fake_files))
    real_dataset = ImageDataset(real_files[:count], size=(256, 256))
    fake_dataset = ImageDataset(fake_files[:count], size=(256, 256))
    real_loader = DataLoader(real_dataset, batch_size=args.swd_batch_size, num_workers=args.num_workers)
    fake_loader = DataLoader(fake_dataset, batch_size=args.swd_batch_size, num_workers=args.num_workers)
    repeats = max(1, math.ceil(args.swd_projections / 4))
    weighted_sum = 0.0
    seen = 0
    total_batches = math.ceil(count / args.swd_batch_size)
    for index, (real, fake) in enumerate(zip(real_loader, fake_loader), start=1):
        print(f"SWD: batch {index}/{total_batches}", end="\r", flush=True)
        value = swd(
            real,
            fake,
            n_repeat_projection=repeats,
            proj_per_repeat=4,
            device=str(device),
            pyramid_batchsize=args.swd_batch_size,
        )
        weighted_sum += float(value) * real.shape[0]
        seen += real.shape[0]
    print()
    return weighted_sum / seen


@torch.inference_mode()
def compute_inception_score(
    fake_files: Sequence[Path], args: argparse.Namespace, device: torch.device
) -> dict[str, float]:
    from torchvision.models import Inception_V3_Weights, inception_v3

    weights = Inception_V3_Weights.DEFAULT
    model = inception_v3(weights=weights, transform_input=False).eval().to(device)
    loader = data_loader(fake_files, args.batch_size, args.num_workers, device, size=(299, 299))
    probabilities: list[torch.Tensor] = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for images in loader:
        logits = model((images.to(device, non_blocking=True) - mean) / std)
        probabilities.append(logits.softmax(dim=1).cpu())
    probs = torch.cat(probabilities).to(torch.float64)
    chunks = torch.tensor_split(probs, min(args.is_splits, len(probs)))
    scores = []
    for chunk in chunks:
        marginal = chunk.mean(dim=0, keepdim=True)
        kl = chunk * (chunk.clamp_min(1e-12).log() - marginal.clamp_min(1e-12).log())
        scores.append(kl.sum(dim=1).mean().exp())
    values = torch.stack(scores)
    return {"mean": float(values.mean()), "std": float(values.std(unbiased=False))}


def gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coordinates = torch.arange(size, dtype=torch.float32) - size // 2
    vector = torch.exp(-(coordinates.square()) / (2 * sigma * sigma))
    vector /= vector.sum()
    return torch.outer(vector, vector).view(1, 1, size, size)


@torch.inference_mode()
def compute_ssim(
    real_files: Sequence[Path],
    fake_files: Sequence[Path],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    real_by_name = {path.name: path for path in real_files}
    fake_by_name = {path.name: path for path in fake_files}
    names = sorted(real_by_name.keys() & fake_by_name.keys())
    if not names:
        return {"status": "skipped", "reason": "no same-named image pairs", "pairs": 0}
    real_pairs = [real_by_name[name] for name in names]
    fake_pairs = [fake_by_name[name] for name in names]
    real_loader = data_loader(real_pairs, args.batch_size, args.num_workers, device, size=(256, 256))
    fake_loader = data_loader(fake_pairs, args.batch_size, args.num_workers, device, size=(256, 256))
    window = gaussian_window().to(device)
    values: list[torch.Tensor] = []
    for real, fake in zip(real_loader, fake_loader):
        real = real.to(device).mean(dim=1, keepdim=True)
        fake = fake.to(device).mean(dim=1, keepdim=True)
        mu_real = F.conv2d(real, window, padding=5)
        mu_fake = F.conv2d(fake, window, padding=5)
        var_real = F.conv2d(real.square(), window, padding=5) - mu_real.square()
        var_fake = F.conv2d(fake.square(), window, padding=5) - mu_fake.square()
        covariance = F.conv2d(real * fake, window, padding=5) - mu_real * mu_fake
        c1, c2 = 0.01**2, 0.03**2
        score = ((2 * mu_real * mu_fake + c1) * (2 * covariance + c2)) / (
            (mu_real.square() + mu_fake.square() + c1) * (var_real + var_fake + c2)
        )
        values.append(score.flatten(1).mean(dim=1).cpu())
    return {"mean": float(torch.cat(values).mean()), "pairs": len(names)}


@torch.inference_mode()
def compute_rmse(
    real_files: Sequence[Path],
    fake_files: Sequence[Path],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    real_by_name = {path.name: path for path in real_files}
    fake_by_name = {path.name: path for path in fake_files}
    names = sorted(real_by_name.keys() & fake_by_name.keys())
    if not names:
        return {"status": "skipped", "reason": "no same-named image pairs", "pairs": 0}
    real_pairs = [real_by_name[name] for name in names]
    fake_pairs = [fake_by_name[name] for name in names]
    real_loader = data_loader(real_pairs, args.batch_size, args.num_workers, device, size=(256, 256))
    fake_loader = data_loader(fake_pairs, args.batch_size, args.num_workers, device, size=(256, 256))
    squared_error = 0.0
    pixel_count = 0
    for real, fake in zip(real_loader, fake_loader):
        difference = real.to(device) - fake.to(device)
        squared_error += float(difference.square().sum())
        pixel_count += difference.numel()
    rmse = math.sqrt(squared_error / pixel_count)
    return {
        "mean_0_1": rmse,
        "mean_0_255": rmse * 255.0,
        "pairs": len(names),
    }


@torch.inference_mode()
def compute_lpips(
    real_files: Sequence[Path],
    fake_files: Sequence[Path],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("LPIPS requires the original 'lpips' package") from exc

    real_by_name = {path.name: path for path in real_files}
    fake_by_name = {path.name: path for path in fake_files}
    names = sorted(real_by_name.keys() & fake_by_name.keys())
    if not names:
        return {"status": "skipped", "reason": "no same-named image pairs", "pairs": 0}
    real_pairs = [real_by_name[name] for name in names]
    fake_pairs = [fake_by_name[name] for name in names]
    real_loader = data_loader(real_pairs, args.batch_size, args.num_workers, device, size=(256, 256))
    fake_loader = data_loader(fake_pairs, args.batch_size, args.num_workers, device, size=(256, 256))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The parameter 'pretrained' is deprecated.*")
        warnings.filterwarnings("ignore", message="Arguments other than a weight enum.*")
        model = lpips.LPIPS(net=args.lpips_net, version="0.1", verbose=False).eval().to(device)
    distances: list[torch.Tensor] = []
    for real, fake in zip(real_loader, fake_loader):
        # The original LPIPS implementation expects RGB tensors in [-1, 1].
        real = real.to(device, non_blocking=True).mul_(2).sub_(1)
        fake = fake.to(device, non_blocking=True).mul_(2).sub_(1)
        distances.append(model(real, fake, normalize=False).flatten().cpu())
    values = torch.cat(distances)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "pairs": len(names),
        "network": args.lpips_net,
        "version": "0.1",
    }


def compute_geometry_score(
    real_files: Sequence[Path], fake_files: Sequence[Path], seed: int
) -> float:
    try:
        import gs
    except ImportError as exc:
        raise RuntimeError("Geometry Score requires the optional 'gs' package") from exc

    def load(files: Sequence[Path]) -> np.ndarray:
        rows = []
        for path in files:
            with Image.open(path) as image:
                array = np.asarray(image.convert("L").resize((64, 64)), dtype=np.uint8)
            rows.append((255 - (array > 127).astype(np.uint8) * 255).reshape(-1))
        return np.stack(rows)

    np.random.seed(seed)
    real_rlts = gs.rlts(load(real_files), gamma=1.0 / 8, n=100, L_0=32, i_max=10).mean(axis=0)
    fake_rlts = gs.rlts(load(fake_files), gamma=1.0 / 8, n=100, L_0=32, i_max=10).mean(axis=0)
    return float(gs.geom_score(real_rlts, fake_rlts))


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.swd_batch_size <= 0:
        print("ERROR: invalid batch/worker setting", file=sys.stderr)
        return 2
    if args.max_images is not None and args.max_images <= 0:
        print("ERROR: --max-images must be positive", file=sys.stderr)
        return 2

    metrics = list(args.metrics)
    if "all" in metrics:
        metrics = ["style", "content"]
    metrics = list(dict.fromkeys(metrics))
    if args.max_images is not None and any(
        name in {"style", "content"} for name in metrics
    ):
        print(
            "ERROR: Content requires the complete 60x3755 grid and Style "
            "requires at least 50 images per writer; --max-images cannot "
            "be used with them",
            file=sys.stderr,
        )
        return 2
    real_metrics = {"fid", "swd", "ssim", "rmse", "lpips", "geom"}
    needs_real = any(name in real_metrics for name in metrics)

    try:
        device = resolve_device(args.device)
        if args.fake is not None:
            fake_path = args.fake
            real_path = args.real
            if real_path is None:
                run_path = resolve_test_output(args.data_path)
                if run_path is not None:
                    real_path = run_path / "sample" / "gt"
        else:
            run_path = resolve_test_output(args.data_path)
            if run_path is not None:
                fake_path = run_path / "sample" / "fake"
                real_path = args.real or (run_path / "sample" / "gt")
            else:
                fake_path = args.fake or (Path(__file__).resolve().parent / "fake")
                real_path = args.real or (Path(__file__).resolve().parent / "gt")
        if needs_real and real_path is None:
            raise ValueError(
                "This metric needs a real-image directory; pass --real"
            )
        real_files = (
            select_files(
                image_files(real_path), args.max_images, args.seed
            )
            if needs_real
            else []
        )
        fake_files = select_files(
            image_files(fake_path), args.max_images, args.seed + 1
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"real={len(real_files)} fake={len(fake_files)} device={device}")

    results: dict[str, Any] = {
        "real_dir": str(real_path.resolve()) if real_path is not None else None,
        "fake_dir": str(fake_path.resolve()),
        "real_images": len(real_files),
        "fake_images": len(fake_files),
        "device": str(device),
        "settings": {
            "seed": args.seed,
            "fid_dims": args.fid_dims,
            "swd_projections": args.swd_projections,
            "swd_batch_size": args.swd_batch_size,
            "inception_score_splits": args.is_splits,
            "lpips_network": args.lpips_net,
        },
        "metrics": {},
    }
    for name in metrics:
        try:
            if name == "fid":
                value: Any = compute_fid(real_files, fake_files, args, device)
            elif name == "swd":
                value = compute_swd(real_files, fake_files, args, device)
            elif name == "is":
                value = compute_inception_score(fake_files, args, device)
            elif name == "ssim":
                value = compute_ssim(real_files, fake_files, args, device)
            elif name == "rmse":
                value = compute_rmse(real_files, fake_files, args, device)
            elif name == "lpips":
                value = compute_lpips(real_files, fake_files, args, device)
            elif name == "geom":
                value = compute_geometry_score(real_files, fake_files, args.seed)
            elif name == "style":
                model = build_style_classifier(
                    num_classes=60,
                    pretrained_model=args.style_model,
                    device=device,
                )
                value = compute_style_score(
                    fake_files,
                    model,
                    device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )
            elif name == "content":
                model = build_content_classifier(
                    num_classes=3755,
                    pretrained_model=args.content_model,
                    device=device,
                )
                value = compute_content_score(
                    fake_files,
                    model,
                    device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )
            else:
                raise AssertionError(name)
            results["metrics"][name] = value
            print(f"{name}: {value}")
        except Exception as exc:
            results["metrics"][name] = {"status": "failed", "reason": str(exc)}
            print(f"{name}: FAILED: {exc}", file=sys.stderr)

    rendered = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
        print(f"results saved to {args.output_json}")
    else:
        print(rendered)
    return 0 if all(
        not isinstance(value, dict) or value.get("status") != "failed"
        for value in results["metrics"].values()
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
