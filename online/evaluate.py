import argparse
import json
import sys
from pathlib import Path

import torch

from data_loader.loader import (
    Online_Dataset,
)
from metrics.content_score import (
    GeneratedContentImageDataset,
    build_content_classifier,
    evaluate_content_score,
)
from metrics.style_score import (
    GeneratedStyleImageDataset,
    build_style_classifier,
    evaluate_style_score,
)
from utils.metrics import fast_norm_len_dtw


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "test_output"
DEFAULT_STYLE_MODEL = PROJECT_DIR / "model_zoo" / "style_score.pth"
DEFAULT_CONTENT_MODEL = PROJECT_DIR / "model_zoo" / "content_score.pth"
ALL_METRICS = ("DTW", "Style_score", "Content_score")


def _has_metric_data(root, metric):
    if metric == "DTW":
        return (root / "test").is_dir() and (
            root / "character_dict.pkl"
        ).is_file()
    sample_dir = root / "sample"
    return sample_dir.is_dir() and any(sample_dir.glob("*.png"))


def _find_metric_root(root, metric):
    if _has_metric_data(root, metric):
        return root
    if metric == "DTW" and _has_metric_data(root / "log", metric):
        return root / "log"
    if metric != "DTW" and root.name == "log" and _has_metric_data(
        root.parent, metric
    ):
        return root.parent
    return None


def _run_directories(root):
    if not root.is_dir():
        return []
    return sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )


def resolve_data_path(data_path, metric):
    root = Path(data_path).expanduser().resolve()
    resolved = _find_metric_root(root, metric)
    if resolved is not None:
        return resolved
    for run in _run_directories(root):
        resolved = _find_metric_root(run, metric)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        f"No data for metric {metric!r} under {root}. "
        "Pass a test_output run directory or its log directory."
    )


def _has_all_metric_data(root):
    return (
        _has_metric_data(root, "Style_score")
        and _has_metric_data(root / "log", "DTW")
    )


def resolve_run_path(data_path):
    root = Path(data_path).expanduser().resolve()
    candidate = root.parent if root.name == "log" else root
    if _has_all_metric_data(candidate):
        return candidate
    for run in _run_directories(root):
        if _has_all_metric_data(run):
            return run
    raise FileNotFoundError(
        f"No run with both sample images and online LMDB under {root}. "
        "Generate it with test.py --store-type all."
    )


def _require_package(module, package, metric):
    try:
        return __import__(module)
    except ImportError as error:
        raise ImportError(
            f"{metric} requires {package}. Install it with: "
            f"python -m pip install {package}"
        ) from error


def _resolve_models(opt, metrics):
    style_model = opt.style_model
    content_model = opt.content_model
    legacy = Path(opt.pretrained_model) if opt.pretrained_model else None
    if len(metrics) == 1:
        if metrics[0] == "Style_score" and style_model is None:
            style_model = legacy
        if metrics[0] == "Content_score" and content_model is None:
            content_model = legacy
    if style_model is None:
        style_model = DEFAULT_STYLE_MODEL
    if content_model is None:
        content_model = DEFAULT_CONTENT_MODEL
    return style_model, content_model


def evaluate_dtw(data_path, opt, device):
    del device
    _require_package("lmdb", "lmdb", "DTW")
    test_dataset = Online_Dataset(data_path)
    print(
        "DTW: loading generated samples, total =",
        len(test_dataset),
        flush=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=opt.batchsize,
        shuffle=True,
        sampler=None,
        drop_last=False,
        collate_fn=test_dataset.collate_fn_,
        num_workers=8,
    )
    return fast_norm_len_dtw(test_loader)


def evaluate_style(data_path, opt, device, checkpoint):
    test_dataset = GeneratedStyleImageDataset(
        data_path / "sample",
        require_complete=False,
    )
    print(
        "Style_score: groups = "
        f"{len(test_dataset)}, images = "
        f"{len(test_dataset) * test_dataset.group_size}, "
        f"images_per_writer = {test_dataset.images_per_writer}, "
        f"images_per_group = {test_dataset.group_size}",
        flush=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=opt.batchsize,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=8,
    )
    model = build_style_classifier(
        test_dataset.num_classes,
        pretrained_model=checkpoint,
        device=device,
    )
    return evaluate_style_score(model, test_loader, device)


def evaluate_content(data_path, opt, device, checkpoint):
    test_dataset = GeneratedContentImageDataset(
        data_path / "sample",
        opt.character_file,
        require_complete=True,
    )
    print(
        "Content_score: complete grid = "
        f"{len(test_dataset.grid.writer_ids)}x"
        f"{len(test_dataset.grid.characters)} = {len(test_dataset)}",
        flush=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=opt.batchsize,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=8,
    )
    model = build_content_classifier(
        test_dataset.num_classes,
        pretrained_model=checkpoint,
        device=device,
    )
    return evaluate_content_score(model, test_loader, device)


def main(opt):
    metrics = ALL_METRICS if opt.metric == "all" else (opt.metric,)
    style_model, content_model = _resolve_models(opt, metrics)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if opt.metric == "all":
        run_path = resolve_run_path(opt.data_path)
        paths = {
            "DTW": run_path / "log",
            "Style_score": run_path,
            "Content_score": run_path,
        }
    else:
        metric = metrics[0]
        paths = {metric: resolve_data_path(opt.data_path, metric)}

    results = {}
    failed = False
    for metric in metrics:
        try:
            if metric == "DTW":
                value = evaluate_dtw(paths[metric], opt, device)
            elif metric == "Style_score":
                value = evaluate_style(
                    paths[metric], opt, device, style_model
                )
            elif metric == "Content_score":
                value = evaluate_content(
                    paths[metric], opt, device, content_model
                )
            else:
                raise AssertionError(metric)
            results[metric] = value
            print(f"{metric}: {value:.6f}", flush=True)
        except Exception as error:
            failed = True
            results[metric] = {
                "status": "failed",
                "reason": str(error),
            }
            print(f"{metric}: FAILED: {error}", file=sys.stderr, flush=True)

    payload = {
        "data_path": str(paths.get(opt.metric, paths.get("Style_score"))),
        "device": str(device),
        "style_model": str(style_model),
        "content_model": str(content_model),
        "metrics": results,
    }
    if opt.output_json is not None:
        opt.output_json.parent.mkdir(parents=True, exist_ok=True)
        opt.output_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"saved results to {opt.output_json}")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        dest="data_path",
        default=str(DEFAULT_DATA_PATH),
        help=(
            "test_output root, a timestamped run directory, "
            "or its log directory"
        ),
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=("DTW", "Style_score", "Content_score", "all"),
        default="all",
        help="Metric to evaluate, or all to compute all three",
    )
    parser.add_argument("--batchsize", type=int, default=16)
    parser.add_argument(
        "--style_model",
        type=Path,
        default=None,
        help="Writer classifier checkpoint",
    )
    parser.add_argument(
        "--content_model",
        type=Path,
        default=None,
        help="Character classifier checkpoint",
    )
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default=None,
        help="Legacy single-metric checkpoint override",
    )
    parser.add_argument(
        "--character_file",
        type=Path,
        default=None,
        help="Optional character list for Content_score",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Optional JSON file for saving all metric results",
    )
    raise SystemExit(main(parser.parse_args()))
