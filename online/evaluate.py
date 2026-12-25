import argparse
from pathlib import Path

import torch

from data_loader.loader import (
    Online_Dataset,
    test_offline_Style_Dataset,
)
from metrics.content_score import (
    GeneratedContentImageDataset,
    build_content_classifier,
    evaluate_content_score,
)
from metrics.style_score import (
    build_style_classifier,
    evaluate_style_score,
)
from utils.metrics import fast_norm_len_dtw


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "test_output"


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


def resolve_data_path(data_path, metric):
    root = Path(data_path).expanduser().resolve()
    resolved = _find_metric_root(root, metric)
    if resolved is not None:
        return resolved

    if root.is_dir():
        runs = sorted(
            (path for path in root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )
        for run in runs:
            resolved = _find_metric_root(run, metric)
            if resolved is not None:
                return resolved

    raise FileNotFoundError(
        f"No data for metric {metric!r} under {root}. "
        "Pass a test_output run directory or its log directory."
    )


def _require_package(module, package, metric):
    try:
        return __import__(module)
    except ImportError as error:
        raise SystemExit(
            f"{metric} requires {package}. Install it with: "
            f"python -m pip install {package}"
        ) from error


def main(opt):
    data_path = resolve_data_path(opt.data_path, opt.metric)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if opt.pretrained_model is None and opt.metric in (
        "Style_score",
        "Content_score",
    ):
        model_name = (
            "style_score.pth"
            if opt.metric == "Style_score"
            else "content_score.pth"
        )
        opt.pretrained_model = PROJECT_DIR / "model_zoo" / model_name

    if opt.metric == "DTW":
        _require_package("lmdb", "lmdb", opt.metric)
        test_dataset = Online_Dataset(data_path)
        print(
            "loading generated samples, the total amount of samples is",
            len(test_dataset),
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
        dtw = fast_norm_len_dtw(test_loader)
        print(f"the avg normalized DTW is {dtw}")

    if opt.metric == "Style_score":
        test_dataset = test_offline_Style_Dataset(
            data_path, False, num_img=opt.style_images
        )
        print("num testing images:", len(test_dataset))
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=opt.batchsize,
            shuffle=True,
            drop_last=False,
            pin_memory=True,
            num_workers=8,
        )
        model = build_style_classifier(
            test_dataset.num_class,
            pretrained_model=opt.pretrained_model,
            device=device,
        )
        style_score = evaluate_style_score(model, test_loader, device)
        print(f"the style_score is {style_score}")

    if opt.metric == "Content_score":
        test_dataset = GeneratedContentImageDataset(
            data_path / "sample",
            opt.character_file,
        )
        print("num test images: ", len(test_dataset))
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
            pretrained_model=opt.pretrained_model,
            device=device,
        )
        content_score = evaluate_content_score(model, test_loader, device)
        print(f"the content_score is {content_score}")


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
        choices=("DTW", "Style_score", "Content_score"),
        default="Style_score",
        help="Metric to evaluate",
    )
    parser.add_argument("--batchsize", type=int, default=16)
    parser.add_argument(
        "--style_images",
        type=int,
        default=5,
        help=(
            "Number of generated images averaged per writer for Style_score "
            "(SDT paper uses 15)"
        ),
    )
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default=None,
        help=(
            "Classifier checkpoint used for Style or Content score; "
            "defaults to model_zoo/<metric>.pth"
        ),
    )
    parser.add_argument(
        "--character_file",
        type=Path,
        default=None,
        help=(
            "Optional character list for Content_score; defaults to the "
            "3755 GB2312 level-1 characters"
        ),
    )
    opt = parser.parse_args()
    main(opt)
