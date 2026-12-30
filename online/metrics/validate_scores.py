import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from metrics.content_score import (
    ContentImageDataset,
    _resolve_checkpoint_path as resolve_content_checkpoint,
    build_content_classifier,
)
from metrics.style_score import (
    STYLE_GROUP_SIZE,
    StyleImageDataset,
    _resolve_checkpoint_path as resolve_style_checkpoint,
    build_style_classifier,
)


ONLINE_DIR = Path(__file__).resolve().parents[1]


class _ContentTestDataset(Dataset):
    def __init__(self, image_dir):
        self.dataset = ContentImageDataset(image_dir)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        writer_index = self.dataset.sample_writers[index]
        return image, label, writer_index


class _FullStyleTestDataset(Dataset):
    """Same-writer groups that retain the final partial group."""

    def __init__(self, dataset, group_size=STYLE_GROUP_SIZE):
        self.dataset = dataset
        self.group_size = int(group_size)
        self.groups = []
        for label in sorted(dataset.writer_ranges):
            start, end = dataset.writer_ranges[label]
            for group_start in range(start, end, self.group_size):
                indices = list(
                    range(
                        group_start,
                        min(group_start + self.group_size, end),
                    )
                )
                self.groups.append((indices, label))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        indices, label = self.groups[index]
        images = [self.dataset[item][0] for item in indices]
        valid_count = len(images)
        images.extend([images[-1]] * (self.group_size - valid_count))
        return (
            torch.stack(images),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(valid_count, dtype=torch.long),
        )


def _writer_summary(correct, total, writer_ids):
    accuracies = {
        str(writer_ids[writer]): correct[writer] / count
        for writer, count in sorted(total.items())
        if count
    }
    values = list(accuracies.values())
    return {
        "writers": len(accuracies),
        "mean_writer_accuracy": sum(values) / len(values),
        "min_writer_accuracy": min(values),
        "max_writer_accuracy": max(values),
        "per_writer_accuracy": accuracies,
    }


@torch.inference_mode()
def validate_content(model, dataset, device, batch_size, workers):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    model.eval()
    correct = 0
    total = 0
    writer_correct = defaultdict(int)
    writer_total = defaultdict(int)
    for images, labels, writer_indices in tqdm(
        loader,
        desc="Content full test",
        unit="batch",
        dynamic_ncols=True,
    ):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1)
        matches = predictions.eq(labels).cpu()
        writer_indices = writer_indices.tolist()
        for writer, match in zip(writer_indices, matches.tolist()):
            writer_total[writer] += 1
            writer_correct[writer] += int(match)
        correct += matches.sum().item()
        total += labels.numel()

    result = {
        "accuracy": correct / total,
        "correct": correct,
        "samples": total,
        "classes": dataset.dataset.num_classes,
        "expected_samples": (
            len(dataset.dataset.writer_ids)
            * dataset.dataset.num_classes
        ),
    }
    result["missing_samples"] = result["expected_samples"] - total
    result.update(
        _writer_summary(
            writer_correct,
            writer_total,
            dataset.dataset.writer_ids,
        )
    )
    return result


@torch.inference_mode()
def validate_style(model, dataset, writer_ids, device, batch_size, workers):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    model.eval()
    correct = 0
    total = 0
    writer_correct = defaultdict(int)
    writer_total = defaultdict(int)
    target_class_ids = getattr(model, "target_class_ids", None)
    class_index = (
        torch.tensor(target_class_ids, dtype=torch.long, device=device)
        if target_class_ids is not None
        else None
    )

    image_total = 0
    partial_groups = 0
    for images, labels, valid_counts in tqdm(
        loader,
        desc="Style full test",
        unit="batch",
        dynamic_ncols=True,
    ):
        batch, group_size, channels, height, width = images.shape
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(
            images.reshape(
                batch * group_size, channels, height, width
            )
        ).reshape(batch, group_size, -1)
        if class_index is not None:
            logits = logits.index_select(-1, class_index)
        valid_counts = valid_counts.to(device, non_blocking=True)
        group_mask = (
            torch.arange(group_size, device=device)[None]
            < valid_counts[:, None]
        )
        grouped_logits = (
            logits * group_mask[:, :, None]
        ).sum(dim=1) / valid_counts[:, None]
        predictions = grouped_logits.argmax(dim=1)
        matches = predictions.eq(labels).cpu()
        for writer, match in zip(labels.cpu().tolist(), matches.tolist()):
            writer_total[writer] += 1
            writer_correct[writer] += int(match)
        correct += matches.sum().item()
        total += labels.numel()
        image_total += valid_counts.sum().item()
        partial_groups += valid_counts.lt(group_size).sum().item()

    result = {
        "accuracy": correct / total,
        "correct": correct,
        "groups": total,
        "images": image_total,
        "images_per_group": dataset.group_size,
        "partial_groups": partial_groups,
        "classes": len(writer_ids),
    }
    result.update(
        _writer_summary(
            writer_correct, writer_total, writer_ids
        )
    )
    return result


def _checkpoint_metadata(path):
    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or "state_dict" not in state:
        return {}
    return {
        key: state[key]
        for key in (
            "backbone",
            "epoch",
            "train_accuracy",
            "val_accuracy",
            "validation_scope",
            "validation_samples_per_class",
            "validation_samples",
            "source_train_samples",
            "target_train_samples",
            "validation_writer_ids",
        )
        if key in state
    }


def _release_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description="Validate trained Score models on the full real test set"
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=ONLINE_DIR / "online_data" / "test_img",
    )
    parser.add_argument(
        "--content-model",
        type=Path,
        default=ONLINE_DIR / "model_zoo" / "content_score.pth",
    )
    parser.add_argument(
        "--style-model",
        type=Path,
        default=ONLINE_DIR / "model_zoo" / "style_score.pth",
    )
    parser.add_argument(
        "--only",
        choices=("all", "content", "style"),
        default="all",
    )
    parser.add_argument("--content-batch-size", type=int, default=128)
    parser.add_argument("--style-batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    results = {
        "test_dir": str(args.test_dir.resolve()),
        "device": str(device),
        "note": (
            "Content full-test accuracy includes target images used for "
            "training and checkpoint selection. The fixed 37550-image "
            "validation split is held out from training."
        ),
    }

    if args.only in ("all", "content"):
        checkpoint = resolve_content_checkpoint(args.content_model)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Content checkpoint not found: {checkpoint}"
            )
        dataset = _ContentTestDataset(args.test_dir)
        model = build_content_classifier(
            dataset.dataset.num_classes,
            pretrained_model=checkpoint,
            device=device,
        )
        result = validate_content(
            model,
            dataset,
            device,
            args.content_batch_size,
            args.workers,
        )
        result["checkpoint"] = str(checkpoint.resolve())
        result["checkpoint_metadata"] = _checkpoint_metadata(checkpoint)
        results["content"] = result
        print(
            "Content full-test accuracy: "
            f"{result['accuracy']:.6f} "
            f"({result['correct']}/{result['samples']})",
            flush=True,
        )
        del model, dataset
        _release_cuda()

    if args.only in ("all", "style"):
        checkpoint = resolve_style_checkpoint(args.style_model)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Style checkpoint not found: {checkpoint}"
            )
        image_dataset = StyleImageDataset(args.test_dir)
        writer_ids = sorted(image_dataset.writer_ranges)
        writer_id_by_label = {
            writer_id: writer_id for writer_id in writer_ids
        }
        dataset = _FullStyleTestDataset(
            image_dataset, group_size=STYLE_GROUP_SIZE
        )
        model = build_style_classifier(
            num_classes=len(writer_ids),
            pretrained_model=checkpoint,
            device=device,
        )
        result = validate_style(
            model,
            dataset,
            writer_id_by_label,
            device,
            args.style_batch_size,
            args.workers,
        )
        result["checkpoint"] = str(checkpoint.resolve())
        result["checkpoint_metadata"] = _checkpoint_metadata(checkpoint)
        results["style"] = result
        print(
            "Style full-test accuracy: "
            f"{result['accuracy']:.6f} "
            f"({result['correct']}/{result['groups']} groups)",
            flush=True,
        )
        del model, dataset, image_dataset
        _release_cuda()

    rendered = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
        print(f"saved results: {args.output_json}", flush=True)
    else:
        print(rendered)


if __name__ == "__main__":
    main()
