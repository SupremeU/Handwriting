import numpy as np
import torch
import tqdm
from metrics.content_score import (
    build_content_classifier,
    evaluate_content_score,
)
from metrics.dtw import evaluate_dtw
from metrics.style_score import (
    build_style_classifier,
    evaluate_style_score,
)


def fast_norm_len_dtw(test_loader):
    """Compatibility wrapper using the metrics.dtw implementation."""
    scores = []

    for data in tqdm.tqdm(test_loader):
        preds = data["coords"].detach().cpu().numpy()
        targets = data["coords_gt"].detach().cpu().numpy()
        pred_lengths = data["coords_len"].long().cpu().numpy()
        target_lengths = data["len_gt"].long().cpu().numpy()
        valid = (pred_lengths > 0) & (target_lengths > 0)
        if not valid.any():
            continue

        summary = evaluate_dtw(
            preds[valid],
            targets[valid],
            generated_lengths=pred_lengths[valid],
            reference_lengths=target_lengths[valid],
            cumulative=True,
        )
        scores.extend(summary.normalized_distances.tolist())

    if not scores:
        raise ValueError("The test loader did not contain valid trajectories")
    return float(np.mean(scores))

def get_style_score(test_loader, pretrained_model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = test_loader.dataset
    num_classes = getattr(
        dataset, "num_class", getattr(dataset, "num_classes", None)
    )
    model = build_style_classifier(
        num_classes,
        pretrained_model=pretrained_model,
        device=device,
    )
    return evaluate_style_score(model, test_loader, device)


def get_content_score(test_loader, pretrained_model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = test_loader.dataset
    num_classes = getattr(dataset, "num_classes", None)
    model = build_content_classifier(
        num_classes,
        pretrained_model=pretrained_model,
        device=device,
    )
    return evaluate_content_score(model, test_loader, device)
