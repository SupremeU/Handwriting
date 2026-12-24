import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def coords_render(coordinates, split, width, height, thickness, board=5):
    coordinates = coordinates.copy()
    coordinates[:, 0] = np.cumsum(coordinates[:, 0])
    coordinates[:, 1] = np.cumsum(coordinates[:, 1])

    if split:
        end_indices = np.where(coordinates[:, -1] == 1)[0]
        if len(end_indices):
            coordinates = np.split(coordinates, end_indices, axis=0)[0]
        stroke_indices = np.where(coordinates[:, 3] == 1)[0] + 1
        strokes = np.split(coordinates, stroke_indices, axis=0)
    else:
        strokes = [coordinates]
    strokes = [stroke for stroke in strokes if len(stroke)]

    points = np.concatenate(strokes, axis=0)[:, :2]
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    original_size = max((maximum - minimum).max(), 1e-6)
    drawable_width = width - 2 * board
    drawable_height = height - 2 * board

    canvas = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(canvas)
    for stroke in strokes:
        xy = stroke[:, :2].copy()
        xy[:, 0] = (
            (xy[:, 0] - minimum[0]) / original_size * drawable_width + board
        )
        xy[:, 1] = (
            (xy[:, 1] - minimum[1]) / original_size * drawable_height + board
        )
        draw.line(np.round(xy).reshape(-1).tolist(), fill=0, width=thickness)
    return canvas


def vis_genarate_samples(
    targets,
    predictions,
    step,
    epoch,
    characters,
    sample_dir,
):
    sample_dir = Path(sample_dir)
    subdirectory = sample_dir / f"ite.{step // 100000}-{step // 100000 + 100000}"
    subdirectory.mkdir(parents=True, exist_ok=True)

    for target, prediction, character in zip(
        targets, predictions, characters
    ):
        target_image = coords_render(
            target, split=True, width=64, height=64, thickness=1
        )
        prediction_image = coords_render(
            prediction, split=True, width=64, height=64, thickness=1
        )
        comparison = Image.new("RGB", (64, 128), (255, 255, 255))
        comparison.paste(prediction_image.convert("RGB"), (0, 0))
        comparison.paste(target_image.convert("RGB"), (0, 64))
        comparison.save(subdirectory / f"{character}_{epoch}_{step}.jpg")


def fix_seed(random_seed):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    else:
        torch.manual_seed(random_seed)


def writeCache(environment, cache):
    with environment.begin(write=True) as transaction:
        for key, value in cache.items():
            transaction.put(key, value)


def dxdynp_to_list(coordinates):
    end_indices = np.where(coordinates[:, -1] == 1)[0]
    length = coordinates[:, 2:4].sum()
    if len(end_indices):
        coordinates = np.split(coordinates, end_indices, axis=0)[0]

    stroke_indices = np.where(coordinates[:, 3] == 1)[0] + 1
    strokes = np.split(coordinates, stroke_indices, axis=0)
    coordinate_list = [
        stroke[:, :2].reshape(-1)
        for stroke in strokes
        if len(stroke)
    ]
    return coordinate_list, length


def corrds2xys(coordinates):
    points = []
    for stroke in coordinates:
        for x, y in np.asarray(stroke).reshape(-1, 2):
            points.append(np.array([x, y, 1, 0, 0], dtype=np.float32))
        if points:
            points[-1][2:] = [0, 1, 0]
    return np.stack(points) if points else None


def to_device(data, device):
    if torch.is_tensor(data):
        return data.to(device)
    if isinstance(data, dict):
        return {key: to_device(value, device) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [to_device(value, device) for value in data]
    return data
