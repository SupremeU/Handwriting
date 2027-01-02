"""Read grayscale character images from an LMDB transaction in batches."""

import io

import numpy as np
import torch
from PIL import Image


def read_gray_images(env, keys, *, image_size=64, allow_missing=False):
    encoded_keys = [key.encode("utf-8") if isinstance(key, str) else key for key in keys]
    with env.begin(write=False) as transaction:
        values = [transaction.get(key) for key in encoded_keys]

    images = []
    for key, value in zip(keys, values):
        if value is None:
            if allow_missing:
                images.append(None)
                continue
            raise KeyError(f"Missing LMDB key: {key}")
        with Image.open(io.BytesIO(value)) as image:
            if image_size is not None and image.size != (image_size, image_size):
                raise ValueError(
                    f"Expected {image_size}x{image_size} for {key}, got {image.size}"
                )
            array = np.array(image.convert("L"), dtype=np.uint8, copy=True)
        images.append(torch.from_numpy(array))
    return images
