import os
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
import torchvision


def save_images(images, path, originals=None):
    nrow = 1
    if originals is not None:
        originals = originals.to(device=images.device, dtype=images.dtype)
        images = torch.stack((originals, images), dim=1)
        images = images.reshape(-1, *images.shape[2:])
        nrow = 2
    grid = torchvision.utils.make_grid(images.detach().cpu(), nrow=nrow)
    torchvision.transforms.ToPILImage()(grid).save(path)


def save_boxes(objs, predicted, target, obj_to_img, output_dir, names, step, vocab):
    size = 512
    labels = vocab["object_idx_to_name"]
    for image_index, name in enumerate(names):
        selected = obj_to_img == image_index
        image = Image.new("RGB", (size, size * 2), "white")

        for panel_index, boxes in enumerate((target[selected], predicted[selected])):
            panel = Image.new("RGB", (size, size), "white")
            draw = ImageDraw.Draw(panel)
            for symbol_index, (obj, box) in enumerate(zip(objs[selected], boxes)):
                x1, y1, x2, y2 = (box.detach().cpu() * size).tolist()
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                color = (
                    (53 * symbol_index + 67) % 256,
                    (97 * symbol_index + 101) % 256,
                    (193 * symbol_index + 43) % 256,
                )
                draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
                draw.text((x1, y1), labels[obj.item()], fill=color)
            image.paste(panel, (0, panel_index * size))

        image.save(os.path.join(output_dir, f"{step}-{name}.png"))


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    else:
        torch.manual_seed(seed)
