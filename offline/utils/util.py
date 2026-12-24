import torch
import numpy as np
import random
from PIL import Image, ImageDraw
import torchvision.transforms.functional as TF
import torch
import torchvision
from PIL import Image, ImageDraw
import torch
import os
from parse_config import cfg
import torchvision.transforms as transforms
def save_images(images, path, originals=None):
    nrow = 1
    images = images.cpu()
    if originals is not None:
        originals = originals.to(dtype=images.dtype).cpu()
        images = torch.stack((originals, images), dim=1)
        images = images.reshape(-1, *images.shape[2:])
        nrow = 2

    grid = torchvision.utils.make_grid(images, nrow=nrow)
    im = torchvision.transforms.ToPILImage()(grid)
    im.save(path)
    return im

# fix random seeds for reproducibility
def fix_seed(random_seed):
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.device_count() > 0 and torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    else:
        torch.manual_seed(random_seed)

### model loads specific parameters (i.e., par) from pretrained_model 
def load_specific_dict(model, pretrained_model, par):
    model_dict = model.state_dict()
    pretrained_dict = torch.load(
        pretrained_model,
        map_location="cpu",
        weights_only=True
    )
    if par in list(pretrained_dict.keys())[0]:
        count = len(par) + 1
        pretrained_dict = {k[count:]: v for k, v in pretrained_dict.items() if k[count:] in model_dict}
    else:
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    if len(pretrained_dict) > 0:
        model_dict.update(pretrained_dict)
    else:
        raise ValueError("No matching pretrained weights found")
    return model_dict


def writeCache(env, cache):
    with env.begin(write=True) as txn:
        for k, v in cache.items():
            txn.put(k, v)

def to_device(data, device):
    if torch.is_tensor(data):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [to_device(v, device) for v in data]
    else:
        return data


def reNormalize_img(pred_original_sample):
    pred_original_sample = (pred_original_sample / 2 + 0.5).clamp(0, 1)
    
    return pred_original_sample


def normalize_mean_std(image):
    transforms_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    image = transforms_norm(image)

    return image
