import random
import os
import io
import torch
import pickle
import json
import lmdb
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class ScriptDataset(Dataset):
    def __init__(self, training=True):
        self.training = training
        self.num_sample = 10

        data_dir = '/data/wjp/Font/standard_lmdb'
        meta_path = '/data/wjp/Font/standard_meta.pkl'
        component_dir = '/data/wjp/Font/font_im' 

        self.data_dir = data_dir
        self.env = None
        self.env_pid = None
        
        with open(meta_path, 'rb') as f:
            self.samples_meta = pickle.load(f)
            
        with open(os.path.join(component_dir, 'component.json'), 'r', encoding='utf-8') as f:
            self.components = json.load(f)
        with open(os.path.join(component_dir, 'component_to_chars.json'), 'r', encoding='utf-8') as f:
            self.component_to_chars = json.load(f)

        self.writer_dict = {}
        for item in self.samples_meta:
            w = item['font']
            c = item['char']
            k = item['key']
            if w not in self.writer_dict:
                self.writer_dict[w] = {}
            self.writer_dict[w][c] = k

        writers = sorted(list(self.writer_dict.keys()))
        self.writer2id = {w: i for i, w in enumerate(writers)}
        
        self.target_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.style_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        print(f"font_num: {len(writers)}")
        print(f"sample_num: {len(self.samples_meta)}")

    def _get_env(self):
        pid = os.getpid()
        if self.env is None or self.env_pid != pid:
            if self.env is not None:
                self.env.close()
            self.env = lmdb.open(
                self.data_dir, readonly=True, lock=False,
                readahead=False, meminit=False,
            )
            self.env_pid = pid
        return self.env

    def _load_images_from_lmdb(self, keys):
        with self._get_env().begin(write=False) as txn:
            buffers = [txn.get(key) for key in keys]
        images = []
        for key, buf in zip(keys, buffers):
            if buf is None:
                images.append(None)
                continue
            with Image.open(io.BytesIO(buf)) as image:
                images.append(image.copy())
        return images

    def __len__(self):
        return len(self.samples_meta)

    def __getitem__(self, index):
        meta = self.samples_meta[index]
        writer = meta['font']
        char = meta['char']
        target_key = meta['key']

        components = self.components.get(char, [])
        samples = [self.component_to_chars.get(c, []) for c in components]

        i = self.num_sample // max(len(components), 1) if samples else self.num_sample
        
        selected_chars = set()
        for s in samples:
            selected_chars.update(random.sample(s, min(i, len(s))))

        writer_chars_map = self.writer_dict[writer]
        writer_chars_set = set(writer_chars_map.keys())

        filtered = {k for k in selected_chars if k in writer_chars_set and k != char}

        if len(filtered) < self.num_sample:
            remaining = list(writer_chars_set - filtered - {char})
            if remaining:
                needed = self.num_sample - len(filtered)
                replenish = random.sample(remaining, min(needed, len(remaining)))
                filtered.update(replenish)

        selected_style_chars = list(filtered)[:self.num_sample]
        keys = [target_key] + [writer_chars_map[c] for c in selected_style_chars]
        images = self._load_images_from_lmdb(keys)
        img = images[0]
        target_img = self.target_transforms(img.convert('RGB'))
        no_norm_img = self.style_transforms(img.convert('RGB'))

        img_tensors = []
        style_char_list = []
        for c, s_img in zip(selected_style_chars, images[1:]):
            if s_img:
                im = self.style_transforms(s_img.convert('L'))
                img_tensors.append(im)
                style_char_list.append(c)

        style_imgs_tensor = torch.stack(img_tensors, dim=0)
        writer_id = torch.tensor(self.writer2id[writer], dtype=torch.long)

        return {
            'target_img': target_img,
            'target_char': char,
            'style_imgs': style_imgs_tensor,
            'style_chars': style_char_list,
            'writer': writer_id,
            'no_norm_img': no_norm_img
        }

    def collate_fn(self, batch):
        target_imgs = torch.stack([item['target_img'] for item in batch], dim=0)
        style_imgs = torch.stack([item['style_imgs'] for item in batch], dim=0)
        target_chars = [item['target_char'] for item in batch]
        style_chars = [item['style_chars'] for item in batch]
        writer = torch.stack([item['writer'] for item in batch], dim=0)
        no_norm_img = torch.stack([item['no_norm_img'] for item in batch], dim=0)
        return {
            'target_imgs': target_imgs,
            'style_imgs': style_imgs,
            'target_chars': target_chars,
            'style_chars': style_chars,
            'writers': writer,
            'nonorm_target_images': no_norm_img
        }
    
