import random
import io
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from parse_config import cfg

class ScriptDataset(Dataset):
    def __init__(self, training=True):
        self.training = training
        self.num_sample = cfg.data_loader.num_samples
        self.mdb_path = Path(cfg.data_loader.data_dir)
        self.img_path = self.mdb_path / ('train' if training else 'test')

        self.writer_index = self.img_path / ('writer_train.pkl' if training else 'writer_test.pkl')
        with open(self.writer_index, 'rb') as f:
            self.writer_index = pickle.load(f)

        self.all_character = pickle.load((self.mdb_path / 'character.pkl').open('rb'))
        self.character_set = set(self.all_character)

        with (self.mdb_path / 'component.json').open('r', encoding='utf-8') as f:
            self.components = json.load(f)

        with (self.mdb_path / 'component_to_chars.json').open('r', encoding='utf-8') as f:
            self.component_to_chars = json.load(f)

        self.nonorm_transform = transforms.Compose([
            transforms.ToTensor()
        ])

        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.env = None
        self.samples = []

        with lmdb.open(str(self.img_path), readonly=True, lock=False) as tmp_env:
            with tmp_env.begin() as txn:
                cursor = txn.cursor()
                for key, _ in cursor:
                    self.samples.append(key.decode('utf-8'))

        random.shuffle(self.samples)
    def __getitem__(self, index):
        if self.env is None:
            self.env = lmdb.open(
                str(self.img_path),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False
            )
        key_str = self.samples[index]
        key = key_str.encode('utf-8')
        with self.env.begin() as txn:
            value = txn.get(key)

        img = Image.open(io.BytesIO(value)).convert('RGB')
        target_img = self.transforms(img)
        nonorm_target_image = self.nonorm_transform(img)
        writer, char = key_str.split("_")
        components = self.components[char]
        samples = [self.component_to_chars[c] for c in components]
        i = self.num_sample
        if samples:
            i = self.num_sample // len(components)

        selected = set()
        for s in samples:
            selected.update(random.sample(s, min(i, len(s))))

        writer_char = set(self.writer_index.get(writer, []))

        filtered = {
            k
            for k in selected
            if k in writer_char and k != char and k in self.character_set
        }

        writer_keys = writer_char - filtered - {char}
        writer_keys = [k for k in writer_keys if k in self.character_set]

        while len(filtered) < self.num_sample:
            k = random.choice(writer_keys)
            filtered.add(k)

        style_char = list(filtered)
        img_tensors = []
        with self.env.begin() as txn:
            for c in style_char:
                key = f"{writer}_{c}".encode('utf-8')
                value = txn.get(key)

                im = Image.open(io.BytesIO(value)).convert('L')
                np_img = np.array(im).astype(np.float32) / 255.0
                tensor = torch.from_numpy(np_img).unsqueeze(0)
                img_tensors.append(tensor)

        style_img = torch.stack(img_tensors, dim=0)
        return {
            'target_img': target_img,        
            'target_char': char,          
            'style_imgs': style_img,         
            'style_chars': style_char,      
            'writer': torch.tensor(int(writer), dtype=torch.long), 
            'nonorm_target_image': nonorm_target_image,          
        }

    def __len__(self):
        return len(self.samples)

    def collate_fn(self, batch):
        target_imgs = torch.stack([item['target_img'] for item in batch], dim=0)         # [B, 1, H, W]
        style_imgs = torch.stack([item['style_imgs'] for item in batch], dim=0)          # [B, N, 1, H, W]
        target_chars = [item['target_char'] for item in batch]                           # list of str
        style_chars = [item['style_chars'] for item in batch]                            # list of list[str]
        writers = torch.stack([item['writer'] for item in batch], dim=0)                 # [B]
        nonorm_target_image = torch.stack([item['nonorm_target_image'] for item in batch], dim=0)
        
        return {
            'target_imgs': target_imgs,
            'style_imgs': style_imgs,
            'target_chars': target_chars,
            'style_chars': style_chars,
            'writers': writers,
            'nonorm_target_images': nonorm_target_image
        }
