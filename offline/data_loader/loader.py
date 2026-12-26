import random
import io
import json
import pickle
from pathlib import Path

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

        import lmdb

        with lmdb.open(str(self.img_path), readonly=True, lock=False) as tmp_env:
            with tmp_env.begin() as txn:
                cursor = txn.cursor()
                for key, _ in cursor:
                    self.samples.append(key.decode('utf-8'))

        random.shuffle(self.samples)
    def __getitem__(self, index):
        if self.env is None:
            import lmdb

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


def _gb2312_level1_characters():
    characters = []
    for high in range(0xB0, 0xD8):
        for low in range(0xA1, 0xFF):
            if high == 0xD7 and low > 0xF9:
                break
            characters.append(bytes([high, low]).decode("gb2312"))
    return characters


class EvaluationGridDataset(Dataset):
    """Deterministic 60-writer by 3755-character metric generation grid."""

    def __init__(self):
        self.num_sample = cfg.data_loader.num_samples
        self.root = Path(cfg.data_loader.data_dir)
        self.img_path = self.root / "test"
        self.all_character = _gb2312_level1_characters()
        self.character_to_id = {
            character: index
            for index, character in enumerate(self.all_character)
        }
        with (self.img_path / "writer_test.pkl").open("rb") as file:
            writer_index = pickle.load(file)
        expected_writers = set(range(60))
        actual_writers = {int(writer) for writer in writer_index}
        if actual_writers != expected_writers:
            raise ValueError(
                "Metric grid requires test writers 0..59: "
                f"missing={sorted(expected_writers - actual_writers)}, "
                f"unexpected={sorted(actual_writers - expected_writers)}"
            )
        self.writer_ids = tuple(range(60))
        self.writer_index = {
            writer_id: set(writer_index[str(writer_id)])
            for writer_id in self.writer_ids
        }

        self.style_orders = {}
        for writer_id in self.writer_ids:
            available = sorted(
                self.writer_index[writer_id].intersection(
                    self.character_to_id
                )
            )
            if len(available) <= self.num_sample:
                raise ValueError(
                    f"Writer {writer_id} has only {len(available)} style "
                    f"images; need more than {self.num_sample}"
                )
            rng = random.Random(cfg.train.seed + writer_id * 100003)
            rng.shuffle(available)
            self.style_orders[writer_id] = available

        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
            ),
        ])
        self.nonorm_transform = transforms.ToTensor()
        self.env = None
        self._cached_writer_id = None
        self._cached_style_inputs = {}

    def __len__(self):
        return len(self.writer_ids) * len(self.all_character)

    def _get_env(self):
        if self.env is None:
            import lmdb

            self.env = lmdb.open(
                str(self.img_path),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
        return self.env

    def _read_image(self, writer_id, character):
        key = f"{writer_id}_{character}".encode("utf-8")
        with self._get_env().begin() as transaction:
            value = transaction.get(key)
        if value is None:
            return None
        with Image.open(io.BytesIO(value)) as image:
            return image.convert("RGB")

    def _style_inputs(self, writer_id, character):
        if writer_id != self._cached_writer_id:
            self._cached_writer_id = writer_id
            self._cached_style_inputs = {}
        leading = self.style_orders[writer_id][: self.num_sample]
        cache_key = character if character in leading else None
        cached = self._cached_style_inputs.get(cache_key)
        if cached is not None:
            return cached
        style_characters = [
            candidate
            for candidate in self.style_orders[writer_id]
            if candidate != character
        ][: self.num_sample]
        style_images = []
        for style_character in style_characters:
            image = self._read_image(writer_id, style_character)
            gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            style_images.append(torch.from_numpy(gray).unsqueeze(0))
        result = torch.stack(style_images), style_characters
        self._cached_style_inputs[cache_key] = result
        return result

    def __getitem__(self, index):
        characters_per_writer = len(self.all_character)
        writer_id = self.writer_ids[index // characters_per_writer]
        character_id = index % characters_per_writer
        character = self.all_character[character_id]

        style_images, style_characters = self._style_inputs(
            writer_id, character
        )

        target_image = self._read_image(writer_id, character)
        if target_image is None:
            normalized_target = None
            nonorm_target = None
        else:
            normalized_target = self.transforms(target_image)
            nonorm_target = self.nonorm_transform(target_image)

        return {
            "target_img": normalized_target,
            "nonorm_target_image": nonorm_target,
            "target_char": character,
            "style_imgs": style_images,
            "style_chars": style_characters,
            "writer": torch.tensor(writer_id, dtype=torch.long),
        }

    @staticmethod
    def collate_fn(batch):
        return {
            "target_imgs": [item["target_img"] for item in batch],
            "nonorm_target_images": [
                item["nonorm_target_image"] for item in batch
            ],
            "style_imgs": torch.stack(
                [item["style_imgs"] for item in batch]
            ),
            "target_chars": [item["target_char"] for item in batch],
            "style_chars": [item["style_chars"] for item in batch],
            "writers": torch.stack([item["writer"] for item in batch]),
        }
