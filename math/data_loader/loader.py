from __future__ import annotations

import io
import json
import os
import sqlite3
import zlib
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from formula_dataset.read_dataset import FormulaDataset
from parse_config import cfg


VALIDATION_MAX_SYMBOLS = 25


def _dataset_dir():
    return Path(cfg.data_loader.data_dir)


def _open_index(dataset_dir):
    index_path = dataset_dir / "index.sqlite"
    uri = f"{index_path.resolve().as_uri()}?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def load_dataset_vocab():
    with (_dataset_dir() / "vocab.json").open(encoding="utf-8") as vocab_file:
        return json.load(vocab_file)


class LGDataset(Dataset):
    """Load formulas with at most 40 symbols at the configured image size."""

    def __init__(self, training=True, load_images=True):
        self.dataset_dir = _dataset_dir()
        self.image_size = cfg.data_loader.image_size
        if self.image_size not in (512, 1024):
            raise ValueError("data_loader.image_size must be 512 or 1024")
        self.load_images = load_images
        self.vocab = load_dataset_vocab()
        self.node_types = self.vocab["object_name_to_idx"]
        self.edge_types = self.vocab["pred_name_to_idx"]
        self.max_objects_per_image = 40

        self.image_transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

        with _open_index(self.dataset_dir) as db:
            rows = list(
                db.execute(
                    """
                    SELECT sample_id, symbol_count
                    FROM samples
                    WHERE symbol_count <= ? AND has_matrix = 0
                    ORDER BY rowid
                    """,
                    (self.max_objects_per_image,),
                )
            )
        sample_ids = [sample_id for sample_id, _ in rows]

        # The packed dataset has no official split. Select exactly 10,000
        # validation samples with a stable hash. Keep the original <=25 pool
        # so the validation IDs and VAE holdout do not change.
        if training is not None:
            validation_pool = [
                sample_id
                for sample_id, symbol_count in rows
                if symbol_count <= VALIDATION_MAX_SYMBOLS
            ]
            validation_ids = set(
                sorted(
                    validation_pool,
                    key=lambda sample_id: (
                        zlib.crc32(sample_id.encode(), 1001),
                        sample_id,
                    ),
                )[:10_000]
            )
            if training:
                sample_ids = [x for x in sample_ids if x not in validation_ids]
            else:
                sample_ids = [x for x in sample_ids if x in validation_ids]
        self.samples = sample_ids

        self._reader = None
        self._reader_pid = None
        split = "all" if training is None else ("train" if training else "validation")
        print(f"LGDataset: {len(self.samples)} {split} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id = self.samples[index]
        reader = self._get_reader()

        lg = reader.read_member(sample_id, "lg").decode("utf-8")
        if self.load_images:
            image_bytes = reader.read_member(sample_id, f"image_{self.image_size}")
            with Image.open(io.BytesIO(image_bytes)) as image:
                image = self.image_transforms(image.convert("RGB"))
        else:
            image = torch.empty(0)

        objs, boxes, triples = self._parse_lg(lg)
        meta_data = self._make_meta_data(objs, boxes)
        return image, objs, boxes, triples, sample_id, meta_data

    def _get_reader(self):
        pid = os.getpid()
        if self._reader_pid != pid:
            if self._reader is not None:
                self._reader.close()
            self._reader = FormulaDataset(self.dataset_dir)
            self._reader_pid = pid
        return self._reader

    def _parse_lg(self, lg):
        objects = []
        relations = []

        for line in lg.splitlines():
            if not line or line.startswith("#"):
                continue
            fields = [field.strip() for field in line.split(",")]
            if fields[0] == "O":
                objects.append((fields[1], fields[2], fields[5:9]))
            elif fields[0] == "R":
                relation = "R" if fields[3] == "Right" else fields[3]
                relations.append((fields[1], relation, fields[2]))

        id_to_index = {obj_id: i for i, (obj_id, _, _) in enumerate(objects)}
        objs = torch.tensor(
            [self.node_types[label] for _, label, _ in objects], dtype=torch.long
        )
        boxes = torch.tensor(
            [[float(value) for value in bbox] for _, _, bbox in objects],
            dtype=torch.float32,
        )
        triples = torch.tensor(
            [
                [id_to_index[source], self.edge_types[relation], id_to_index[target]]
                for source, relation, target in relations
            ],
            dtype=torch.long,
        ).reshape(-1, 3)
        return objs, boxes, triples

    def _make_meta_data(self, objs, boxes):
        length = self.max_objects_per_image
        meta_data = {
            "obj_bbox": torch.zeros(length, 4),
            "obj_class": torch.full(
                (length,), len(self.node_types), dtype=torch.long
            ),
            "is_valid_obj": torch.zeros(length),
        }
        count = len(objs)
        meta_data["obj_bbox"][:count] = boxes
        meta_data["obj_class"][:count] = objs
        meta_data["is_valid_obj"][:count] = 1.0
        meta_data["num_selected"] = count
        return meta_data

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reader"] = None
        state["_reader_pid"] = None
        return state

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._reader_pid = None


def lg_collate_fn(batch):
    images, all_objs, all_boxes, all_triples = [], [], [], []
    obj_to_img, triple_to_img, names = [], [], []
    meta_data = defaultdict(list)
    obj_offset = 0

    for image_index, (image, objs, boxes, triples, name, meta) in enumerate(batch):
        images.append(image.unsqueeze(0))
        all_objs.append(objs)
        all_boxes.append(boxes)
        triples = triples.clone()
        triples[:, 0] += obj_offset
        triples[:, 2] += obj_offset
        all_triples.append(triples)
        obj_to_img.append(torch.full((len(objs),), image_index, dtype=torch.long))
        triple_to_img.append(
            torch.full((len(triples),), image_index, dtype=torch.long)
        )
        names.append(name)
        obj_offset += len(objs)

        for key, value in meta.items():
            meta_data[key].append(value)

    for key in ("obj_bbox", "obj_class", "is_valid_obj"):
        meta_data[key] = torch.stack(meta_data[key])

    return (
        torch.cat(images),
        torch.cat(all_objs),
        torch.cat(all_boxes),
        torch.cat(all_triples).reshape(-1, 3),
        torch.cat(obj_to_img),
        torch.cat(triple_to_img),
        names,
        meta_data,
    )


# Older project files import these two names.
CROHMELabelGraphDataset = LGDataset
crohme_collate_fn = lg_collate_fn
