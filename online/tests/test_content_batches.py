import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from metrics.content_score import (
    ContentTrainBatches,
    gb2312_level1_characters,
)


class ContentTrainBatchesTest(unittest.TestCase):
    def test_length_counts_filtered_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((64, 64), dtype=np.uint8)
            samples = {
                "0.pkl": {"一": image, "丁": image, "😀": image},
                "1.pkl": {"一": image},
            }
            for name, images in samples.items():
                with (root / name).open("wb") as file:
                    pickle.dump(images, file)

            dataset = ContentTrainBatches(root, batch_size=2)
            loader = DataLoader(dataset, batch_size=None, num_workers=0)

            self.assertEqual(dataset.num_samples, 3)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(len(loader), 2)
            self.assertEqual(sum(len(batch[1]) for batch in loader), 3)

    def test_max_writers_limits_precomputed_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((64, 64), dtype=np.uint8)
            for name in ("0.pkl", "1.pkl"):
                with (root / name).open("wb") as file:
                    pickle.dump({"一": image, "丁": image}, file)

            dataset = ContentTrainBatches(
                root, batch_size=4, max_writers=1
            )
            self.assertEqual(dataset.num_samples, 2)
            self.assertEqual(len(dataset), 1)

    def test_batches_mix_active_writers(self):
        characters = gb2312_level1_characters()[:4]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((64, 64), dtype=np.uint8)
            for writer, keys in enumerate(
                (characters[:2], characters[2:])
            ):
                with (root / f"{writer}.pkl").open("wb") as file:
                    pickle.dump({key: image for key in keys}, file)

            dataset = ContentTrainBatches(root, batch_size=4)
            batches = list(DataLoader(dataset, batch_size=None, num_workers=0))

            self.assertEqual(len(batches), 1)
            self.assertEqual(set(batches[0][1].tolist()), {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
