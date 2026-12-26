import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.sampler import ResumableDistributedSampler


class ResumableDistributedSamplerTest(unittest.TestCase):
    def make_sampler(self, dataset, batch_size=3):
        return ResumableDistributedSampler(
            dataset,
            num_replicas=2,
            rank=0,
            shuffle=True,
            seed=123,
            batch_size=batch_size,
        )

    def test_start_batch_skips_indices_without_changing_epoch_order(self):
        dataset = list(range(23))
        full_sampler = self.make_sampler(dataset)
        full_sampler.set_epoch(4)
        full_indices = list(full_sampler)

        resumed_sampler = self.make_sampler(dataset)
        resumed_sampler.set_epoch(4)
        resumed_sampler.set_start_batch(2)

        self.assertEqual(list(resumed_sampler), full_indices[6:])
        self.assertEqual(len(resumed_sampler), len(full_indices) - 6)

    def test_dataloader_resume_matches_full_batches(self):
        dataset = TensorDataset(torch.arange(23))
        sampler = ResumableDistributedSampler(
            dataset,
            num_replicas=1,
            rank=0,
            shuffle=True,
            seed=7,
            batch_size=3,
        )
        loader = DataLoader(
            dataset,
            batch_size=3,
            sampler=sampler,
            drop_last=True,
            num_workers=0,
        )
        sampler.set_epoch(2)
        full_batches = [batch[0].tolist() for batch in loader]

        sampler.set_start_batch(2)
        resumed_batches = [batch[0].tolist() for batch in loader]

        self.assertEqual(resumed_batches, full_batches[2:])

        sampler.set_start_batch(0)
        self.assertEqual(
            [batch[0].tolist() for batch in loader], full_batches
        )

    def test_set_epoch_resets_start_batch(self):
        sampler = self.make_sampler(list(range(23)))
        sampler.set_epoch(3)
        sampler.set_start_batch(2)
        sampler.set_epoch(4)
        self.assertEqual(sampler.start_batch, 0)

    def test_negative_start_batch_is_rejected(self):
        sampler = self.make_sampler(list(range(23)))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            sampler.set_start_batch(-1)


if __name__ == "__main__":
    unittest.main()
