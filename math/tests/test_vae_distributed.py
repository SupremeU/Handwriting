import unittest

import torch

from train_vae import EpochSampler


class VAESamplerTest(unittest.TestCase):
    def test_three_ranks_have_disjoint_full_batches(self):
        dataset = list(range(23))
        samplers = [
            EpochSampler(dataset, seed=1001, batch_size=2, rank=rank, world_size=3)
            for rank in range(3)
        ]
        for sampler in samplers:
            sampler.set_epoch(4)
        shards = [list(sampler) for sampler in samplers]

        self.assertEqual([len(shard) for shard in shards], [6, 6, 6])
        self.assertEqual(len(set().union(*map(set, shards))), 18)
        expected = torch.randperm(23, generator=torch.Generator().manual_seed(1005))[:18]
        actual = [shards[rank][batch * 2:(batch + 1) * 2]
                  for batch in range(3) for rank in range(3)]
        self.assertEqual([index for chunk in actual for index in chunk], expected.tolist())

        for sampler, shard in zip(samplers, shards):
            sampler.set_epoch(4, start_batch=1)
            self.assertEqual(list(sampler), shard[2:])
            self.assertEqual(len(sampler), 4)


if __name__ == "__main__":
    unittest.main()
