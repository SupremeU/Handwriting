from itertools import islice

from torch.utils.data.distributed import DistributedSampler


class ResumableDistributedSampler(DistributedSampler):
    """DistributedSampler that can skip whole already-processed batches."""

    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
        batch_size=1,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = int(batch_size)
        self.start_batch = 0

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        self.start_batch = 0

    def set_start_batch(self, start_batch):
        if start_batch < 0:
            raise ValueError("start_batch must be non-negative")
        self.start_batch = int(start_batch)

    @property
    def start_index(self):
        return self.start_batch * self.batch_size

    def __iter__(self):
        return islice(super().__iter__(), self.start_index, None)

    def __len__(self):
        return max(0, super().__len__() - self.start_index)
