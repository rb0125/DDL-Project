"""Deterministic order for complete logical batches of scenarios."""

import torch


def training_batches(dataset_size, batch_size, seed, start_step, end_step):
    steps_per_epoch = dataset_size // batch_size
    if steps_per_epoch == 0:
        raise ValueError('The dataset must contain at least one complete logical batch')
    epoch = -1
    generator = torch.Generator(device='cpu')
    for step in range(start_step, end_step):
        next_epoch, batch_index = divmod(step, steps_per_epoch)
        if next_epoch != epoch:
            epoch = next_epoch
            order = torch.randperm(dataset_size, generator=generator.manual_seed(seed + epoch))
        start = batch_index * batch_size
        yield step + 1, epoch + 1, order[start:start + batch_size].tolist()


class ComparisonBatchSampler:
    """Give each DDP rank its contiguous slice of each shared logical batch."""

    def __init__(self, dataset_size, batch_size, rank, world_size, steps, seed=666):
        self.dataset_size = dataset_size
        self.global_batch_size = batch_size * world_size
        self.start = rank * batch_size
        self.stop = self.start + batch_size
        self.steps = steps
        self.seed = seed
        if dataset_size < self.global_batch_size:
            raise ValueError('DDP comparison needs at least one complete global batch')

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _, _, indices in training_batches(self.dataset_size, self.global_batch_size, self.seed, 0, self.steps):
            yield indices[self.start:self.stop]
