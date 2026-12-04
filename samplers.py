import random
from collections import defaultdict
from typing import Dict, Iterator, List

from torch.utils.data import Sampler


class CappedClassAwareSampler(Sampler[int]):
    """All images of the HLB-like class plus a fixed number of draws for every other class per epoch.

    Classes with fewer images than the target are sampled with replacement; larger classes without
    replacement. Indices are deterministic for a given (seed, epoch).
    """

    def __init__(self, labels: List[int], hlb_class_idx: int, other_class_target: int = 1000,
                 seed: int = 42, epoch: int = 0):
        super().__init__()
        self.labels = labels
        self.hlb_class_idx = hlb_class_idx
        self.other_class_target = other_class_target
        self.seed = seed
        self.class_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            self.class_to_indices[label].append(idx)
        self.set_epoch(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = random.Random(self.seed * 10000 + epoch)
        indices = []
        for class_idx, members in self.class_to_indices.items():
            if class_idx == self.hlb_class_idx:
                indices.extend(members)
            elif len(members) >= self.other_class_target:
                indices.extend(rng.sample(members, self.other_class_target))
            else:
                indices.extend(rng.choice(members) for _ in range(self.other_class_target))
        rng.shuffle(indices)
        self.epoch_indices = indices

    def __iter__(self) -> Iterator[int]:
        return iter(self.epoch_indices)

    def __len__(self) -> int:
        return len(self.epoch_indices)

    def class_distribution(self) -> Dict[int, int]:
        counts = defaultdict(int)
        for idx in self.epoch_indices:
            counts[self.labels[idx]] += 1
        return dict(counts)
