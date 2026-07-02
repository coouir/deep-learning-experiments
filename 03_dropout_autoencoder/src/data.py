"""MNIST loading for the dropout autoencoder experiment.

To make overfitting easy to observe we train on a **small random subset** of
MNIST (default 1000 images) while evaluating on the full test set. With so few
training images a high-capacity autoencoder can essentially memorise them, so
the gap between train and test reconstruction error is large — exactly the
situation where dropout should help.

Pixels are kept in ``[0, 1]`` (``ToTensor`` only, no normalisation) so they
match the autoencoder's ``Sigmoid`` output for a clean MSE reconstruction loss.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# Batch size used when evaluating reconstruction error (not a studied variable).
EVAL_BATCH_SIZE = 256


def get_datasets(data_dir: str = "data") -> tuple[Dataset, Dataset]:
    """Download/load MNIST with pixels in ``[0, 1]``."""
    transform = transforms.ToTensor()
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    return train_ds, test_ds


def make_subset(dataset: Dataset, size: int, seed: int = 42) -> Subset:
    """A fixed random subset of ``size`` examples (identical across all runs)."""
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size]
    return Subset(dataset, indices.tolist())


def get_dataloaders(
    train_size: int = 1000,
    batch_size: int = 128,
    data_dir: str = "data",
    seed: int = 42,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, test_loader)``.

    The train loader is a small fixed subset (to induce overfitting); the test
    loader is the full MNIST test set.
    """
    train_ds, test_ds = get_datasets(data_dir)
    train_subset = make_subset(train_ds, train_size, seed=seed)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def get_sample_images(n: int = 8, data_dir: str = "data") -> torch.Tensor:
    """First ``n`` test images as a ``[n, 1, 28, 28]`` tensor, for visualising
    reconstructions consistently across every model."""
    _, test_ds = get_datasets(data_dir)
    return torch.stack([test_ds[i][0] for i in range(n)])
