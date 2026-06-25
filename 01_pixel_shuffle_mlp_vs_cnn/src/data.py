"""MNIST data loading and the fixed pixel-shuffle transform.

The key idea of this project is a *single, fixed* permutation of the 784
pixels (28 x 28). The SAME permutation is applied to every training and test
image. Because it never changes, an MLP can simply "re-learn" which input slot
maps to which weight and is therefore almost unaffected. A CNN, however, relies
on neighbouring pixels being spatially adjacent, which the shuffle destroys.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# MNIST channel statistics (standard values).
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)
NUM_PIXELS = 28 * 28


def make_permutation(num_pixels: int = NUM_PIXELS, seed: int = 42) -> torch.Tensor:
    """Build one fixed permutation of the pixel indices.

    Using a fixed seed guarantees the *exact same* shuffle is reused for the
    MLP and CNN experiments, so the comparison is fair.
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(num_pixels, generator=generator)


class PixelShuffle:
    """Apply a fixed permutation to the pixels of a ``[C, H, W]`` image tensor."""

    def __init__(self, perm: torch.Tensor):
        self.perm = perm

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        c, h, w = img.shape
        flat = img.reshape(c, -1)          # [C, H*W]
        shuffled = flat[:, self.perm]      # same permutation for every channel
        return shuffled.reshape(c, h, w)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic only
        return f"{self.__class__.__name__}(num_pixels={self.perm.numel()})"


def build_transform(shuffle_pixels: bool, perm_seed: int = 42) -> transforms.Compose:
    """Compose the preprocessing pipeline, optionally adding the pixel shuffle."""
    steps = [
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ]
    if shuffle_pixels:
        steps.append(PixelShuffle(make_permutation(seed=perm_seed)))
    return transforms.Compose(steps)


def get_dataloaders(
    shuffle_pixels: bool = False,
    batch_size: int = 128,
    data_dir: str = "data",
    perm_seed: int = 42,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, test_loader)`` for MNIST.

    ``shuffle_pixels`` toggles the fixed pixel permutation. Note this is *not*
    the same as ``DataLoader(shuffle=...)`` — that only shuffles the order of
    samples; here we permute the pixels *within* each image.
    """
    transform = build_transform(shuffle_pixels, perm_seed=perm_seed)

    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader
