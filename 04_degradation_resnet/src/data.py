"""CIFAR-10 held in memory as tensors, with GPU-side augmentation.

An earlier version used a torchvision ``DataLoader`` with CPU augmentation. On a
2-vCPU Colab VM that pipeline starved the GPU and epochs took far too long. Since
CIFAR-10 is tiny (~0.6 GB in float32), we instead load the whole dataset into
tensors once and do augmentation (4px random crop + horizontal flip) on the GPU
per batch — so training becomes GPU-bound and fast.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torchvision import datasets

# Optional cache of pre-built, normalised tensors. If present it is used directly
# (handy when the upstream cs.toronto.edu download is throttled — build it from a
# faster mirror once and drop it here). Falls back to the standard torchvision
# download otherwise.
CACHE_NAME = "cifar10_tensors.pt"

# CIFAR-10 per-channel statistics, shaped for broadcasting over [N, 3, 32, 32].
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def load_cifar(data_dir: str = "data") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load CIFAR-10 into normalised CPU tensors: ``(train_x, train_y, test_x, test_y)``.

    Uses ``data/cifar10_tensors.pt`` if present, otherwise downloads via
    torchvision.
    """
    cache = os.path.join(data_dir, CACHE_NAME)
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["train_x"], d["train_y"], d["test_x"], d["test_y"]

    train = datasets.CIFAR10(data_dir, train=True, download=True)
    test = datasets.CIFAR10(data_dir, train=False, download=True)

    def to_tensors(ds):
        # ds.data is a uint8 array of shape [N, 32, 32, 3].
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - CIFAR_MEAN) / CIFAR_STD
        y = torch.tensor(ds.targets, dtype=torch.long)
        return x, y

    train_x, train_y = to_tensors(train)
    test_x, test_y = to_tensors(test)
    return train_x, train_y, test_x, test_y


def augment(batch: torch.Tensor) -> torch.Tensor:
    """GPU-side augmentation: random horizontal flip + 4px reflect-pad random crop.

    ``batch`` is ``[B, 3, 32, 32]`` on any device; the result has the same shape
    and device. Each image gets its own random flip and crop offset.
    """
    b = batch.size(0)
    device = batch.device

    # Random horizontal flip (per image).
    flip = torch.rand(b, device=device) < 0.5
    batch = torch.where(flip.view(b, 1, 1, 1), batch.flip(-1), batch)

    # Reflect-pad to 40x40, then take a random 32x32 crop per image.
    padded = F.pad(batch, (4, 4, 4, 4), mode="reflect")          # [B, 3, 40, 40]
    oy = torch.randint(0, 9, (b,), device=device)
    ox = torch.randint(0, 9, (b,), device=device)
    rows = oy.view(b, 1) + torch.arange(32, device=device).view(1, 32)   # [B, 32]
    cols = ox.view(b, 1) + torch.arange(32, device=device).view(1, 32)   # [B, 32]

    bidx = torch.arange(b, device=device).view(b, 1, 1, 1)
    cidx = torch.arange(3, device=device).view(1, 3, 1, 1)
    ridx = rows.view(b, 1, 32, 1)
    colidx = cols.view(b, 1, 1, 32)
    return padded[bidx, cidx, ridx, colidx]                       # [B, 3, 32, 32]
