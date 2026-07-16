"""CIFAR-10 held in memory as tensors, with GPU-side augmentation.

Adapted from ``04_degradation_resnet/src/data.py``. A torchvision ``DataLoader``
with CPU augmentation starves the GPU on a small-vCPU box; CIFAR-10 is tiny
(~0.6 GB in float32), so we load it once and augment on the GPU per batch.

One deviation from 04: the numpy array from torchvision is copied through
``torch.frombuffer`` rather than ``torch.from_numpy``. Under numpy >= 2 with a
torch built against numpy 1.x, ``from_numpy`` raises "Numpy is not available".
``frombuffer`` reads the raw bytes and sidesteps the ABI entirely, so this file
works on either numpy. (``requirements.txt`` still pins ``numpy<2``.)
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torchvision import datasets

# Optional cache of pre-built, normalised tensors; used directly when present.
CACHE_NAME = "cifar10_tensors.pt"

# CIFAR-10 per-channel statistics, shaped for broadcasting over [N, 3, 32, 32].
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def _images_to_tensor(data) -> torch.Tensor:
    """uint8 ``[N, 32, 32, 3]`` (numpy) -> float ``[N, 3, 32, 32]``, normalised."""
    n = len(data)
    flat = torch.frombuffer(bytearray(data.tobytes()), dtype=torch.uint8)
    x = flat.view(n, 32, 32, 3).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - CIFAR_MEAN) / CIFAR_STD


def load_cifar(data_dir: str = "data") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load CIFAR-10 into normalised CPU tensors: ``(train_x, train_y, test_x, test_y)``."""
    cache = os.path.join(data_dir, CACHE_NAME)
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["train_x"], d["train_y"], d["test_x"], d["test_y"]

    train = datasets.CIFAR10(data_dir, train=True, download=True)
    test = datasets.CIFAR10(data_dir, train=False, download=True)

    train_x = _images_to_tensor(train.data)
    test_x = _images_to_tensor(test.data)
    train_y = torch.tensor(train.targets, dtype=torch.long)
    test_y = torch.tensor(test.targets, dtype=torch.long)

    os.makedirs(data_dir, exist_ok=True)
    torch.save({"train_x": train_x, "train_y": train_y, "test_x": test_x, "test_y": test_y}, cache)
    return train_x, train_y, test_x, test_y


def augment(batch: torch.Tensor) -> torch.Tensor:
    """GPU-side augmentation: random horizontal flip + 4px reflect-pad random crop.

    ``batch`` is ``[B, 3, 32, 32]`` on any device; the result has the same shape
    and device. Each image gets its own random flip and crop offset.
    """
    b = batch.size(0)
    device = batch.device

    flip = torch.rand(b, device=device) < 0.5
    batch = torch.where(flip.view(b, 1, 1, 1), batch.flip(-1), batch)

    padded = F.pad(batch, (4, 4, 4, 4), mode="reflect")                  # [B, 3, 40, 40]
    oy = torch.randint(0, 9, (b,), device=device)
    ox = torch.randint(0, 9, (b,), device=device)
    rows = oy.view(b, 1) + torch.arange(32, device=device).view(1, 32)   # [B, 32]
    cols = ox.view(b, 1) + torch.arange(32, device=device).view(1, 32)   # [B, 32]

    bidx = torch.arange(b, device=device).view(b, 1, 1, 1)
    cidx = torch.arange(3, device=device).view(1, 3, 1, 1)
    ridx = rows.view(b, 1, 32, 1)
    colidx = cols.view(b, 1, 1, 32)
    return padded[bidx, cidx, ridx, colidx]                              # [B, 3, 32, 32]
