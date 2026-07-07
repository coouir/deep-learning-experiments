"""CIFAR-10 loading (fast mirror) + GPU-side augmentation.

torchvision's default CIFAR-10 download (`cs.toronto.edu`) is frequently
throttled, so we fetch the **fast.ai mirror** (an S3 CDN) once, convert to
normalised tensors, and cache them at ``data/cifar10_tensors.pt``. Later loads —
and any machine that already has the cache — skip the download entirely. Data is
kept as tensors so it can live on the GPU and augmentation can run there.
"""

from __future__ import annotations

import os
import tarfile
import urllib.request

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

# CIFAR-10 per-channel statistics, shaped for broadcasting over [N, 3, 32, 32].
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]

CACHE_NAME = "cifar10_tensors.pt"
FASTAI_URL = "https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz"


def _build_from_fastai(data_dir: str):
    """Download + extract the fast.ai CIFAR-10 mirror and return raw [0,1] tensors."""
    tgz = os.path.join(data_dir, "cifar10.tgz")
    if not os.path.exists(tgz) or os.path.getsize(tgz) < 100_000_000:
        print("downloading CIFAR-10 (fast.ai mirror) ...", flush=True)
        urllib.request.urlretrieve(FASTAI_URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(data_dir)

    root = os.path.join(data_dir, "cifar10")
    to_tensor = transforms.ToTensor()

    def build(split):
        ds = datasets.ImageFolder(os.path.join(root, split), transform=to_tensor)
        xs = torch.empty(len(ds), 3, 32, 32)
        ys = torch.empty(len(ds), dtype=torch.long)
        for i, (img, lbl) in enumerate(ds):
            xs[i] = img
            ys[i] = lbl
        return xs, ys

    train_x, train_y = build("train")
    test_x, test_y = build("test")
    return train_x, train_y, test_x, test_y


def load_cifar(data_dir: str = "data"):
    """Return normalised ``(train_x, train_y, test_x, test_y)`` CPU tensors."""
    os.makedirs(data_dir, exist_ok=True)
    cache = os.path.join(data_dir, CACHE_NAME)
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["train_x"], d["train_y"], d["test_x"], d["test_y"]

    train_x, train_y, test_x, test_y = _build_from_fastai(data_dir)
    train_x = (train_x - CIFAR_MEAN) / CIFAR_STD
    test_x = (test_x - CIFAR_MEAN) / CIFAR_STD
    torch.save({"train_x": train_x, "train_y": train_y,
                "test_x": test_x, "test_y": test_y}, cache)
    return train_x, train_y, test_x, test_y


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo normalisation → ``[0, 1]`` for display. Accepts ``[3, H, W]`` or ``[N, 3, H, W]``."""
    x = x.detach().cpu()
    mean = CIFAR_MEAN.view(3, 1, 1) if x.dim() == 3 else CIFAR_MEAN
    std = CIFAR_STD.view(3, 1, 1) if x.dim() == 3 else CIFAR_STD
    return (x * std + mean).clamp(0, 1)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """GPU-side augmentation: random horizontal flip + 4px reflect-pad random crop."""
    b = batch.size(0)
    device = batch.device

    flip = torch.rand(b, device=device) < 0.5
    batch = torch.where(flip.view(b, 1, 1, 1), batch.flip(-1), batch)

    padded = F.pad(batch, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (b,), device=device)
    ox = torch.randint(0, 9, (b,), device=device)
    rows = oy.view(b, 1) + torch.arange(32, device=device).view(1, 32)
    cols = ox.view(b, 1) + torch.arange(32, device=device).view(1, 32)
    bidx = torch.arange(b, device=device).view(b, 1, 1, 1)
    cidx = torch.arange(3, device=device).view(1, 3, 1, 1)
    return padded[bidx, cidx, rows.view(b, 1, 32, 1), cols.view(b, 1, 1, 32)]
