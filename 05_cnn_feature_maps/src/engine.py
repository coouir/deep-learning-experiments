"""Training / evaluation for the feature-map CNN (GPU-resident data)."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

from .data import augment
from .models import build_model, count_parameters


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(name: str = "auto") -> torch.device:
    name = name.lower()
    if name == "auto":
        return get_device()
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("Requested --device cuda, but CUDA is not available.")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("Requested --device mps, but MPS is not available.")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    raise SystemExit(f"Unknown device '{name}'. Choose auto/cpu/mps/cuda.")


@torch.no_grad()
def accuracy(model, x, y, batch_size: int = 500) -> float:
    """Top-1 accuracy (%) over GPU-resident data."""
    model.eval()
    n = x.size(0)
    correct = 0
    for i in range(0, n, batch_size):
        correct += (model(x[i : i + batch_size]).argmax(1) == y[i : i + batch_size]).sum().item()
    return 100.0 * correct / n


def train_model(
    train_x, train_y, test_x, test_y,
    epochs: int = 20,
    lr: float = 0.1,
    batch_size: int = 128,
    weight_decay: float = 5e-4,
    seed: int = 42,
    device: torch.device | None = None,
    verbose: bool = True,
) -> nn.Module:
    """Train the 3-conv CNN and return it (data assumed already on ``device``)."""
    set_seed(seed)
    device = device or get_device()

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if verbose:
        print(f"=== training SimpleCNN | params={count_parameters(model):,} | {device} ===")

    n = train_x.size(0)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            images, targets = augment(train_x[idx]), train_y[idx]
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}/{epochs} | test_acc {accuracy(model, test_x, test_y):5.2f}%")

    return model
