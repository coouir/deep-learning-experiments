"""Training + evaluation for the degradation experiment.

Each run trains one network (plain or residual, at a given depth) and records
the **training error** and **test error** every epoch.

Why training error is the headline: *degradation* is the surprising observation
that a deeper plain network reaches *higher training error* than a shallower one.
That rules out the usual suspects — it is not overfitting (that would hurt test
error, not training error) and not vanishing gradients (BatchNorm + ReLU are
present in both families). What is left is an *optimisation* difficulty, which
the residual connection addresses.

Data lives on the GPU as tensors and augmentation runs on the GPU (see
``data.py``), so training is GPU-bound rather than starved by CPU data loading.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .data import augment
from .models import build_model, count_parameters

EVAL_BATCH_SIZE = 500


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


@dataclass
class History:
    """Per-epoch train/test error (%) plus the run's metadata."""

    name: str          # e.g. "plain-56" / "resnet-20"
    depth: int
    residual: bool
    num_params: int
    train_err: list[float] = field(default_factory=list)  # percent
    test_err: list[float] = field(default_factory=list)

    @property
    def final_train_err(self) -> float:
        return self.train_err[-1] if self.train_err else float("nan")

    @property
    def final_test_err(self) -> float:
        return self.test_err[-1] if self.test_err else float("nan")


def _train_epoch(model, train_x, train_y, criterion, optimizer, batch_size) -> float:
    """One training pass over GPU-resident data; returns training error (%)."""
    model.train()
    n = train_x.size(0)
    perm = torch.randperm(n, device=train_x.device)
    correct, total = 0, 0
    for i in range(0, n, batch_size):
        idx = perm[i : i + batch_size]
        images = augment(train_x[idx])
        targets = train_y[idx]

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        correct += (logits.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return 100.0 * (1.0 - correct / total)


@torch.no_grad()
def _eval_error(model, test_x, test_y) -> float:
    """Top-1 error (%) over GPU-resident test data (no augmentation)."""
    model.eval()
    n = test_x.size(0)
    correct = 0
    for i in range(0, n, EVAL_BATCH_SIZE):
        images = test_x[i : i + EVAL_BATCH_SIZE]
        targets = test_y[i : i + EVAL_BATCH_SIZE]
        correct += (model(images).argmax(1) == targets).sum().item()
    return 100.0 * (1.0 - correct / n)


def run_experiment(
    depth: int,
    residual: bool,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    epochs: int = 20,
    lr: float = 0.1,
    batch_size: int = 128,
    weight_decay: float = 5e-4,
    seed: int = 42,
    device: torch.device | None = None,
    verbose: bool = True,
) -> History:
    """Train one network on the provided (GPU-resident) data and return its History."""
    set_seed(seed)
    device = device or get_device()

    model = build_model(depth, residual=residual).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9,
        weight_decay=weight_decay, nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    name = f"{'resnet' if residual else 'plain'}-{depth}"
    history = History(name=name, depth=depth, residual=residual, num_params=count_parameters(model))
    if verbose:
        print(f"\n=== {name} | params={history.num_params:,} | device={device} ===")

    for epoch in range(1, epochs + 1):
        tr = _train_epoch(model, train_x, train_y, criterion, optimizer, batch_size)
        te = _eval_error(model, test_x, test_y)
        scheduler.step()
        history.train_err.append(tr)
        history.test_err.append(te)
        if verbose:
            print(f"epoch {epoch:3d}/{epochs} | train_err {tr:6.2f}% | test_err {te:6.2f}%")

    return history


@torch.no_grad()
def evaluate_error(model, x, y, batch_size: int = 500) -> float:
    """Top-1 error (%) over GPU-resident data (no augmentation). Public helper
    used by the loss-landscape script."""
    model.eval()
    n = x.size(0)
    correct = 0
    for i in range(0, n, batch_size):
        correct += (model(x[i : i + batch_size]).argmax(1) == y[i : i + batch_size]).sum().item()
    return 100.0 * (1.0 - correct / n)


def train_model(
    depth: int,
    residual: bool,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    epochs: int = 20,
    lr: float = 0.1,
    batch_size: int = 128,
    weight_decay: float = 5e-4,
    seed: int = 42,
    device: torch.device | None = None,
    verbose: bool = True,
) -> nn.Module:
    """Train and return a plain/residual net (data assumed already on ``device``).

    Like :func:`run_experiment` but returns the trained ``model`` instead of a
    metrics history — the loss-landscape visualisation needs the weights.
    """
    set_seed(seed)
    device = device or get_device()

    model = build_model(depth, residual=residual).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    name = f"{'resnet' if residual else 'plain'}-{depth}"
    if verbose:
        print(f"\n=== training {name} | params={count_parameters(model):,} | {device} ===")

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
            te = evaluate_error(model, test_x, test_y)
            print(f"  epoch {epoch:3d}/{epochs} | test_err {te:6.2f}%")

    return model
