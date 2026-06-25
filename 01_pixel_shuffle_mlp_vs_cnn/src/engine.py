"""Training / evaluation loop shared by every experiment."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import get_dataloaders
from .models import build_model, count_parameters


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Pick CUDA, then Apple-Silicon MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class History:
    """Per-epoch metrics plus the experiment's metadata."""

    model: str
    shuffle: bool
    num_params: int
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    test_loss: list[float] = field(default_factory=list)
    test_acc: list[float] = field(default_factory=list)

    @property
    def label(self) -> str:
        tag = "shuffled" if self.shuffle else "original"
        return f"{self.model.upper()} ({tag})"

    @property
    def final_test_acc(self) -> float:
        return self.test_acc[-1] if self.test_acc else float("nan")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one pass. With an optimizer it trains; without it evaluates."""
    train = optimizer is not None
    model.train(train)

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def run_experiment(
    model_name: str,
    shuffle_pixels: bool,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    data_dir: str = "data",
    seed: int = 42,
    device: torch.device | None = None,
    verbose: bool = True,
) -> History:
    """Train one model in one condition and return its :class:`History`."""
    set_seed(seed)
    device = device or get_device()

    train_loader, test_loader = get_dataloaders(
        shuffle_pixels=shuffle_pixels, batch_size=batch_size, data_dir=data_dir
    )
    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = History(
        model=model_name,
        shuffle=shuffle_pixels,
        num_params=count_parameters(model),
    )

    if verbose:
        print(f"\n=== {history.label} | params={history.num_params:,} | device={device} ===")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        te_loss, te_acc = _run_epoch(model, test_loader, criterion, device)

        history.train_loss.append(tr_loss)
        history.train_acc.append(tr_acc)
        history.test_loss.append(te_loss)
        history.test_acc.append(te_acc)

        if verbose:
            print(
                f"epoch {epoch:2d}/{epochs} | "
                f"train_loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                f"test_loss {te_loss:.4f} acc {te_acc:.4f}"
            )

    return history
