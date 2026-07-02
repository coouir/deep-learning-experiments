"""Training / evaluation for the dropout autoencoder experiment.

Each run trains one autoencoder at a given dropout rate and records the
reconstruction MSE on both the (small) train subset and the full test set every
epoch. The **train/test gap** is the headline signal: with ``dropout=0`` it
should be large (the baseline memorises the training images), and dropout should
shrink it while lowering the test error.

Note on measurement: the metrics are always computed with the model in ``eval``
mode (dropout OFF). Dropout is a *training-time* mechanism, so evaluating with it
off gives an apples-to-apples view of how well each model reconstructs unseen
data — i.e. the true generalisation gap.
"""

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
    """Seed Python, NumPy and PyTorch so each run starts identically."""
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


def resolve_device(name: str = "auto") -> torch.device:
    """Resolve a device name (``auto``/``cpu``/``mps``/``cuda``)."""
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
    """Per-epoch reconstruction MSE plus the run's metadata."""

    dropout: float
    num_params: int
    train_mse: list[float] = field(default_factory=list)
    test_mse: list[float] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"dropout={self.dropout:g}"

    @property
    def final_train_mse(self) -> float:
        return self.train_mse[-1] if self.train_mse else float("nan")

    @property
    def final_test_mse(self) -> float:
        return self.test_mse[-1] if self.test_mse else float("nan")

    @property
    def gap(self) -> float:
        """Test MSE minus train MSE — the overfitting gap."""
        return self.final_test_mse - self.final_train_mse


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    """One optimisation pass, dropout ON."""
    model.train()
    for images, _ in loader:
        images = images.to(device)
        optimizer.zero_grad()
        recon = model(images)
        loss = criterion(recon, images)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def _eval_mse(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    """Mean reconstruction MSE, dropout OFF."""
    model.eval()
    total_loss, total = 0.0, 0
    for images, _ in loader:
        images = images.to(device)
        loss = criterion(model(images), images)
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return total_loss / total


def run_experiment(
    dropout: float,
    epochs: int = 100,
    train_size: int = 1000,
    latent_dim: int = 64,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 42,
    device: torch.device | None = None,
    log_every: int = 10,
    verbose: bool = True,
) -> tuple[History, nn.Module]:
    """Train one autoencoder at ``dropout`` and return ``(history, model)``."""
    set_seed(seed)
    device = device or get_device()

    train_loader, test_loader = get_dataloaders(
        train_size=train_size, batch_size=batch_size, seed=seed
    )
    model = build_model(latent_dim=latent_dim, dropout=dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = History(dropout=dropout, num_params=count_parameters(model))
    if verbose:
        print(f"\n=== {history.label} | params={history.num_params:,} | device={device} ===")

    for epoch in range(1, epochs + 1):
        _train_epoch(model, train_loader, criterion, optimizer, device)
        tr = _eval_mse(model, train_loader, criterion, device)
        te = _eval_mse(model, test_loader, criterion, device)
        history.train_mse.append(tr)
        history.test_mse.append(te)

        if verbose and (epoch % log_every == 0 or epoch == 1):
            print(
                f"epoch {epoch:3d}/{epochs} | "
                f"train_mse {tr:.5f} | test_mse {te:.5f} | gap {te - tr:+.5f}"
            )

    return history, model


@torch.no_grad()
def reconstruct(model: nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Reconstruct a batch of images (dropout OFF), returned on the CPU."""
    model.eval()
    return model(images.to(device)).cpu()
