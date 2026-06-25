"""Training + honest timing for the batch-size benchmark.

For every batch size we train a *fresh* model and measure:

* wall-clock time per training epoch (warm-up epochs excluded),
* throughput in training samples / second,
* final test accuracy.

Two details make the timing trustworthy:

1. **Accelerator synchronisation.** CUDA/MPS kernels are launched
   asynchronously, so we ``sync()`` before reading the clock — otherwise we
   would time *queue submission*, not actual compute.
2. **Warm-up epochs.** The first epoch pays one-off costs (data caching, cuDNN
   autotuning, lazy allocator growth). Those epochs are run but not timed.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .data import make_loaders
from .models import build_model, count_parameters


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch so each run starts from the same weights."""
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
    """Resolve a device name into a ``torch.device``.

    ``"auto"`` falls back to :func:`get_device`. A specific request (``"cpu"``,
    ``"mps"``, ``"cuda"``) is honoured so the same benchmark can be run on each
    backend and compared — e.g. CPU has no warp/tensor-core alignment, so the
    power-of-two effect is expected to differ from MPS/CUDA.
    """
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


def sync(device: torch.device) -> None:
    """Block until all queued accelerator work has finished (for honest timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def is_power_of_two(n: int) -> bool:
    """True iff ``n`` is a positive power of two (32, 64, 128, ...)."""
    return n > 0 and (n & (n - 1)) == 0


@dataclass
class BenchResult:
    """Timing + accuracy for a single batch size."""

    batch_size: int
    num_params: int
    steps_per_epoch: int
    epoch_times: list[float] = field(default_factory=list)  # timed epochs only
    final_test_acc: float = float("nan")

    @property
    def is_pow2(self) -> bool:
        return is_power_of_two(self.batch_size)

    @property
    def mean_epoch_time(self) -> float:
        if not self.epoch_times:
            return float("nan")
        return sum(self.epoch_times) / len(self.epoch_times)

    @property
    def samples_per_epoch(self) -> int:
        # Exact because the train loader uses drop_last=True.
        return self.steps_per_epoch * self.batch_size

    @property
    def throughput(self) -> float:
        """Training samples processed per second (the hardware-efficiency metric)."""
        return self.samples_per_epoch / self.mean_epoch_time


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    """One training pass. Timing is handled by the caller."""
    model.train()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Top-1 accuracy on the test set."""
    model.eval()
    correct, total = 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds = model(images).argmax(1)
        correct += (preds == targets).sum().item()
        total += images.size(0)
    return correct / total


def benchmark_batch_size(
    train_ds: Dataset,
    test_ds: Dataset,
    batch_size: int,
    epochs: int = 2,
    warmup: int = 1,
    lr: float = 1e-3,
    seed: int = 42,
    num_workers: int = 2,
    device: torch.device | None = None,
    verbose: bool = True,
) -> BenchResult:
    """Train one fresh model at ``batch_size`` and return its :class:`BenchResult`.

    ``warmup`` epochs are trained but not timed; ``epochs`` epochs are timed and
    averaged. Accuracy is measured once at the very end.
    """
    set_seed(seed)
    device = device or get_device()
    pin_memory = device.type == "cuda"

    train_loader, test_loader = make_loaders(
        train_ds, test_ds, batch_size, num_workers=num_workers, pin_memory=pin_memory
    )
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    result = BenchResult(
        batch_size=batch_size,
        num_params=count_parameters(model),
        steps_per_epoch=len(train_loader),
    )

    tag = "pow2 " if result.is_pow2 else "other"
    if verbose:
        print(
            f"\n=== batch_size={batch_size:>4} [{tag}] | "
            f"steps/epoch={result.steps_per_epoch:>4} | device={device} ==="
        )

    for epoch in range(1, epochs + warmup + 1):
        sync(device)
        start = time.perf_counter()
        _train_one_epoch(model, train_loader, criterion, optimizer, device)
        sync(device)
        elapsed = time.perf_counter() - start

        timed = epoch > warmup
        if timed:
            result.epoch_times.append(elapsed)
        if verbose:
            kind = "timed " if timed else "warmup"
            print(f"  epoch {epoch} ({kind}): {elapsed:6.2f}s")

    result.final_test_acc = _evaluate(model, test_loader, device)
    if verbose:
        print(
            f"  -> {result.throughput:,.0f} samples/s | "
            f"mean epoch {result.mean_epoch_time:.2f}s | "
            f"test_acc {result.final_test_acc:.4f}"
        )
    return result


def run_sweep(
    batch_sizes: list[int],
    data_dir: str = "data",
    epochs: int = 2,
    warmup: int = 1,
    lr: float = 1e-3,
    seed: int = 42,
    num_workers: int = 2,
    device: torch.device | None = None,
) -> list[BenchResult]:
    """Benchmark every batch size in ``batch_sizes`` and return the results."""
    from .data import get_datasets

    device = device or get_device()
    train_ds, test_ds = get_datasets(data_dir)

    results = []
    for bs in batch_sizes:
        results.append(
            benchmark_batch_size(
                train_ds,
                test_ds,
                batch_size=bs,
                epochs=epochs,
                warmup=warmup,
                lr=lr,
                seed=seed,
                num_workers=num_workers,
                device=device,
            )
        )
    return results
