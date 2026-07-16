"""Training loop, with per-epoch identity-drift logging.

Every arm sees the same seed, the same optimiser, the same LR schedule, the same
number of epochs and the same augmentation stream, so any difference between
them is attributable to the block type and the initialisation alone.

Drift is recorded at epoch 0 (before a single gradient step) and after every
epoch thereafter, which is what makes the ``identity`` arm's trajectory legible:
it starts at exactly zero and we watch when, where and how fast it leaves.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .data import augment
from .drift import function_drift_rows, mean_fn_drift, probe_batch, weight_drift_rows
from .init import initialize
from .models import assert_same_architecture, build_model, count_parameters

EVAL_BATCH_SIZE = 500

# arm -> (block type, initialisation scheme). Note that "plain" and "identity"
# name the *same* block class; only the scheme differs. That is the experiment.
ARMS: dict[str, tuple[str, str]] = {
    "plain": ("plain", "kaiming"),
    "identity": ("plain", "dirac"),
    "resnet": ("residual", "kaiming"),
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested --device cuda, but CUDA is not available.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("Requested --device mps, but MPS is not available.")
    if name not in ("cpu", "mps", "cuda"):
        raise SystemExit(f"Unknown device '{name}'. Choose auto/cpu/mps/cuda.")
    return torch.device(name)


@dataclass
class History:
    """Per-epoch accuracy (%) and mean identity-drift for one run."""

    arm: str
    depth: int
    norm: str
    seed: int
    num_params: int
    train_acc: list[float] = field(default_factory=list)
    test_acc: list[float] = field(default_factory=list)
    fn_drift: list[float] = field(default_factory=list)  # epoch 0 included
    diverged: bool = False

    @property
    def name(self) -> str:
        return f"{self.arm}-{self.depth}"

    @property
    def final_test_acc(self) -> float:
        return self.test_acc[-1] if self.test_acc else float("nan")


def build_arm(arm: str, depth: int, norm: str, seed: int, residual_zero_init: bool = True):
    """Construct and initialise one arm. ``set_seed`` first, so builds are reproducible."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {sorted(ARMS)}; got {arm!r}")
    block, scheme = ARMS[arm]
    set_seed(seed)
    model = build_model(depth, block=block, norm=norm)
    return initialize(model, scheme=scheme, seed=seed, residual_zero_init=residual_zero_init)


def _train_epoch(model, train_x, train_y, criterion, optimizer, batch_size) -> tuple[float, bool]:
    """One pass over GPU-resident data; returns (training accuracy %, diverged)."""
    model.train()
    n = train_x.size(0)
    perm = torch.randperm(n, device=train_x.device)
    correct, total = 0, 0
    for i in range(0, n, batch_size):
        idx = perm[i : i + batch_size]
        images, targets = augment(train_x[idx]), train_y[idx]

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            return 100.0 * correct / max(total, 1), True
        loss.backward()
        optimizer.step()

        correct += (logits.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return 100.0 * correct / total, False


@torch.no_grad()
def evaluate(model, x, y) -> float:
    """Top-1 accuracy (%) over GPU-resident data, no augmentation."""
    model.eval()
    correct = 0
    for i in range(0, x.size(0), EVAL_BATCH_SIZE):
        correct += (model(x[i : i + EVAL_BATCH_SIZE]).argmax(1) == y[i : i + EVAL_BATCH_SIZE]).sum().item()
    return 100.0 * correct / x.size(0)


def run_experiment(
    arm: str,
    depth: int,
    norm: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    epochs: int = 20,
    lr: float = 0.1,
    batch_size: int = 128,
    weight_decay: float = 5e-4,
    seed: int = 42,
    residual_zero_init: bool = True,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[History, list[dict], list[dict]]:
    """Train one arm; return its History plus the weight- and function-drift rows."""
    device = device or get_device()
    model = build_arm(arm, depth, norm, seed, residual_zero_init).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = History(arm=arm, depth=depth, norm=norm, seed=seed, num_params=count_parameters(model))
    meta = {"arm": arm, "depth": depth, "norm": norm, "seed": seed}
    probe = probe_batch(train_x)
    weight_rows, function_rows = [], []

    def log_drift(epoch: int) -> float:
        w = weight_drift_rows(model, meta, epoch)
        f = function_drift_rows(model, probe, meta, epoch)
        weight_rows.extend(w)
        function_rows.extend(f)
        drift = mean_fn_drift(f)
        history.fn_drift.append(drift)
        return drift

    if verbose:
        print(f"\n=== {history.name} | norm={norm} | params={history.num_params:,} | {device} ===")
    d0 = log_drift(0)  # before any gradient step
    if verbose:
        print(f"epoch   0/{epochs} | (init)                        | fn_drift {d0:.4e}")

    # Re-seed so every arm walks the same batch order and augmentation stream.
    set_seed(seed)
    for epoch in range(1, epochs + 1):
        tr, diverged = _train_epoch(model, train_x, train_y, criterion, optimizer, batch_size)
        if diverged:
            history.diverged = True
            if verbose:
                print(f"epoch {epoch:3d}/{epochs} | loss became non-finite — stopping this run")
            break
        te = evaluate(model, test_x, test_y)
        scheduler.step()
        history.train_acc.append(tr)
        history.test_acc.append(te)
        drift = log_drift(epoch)
        if verbose:
            print(f"epoch {epoch:3d}/{epochs} | train_acc {tr:6.2f}% | test_acc {te:6.2f}% "
                  f"| fn_drift {drift:.4e}")

    return history, weight_rows, function_rows


def check_identity_init(depth: int, norm: str, seed: int, device: torch.device,
                        probe: torch.Tensor, tol: float = 1e-5) -> None:
    """Assert the experiment's premises hold at initialisation.

    * ``plain`` and ``identity`` are one architecture (shapes identical).
    * With ``norm="none"``, the ``identity`` and ``resnet`` arms both compute the
      identity on every shape-preserving block — exactly, not approximately.

    Skipped for ``norm="bn"``: in eval mode the untrained running statistics make
    BN a no-op, so the check would pass vacuously (see ``drift.py``).
    """
    plain = build_arm("plain", depth, norm, seed)
    identity = build_arm("identity", depth, norm, seed)
    assert_same_architecture(plain, identity)

    if norm != "none":
        print(f"[check] plain/identity architectures match (depth {depth}); "
              f"identity check skipped for norm={norm}")
        return

    for arm in ("identity", "resnet"):
        model = build_arm(arm, depth, norm, seed).to(device)
        rows = function_drift_rows(model, probe, {"arm": arm, "depth": depth, "norm": norm, "seed": seed}, 0)
        worst = max((r["fn_drift"] for r in rows if not r["is_transition"]), default=0.0)
        if not worst < tol:
            raise AssertionError(
                f"{arm}-{depth} (norm=none) should be an exact identity at init, "
                f"but the worst shape-preserving block has fn_drift={worst:.3e} (tol {tol:g})"
            )
    print(f"[check] depth {depth}: plain/identity architectures match; "
          f"identity & resnet are exact identities at init (< {tol:g})")
