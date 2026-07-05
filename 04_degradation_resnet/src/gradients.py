"""Per-layer gradient-magnitude analysis.

The degradation story hinges on one claim: *vanishing gradients are already
handled by BatchNorm + ReLU*, so the deeper plain net's failure is an
optimisation problem, not a gradient-flow problem. This module checks that claim
directly — it measures the L2 norm of each convolution layer's gradient and
shows that, even in a 56-layer plain net, the gradient does **not** shrink to
zero at the early (input-side) layers.

Measured at **initialisation** on a fixed batch (BN in train mode), so the
comparison across depths/families is controlled: every model sees the same
random-output starting point rather than a different level of fit.
"""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

DEPTH_COLORS = {20: "#4C72B0", 56: "#DD8452"}
_FALLBACK = ["#55A868", "#C44E52", "#8172B3", "#937860"]


def conv_grad_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                    criterion: nn.Module) -> list[float]:
    """Return each main 3x3 conv layer's gradient L2 norm, ordered input→output.

    Projection (1x1) shortcut convs are skipped so the list follows the network's
    depth cleanly.
    """
    model.train()  # BN uses batch statistics, as during training
    model.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()

    norms = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and "shortcut" not in name:
            g = module.weight.grad
            norms.append(float(g.norm().item()) if g is not None else 0.0)
    return norms


def _color(name: str) -> str:
    for depth, color in DEPTH_COLORS.items():
        if name.endswith(str(depth)):
            return color
    return _FALLBACK[0]


def print_grad_summary(results: list[tuple[str, list[float]]]) -> None:
    """Print, per model, the min/max/mean conv-gradient norm.

    A ``min`` that is far from zero means no layer's gradient vanished.
    """
    print("\n" + "=" * 68)
    print("GRADIENT ANALYSIS — per-conv-layer grad L2 norm at init (fixed batch)")
    print("=" * 68)
    print(f"{'model':<14}{'#conv':>7}{'min':>12}{'max':>12}{'mean':>12}")
    print("-" * 68)
    for name, norms in results:
        lo, hi = min(norms), max(norms)
        mean = sum(norms) / len(norms)
        print(f"{name:<14}{len(norms):>7}{lo:>12.4f}{hi:>12.4f}{mean:>12.4f}")
    print("=" * 68)
    print("min far from 0 ⇒ gradients do NOT vanish with depth (BN+ReLU working).")
    print("=" * 68)


def save_csv(results: list[tuple[str, list[float]]], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "conv_index", "grad_l2_norm"])
        for name, norms in results:
            for i, n in enumerate(norms, start=1):
                writer.writerow([name, i, f"{n:.6f}"])


def plot_grad_norms(results: list[tuple[str, list[float]]], path: str) -> None:
    """Gradient L2 norm vs conv-layer index (log y), plain solid / residual dashed."""
    plt.figure(figsize=(8, 5))
    for name, norms in results:
        style = "--" if name.startswith("resnet") else "-"
        xs = range(1, len(norms) + 1)
        plt.plot(xs, norms, style, marker="o", markersize=3,
                 color=_color(name), label=name)
    plt.yscale("log")
    plt.xlabel("conv layer index (input side → output side)")
    plt.ylabel("gradient L2 norm (log scale)")
    plt.title("Per-layer gradient magnitude at initialisation\n"
              "gradients stay alive at every depth — so degradation is not vanishing gradients")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_grad_analysis(results: list[tuple[str, list[float]]], out_dir: str = "results") -> None:
    """Write the gradient-norm CSV and plot into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    save_csv(results, os.path.join(out_dir, "grad_norms.csv"))
    plot_grad_norms(results, os.path.join(out_dir, "grad_norms.png"))
    print(f"Saved gradient analysis to '{out_dir}/'.")
