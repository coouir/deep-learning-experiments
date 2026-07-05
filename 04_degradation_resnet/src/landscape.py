"""Filter-normalised 2D loss-landscape visualisation (Li et al., 2018).

Around a network's trained weights ``θ*`` we pick two random directions in weight
space and plot the loss on the 2D plane ``θ* + α·d1 + β·d2``. The directions are
**filter-normalised**: each conv filter's random direction is rescaled to the
norm of the corresponding trained filter. Without this, weight/scale differences
between architectures make the surfaces incomparable; with it, a flatter, more
convex surface genuinely means an easier-to-optimise network.

Expectation: the deep *plain* net shows a chaotic, non-convex surface, while the
*residual* net shows a smooth near-convex bowl — which is why it trains better.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


def get_weights(model: nn.Module) -> list[torch.Tensor]:
    """Detached clones of all trainable parameters (the centre ``θ*``)."""
    return [p.detach().clone() for p in model.parameters()]


def filter_normalized_direction(model: nn.Module, seed: int, device) -> list[torch.Tensor]:
    """A random direction, each conv/linear filter scaled to the trained filter's norm.

    1D params (biases, BatchNorm γ/β) are left at zero — a standard simplification
    that keeps the plane inside the "interesting" convolutional weight space.
    """
    gen = torch.Generator().manual_seed(seed)  # CPU generator, device-agnostic
    direction = []
    for p in model.parameters():
        if p.dim() >= 2:  # conv [out,in,kh,kw] or linear [out,in]
            d = torch.randn(p.shape, generator=gen).to(device)
            pw = p.detach()
            for i in range(d.shape[0]):  # per output filter
                d[i].mul_(pw[i].norm() / (d[i].norm() + 1e-10))
        else:
            d = torch.zeros_like(p)
        direction.append(d)
    return direction


@torch.no_grad()
def _loss_over(model, x, y, criterion, eval_batch: int) -> float:
    """Mean loss over ``(x, y)`` in chunks (eval mode → BN uses running stats)."""
    total, n = 0.0, x.size(0)
    for i in range(0, n, eval_batch):
        xb, yb = x[i : i + eval_batch], y[i : i + eval_batch]
        total += criterion(model(xb), yb).item() * yb.size(0)
    return total / n


@torch.no_grad()
def loss_grid(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    d1: list[torch.Tensor],
    d2: list[torch.Tensor],
    coords: np.ndarray,
    eval_batch: int = 1000,
    verbose: bool = True,
) -> np.ndarray:
    """Evaluate the loss on the ``coords × coords`` grid around ``θ*``."""
    theta0 = get_weights(model)
    model.eval()
    g = len(coords)
    grid = np.empty((g, g), dtype=float)

    for bi, b in enumerate(coords):
        for ai, a in enumerate(coords):
            for p, w, u, v in zip(model.parameters(), theta0, d1, d2):
                p.data.copy_(w + float(a) * u + float(b) * v)
            grid[bi, ai] = _loss_over(model, x, y, criterion, eval_batch)
        if verbose:
            print(f"    landscape row {bi + 1}/{g}", flush=True)

    for p, w in zip(model.parameters(), theta0):  # restore θ*
        p.data.copy_(w)
    return grid


def plot_landscapes(results: list[tuple[str, np.ndarray, np.ndarray]], path: str) -> None:
    """Side-by-side filled contours, one per model (own adaptive levels)."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
    for ax, (name, coords, grid) in zip(axes[0], results):
        levels = np.linspace(grid.min(), grid.max(), 40)
        cs = ax.contourf(coords, coords, grid, levels=levels, cmap="viridis")
        ax.contour(coords, coords, grid, levels=15, colors="white", linewidths=0.3, alpha=0.5)
        ax.plot(0, 0, "r*", markersize=12)  # the trained minimum
        ax.set_title(f"{name}\n(loss {grid.min():.2f} – {grid.max():.2f})")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\beta$")
        fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Filter-normalised loss landscape (★ = trained weights)", y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
