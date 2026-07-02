"""Weight-matrix analysis: does dropout leave a visible fingerprint on the
learned weights?

Two complementary views:

* **Magnitude.** Does dropout — like weight decay — push weights toward smaller
  magnitudes (mean |w| / L2 norm)? We measure it per layer and let the data
  answer, rather than assuming the weight-decay analogy holds.
* **First-layer filters.** Each encoder hidden unit's incoming weights reshape
  to a 28x28 "receptive field". Because dropout stops units from co-adapting,
  those filters tend to be cleaner and more localised than the baseline's
  (cf. Srivastava et al., 2014, *Dropout*, Fig. 7).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def linear_layers(model: nn.Module) -> list[nn.Linear]:
    """Every ``nn.Linear`` in the model, in definition order."""
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def layer_weight_stats(model: nn.Module) -> list[tuple[str, float, float]]:
    """Per-Linear ``(name, mean|w|, L2 norm)``."""
    stats = []
    for i, lin in enumerate(linear_layers(model), start=1):
        w = lin.weight.detach().cpu()
        stats.append((f"L{i}", w.abs().mean().item(), w.norm().item()))
    return stats


def total_mean_abs(model: nn.Module) -> float:
    """Mean |w| over all Linear weights in the model."""
    flat = torch.cat([lin.weight.detach().flatten().abs() for lin in linear_layers(model)])
    return flat.mean().item()


def total_l2(model: nn.Module) -> float:
    """L2 norm of all Linear weights stacked together."""
    sq = sum((lin.weight.detach() ** 2).sum() for lin in linear_layers(model))
    return float(torch.sqrt(sq))


def first_layer_filters(model: nn.Module) -> torch.Tensor:
    """Encoder's first Linear weight ``[hidden, 784]`` as ``[hidden, 28, 28]``."""
    first = linear_layers(model)[0].weight.detach().cpu()
    return first.view(first.shape[0], 28, 28)


def print_weight_summary(models: list[nn.Module], labels: list[str]) -> None:
    """Console table of weight magnitude by dropout rate."""
    print("\n" + "=" * 58)
    print("WEIGHT ANALYSIS — magnitude by dropout (dropout ↑ ⇒ weights ↓?)")
    print("=" * 58)
    print(f"{'model':>14}{'mean|w|':>12}{'total L2':>14}")
    print("-" * 58)
    base_mean = total_mean_abs(models[0]) if models else float("nan")
    for model, label in zip(models, labels):
        mean_abs = total_mean_abs(model)
        delta = (mean_abs / base_mean - 1.0) * 100.0 if base_mean else float("nan")
        print(f"{label:>14}{mean_abs:>12.5f}{total_l2(model):>14.2f}   ({delta:+.1f}% vs base)")
    print("=" * 58)


def plot_weight_norms(models: list[nn.Module], labels: list[str], path: str) -> None:
    """Grouped bar of mean |w| per layer, one group of bars per dropout rate."""
    layer_names = [s[0] for s in layer_weight_stats(models[0])]
    x = list(range(len(layer_names)))
    width = 0.8 / max(1, len(models))

    plt.figure(figsize=(9, 5))
    for k, (model, label) in enumerate(zip(models, labels)):
        means = [s[1] for s in layer_weight_stats(model)]
        offset = (k - (len(models) - 1) / 2) * width
        plt.bar([xi + offset for xi in x], means, width, label=label)
    plt.xticks(x, layer_names)
    plt.xlabel("linear layer (L1 = encoder input → ... → L6 = decoder output)")
    plt.ylabel("mean |weight|")
    plt.title("Mean absolute weight per layer by dropout rate")
    plt.grid(axis="y", alpha=0.3)
    plt.gca().set_axisbelow(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_filters(models: list[nn.Module], labels: list[str], path: str, n_filters: int = 12) -> None:
    """Grid of encoder first-layer filters (one row per dropout).

    For each model we show the ``n_filters`` hidden units with the largest weight
    norm (the most "used" features), reshaped to 28x28 and drawn on a diverging
    colormap centred at zero.
    """
    rows = len(models)
    fig, axes = plt.subplots(rows, n_filters, figsize=(n_filters, rows + 0.5))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, (model, label) in enumerate(zip(models, labels)):
        filt = first_layer_filters(model)                      # [hidden, 28, 28]
        norms = filt.view(filt.shape[0], -1).norm(dim=1)
        top = torch.argsort(norms, descending=True)[:n_filters]
        for j, unit in enumerate(top):
            f = filt[unit]
            vmax = f.abs().max().item() or 1.0
            ax = axes[i, j]
            ax.imshow(f, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label, fontsize=9, rotation=0, ha="right", va="center")

    fig.suptitle("Encoder first-layer filters (top-norm units) by dropout", y=0.99)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_weight_analysis(models: list[nn.Module], labels: list[str], out_dir: str = "results") -> None:
    """Write the weight-norm bar chart and the first-layer filter grid."""
    os.makedirs(out_dir, exist_ok=True)
    plot_weight_norms(models, labels, os.path.join(out_dir, "weight_norms.png"))
    plot_filters(models, labels, os.path.join(out_dir, "filters.png"))
    print(f"Saved weight-analysis plots to '{out_dir}/'.")
