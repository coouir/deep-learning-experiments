"""Save results: a console table, a CSV/JSON dump and plots.

Three plots tell the dropout story:

* ``loss_curves.png``  — train (solid) vs test (dashed) MSE per epoch. The
  vertical distance between a model's two curves is its overfitting gap.
* ``gap_bars.png``     — final test MSE and the train/test gap per dropout rate.
* ``reconstructions.png`` — the same test digits reconstructed by each model.
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

from .engine import History

# One colour per dropout rate, assigned in the order the runs are given.
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def print_summary(histories: list[History]) -> None:
    """Print final reconstruction MSE and the overfitting gap per dropout."""
    print("\n" + "=" * 62)
    print("SUMMARY — final reconstruction MSE (lower is better)")
    print("=" * 62)
    print(f"{'dropout':>9}{'params':>12}{'train_mse':>12}{'test_mse':>12}{'gap':>12}")
    print("-" * 62)
    for h in histories:
        print(
            f"{h.dropout:>9g}{h.num_params:>12,}"
            f"{h.final_train_mse:>12.5f}{h.final_test_mse:>12.5f}{h.gap:>12.5f}"
        )
    print("=" * 62)

    baseline = next((h for h in histories if h.dropout == 0.0), None)
    if baseline is not None:
        print("vs dropout=0 baseline (test MSE / gap):")
        for h in histories:
            if h is baseline:
                continue
            dte = (h.final_test_mse / baseline.final_test_mse - 1.0) * 100.0
            dgap = (h.gap / baseline.gap - 1.0) * 100.0 if baseline.gap else float("nan")
            print(f"  dropout={h.dropout:<4g}: test_mse {dte:+5.1f}% | gap {dgap:+5.1f}%")
        print("=" * 62)


def save_csv(histories: list[History], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dropout", "num_params", "final_train_mse", "final_test_mse", "gap"])
        for h in histories:
            writer.writerow(
                [h.dropout, h.num_params, f"{h.final_train_mse:.6f}",
                 f"{h.final_test_mse:.6f}", f"{h.gap:.6f}"]
            )


def save_json(histories: list[History], path: str) -> None:
    payload = [
        {
            "dropout": h.dropout,
            "num_params": h.num_params,
            "train_mse": h.train_mse,
            "test_mse": h.test_mse,
            "final_train_mse": h.final_train_mse,
            "final_test_mse": h.final_test_mse,
            "gap": h.gap,
        }
        for h in histories
    ]
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def plot_loss_curves(histories: list[History], path: str) -> None:
    """Train (solid) and test (dashed) MSE per epoch; gap = distance between them."""
    plt.figure(figsize=(8, 5))
    for i, h in enumerate(histories):
        color = PALETTE[i % len(PALETTE)]
        epochs = range(1, len(h.train_mse) + 1)
        plt.plot(epochs, h.train_mse, "-", color=color, label=f"{h.label} train")
        plt.plot(epochs, h.test_mse, "--", color=color, label=f"{h.label} test")
    plt.xlabel("epoch")
    plt.ylabel("reconstruction MSE")
    plt.title("Train (solid) vs test (dashed) reconstruction MSE\n"
              "gap between a model's two curves = overfitting")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_gap_bars(histories: list[History], path: str) -> None:
    """Final test MSE and the train/test gap per dropout rate."""
    labels = [h.label for h in histories]
    test_mse = [h.final_test_mse for h in histories]
    gaps = [h.gap for h in histories]
    x = range(len(histories))
    width = 0.38

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], test_mse, width, label="test MSE", color="#4C72B0")
    plt.bar([i + width / 2 for i in x], gaps, width, label="train/test gap", color="#DD8452")
    plt.xticks(list(x), labels)
    plt.ylabel("reconstruction MSE")
    plt.title("Final test MSE and overfitting gap by dropout rate")
    plt.grid(axis="y", alpha=0.3)
    plt.gca().set_axisbelow(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_reconstructions(originals, recons, labels, path: str) -> None:
    """Grid: row 0 = original test digits, one row per model's reconstructions."""
    n = originals.shape[0]
    rows = 1 + len(recons)
    fig, axes = plt.subplots(rows, n, figsize=(n, rows + 0.5))

    def show(ax, img, ylabel=None):
        ax.imshow(img.squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=9, rotation=0, ha="right", va="center")

    for j in range(n):
        show(axes[0, j], originals[j], ylabel="original" if j == 0 else None)
    for i, (recon, label) in enumerate(zip(recons, labels), start=1):
        for j in range(n):
            show(axes[i, j], recon[j], ylabel=label if j == 0 else None)

    fig.suptitle("Test-set reconstructions by dropout rate", y=0.99)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_all(histories, originals, recons, out_dir: str = "results") -> None:
    """Write CSV + JSON + all three plots into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    save_csv(histories, os.path.join(out_dir, "results.csv"))
    save_json(histories, os.path.join(out_dir, "history.json"))
    plot_loss_curves(histories, os.path.join(out_dir, "loss_curves.png"))
    plot_gap_bars(histories, os.path.join(out_dir, "gap_bars.png"))
    labels = [h.label for h in histories]
    plot_reconstructions(originals, recons, labels, os.path.join(out_dir, "reconstructions.png"))
    print(f"\nSaved CSV, JSON and plots to '{out_dir}/'.")
