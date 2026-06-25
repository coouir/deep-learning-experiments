"""Save results to disk: a CSV summary, a JSON dump and comparison plots."""

from __future__ import annotations

import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

from .engine import History


def print_summary(histories: list[History]) -> None:
    """Print a final comparison table to the console."""
    print("\n" + "=" * 58)
    print("SUMMARY — final test accuracy")
    print("=" * 58)
    print(f"{'experiment':<24}{'params':>12}{'test_acc':>12}")
    print("-" * 58)
    for h in histories:
        print(f"{h.label:<24}{h.num_params:>12,}{h.final_test_acc:>12.4f}")
    print("=" * 58)

    by_model: dict[str, dict[bool, float]] = {}
    for h in histories:
        by_model.setdefault(h.model, {})[h.shuffle] = h.final_test_acc
    for model, accs in by_model.items():
        if True in accs and False in accs:
            drop = accs[False] - accs[True]
            print(f"{model.upper():<5} accuracy drop from shuffling: {drop:+.4f}")
    print("=" * 58)


def save_csv(histories: list[History], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "shuffle", "num_params", "final_test_acc", "final_test_loss"])
        for h in histories:
            writer.writerow(
                [h.model, h.shuffle, h.num_params,
                 f"{h.final_test_acc:.4f}", f"{h.test_loss[-1]:.4f}"]
            )


def save_json(histories: list[History], path: str) -> None:
    payload = [
        {
            "model": h.model,
            "shuffle": h.shuffle,
            "num_params": h.num_params,
            "train_loss": h.train_loss,
            "train_acc": h.train_acc,
            "test_loss": h.test_loss,
            "test_acc": h.test_acc,
        }
        for h in histories
    ]
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def plot_curves(histories: list[History], path: str) -> None:
    """Test-accuracy vs epoch for every experiment on one axis."""
    plt.figure(figsize=(8, 5))
    for h in histories:
        epochs = range(1, len(h.test_acc) + 1)
        style = "--" if h.shuffle else "-"
        plt.plot(epochs, h.test_acc, style, marker="o", label=h.label)
    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.title("Test accuracy per epoch")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_final_bars(histories: list[History], path: str) -> None:
    """Bar chart of final test accuracy, grouped original vs shuffled.

    The y-axis is zoomed into the data range, because every model scores well
    above 0.9 on MNIST — on a full 0–1 axis the bars look almost identical and
    the (real) differences between models disappear.
    """
    labels = [h.label for h in histories]
    accs = [h.final_test_acc for h in histories]
    colors = ["#4C72B0" if not h.shuffle else "#C44E52" for h in histories]

    # Focus the axis on the relevant band so meaningful gaps become visible.
    lo = max(0.0, math.floor((min(accs) - 0.02) * 100) / 100)
    hi = 1.0
    span = hi - lo

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, accs, color=colors)
    plt.ylabel("final test accuracy")
    plt.ylim(lo, hi)
    plt.title(
        "MLP vs CNN — original vs pixel-shuffled MNIST\n"
        f"(y-axis zoomed to {lo:.2f}–{hi:.2f} to reveal differences)"
    )
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.gca().set_axisbelow(True)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, acc + span * 0.012,
                 f"{acc:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_all(histories: list[History], out_dir: str = "results") -> None:
    """Write CSV + JSON + both plots into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    save_csv(histories, os.path.join(out_dir, "results.csv"))
    save_json(histories, os.path.join(out_dir, "history.json"))
    plot_curves(histories, os.path.join(out_dir, "accuracy_curves.png"))
    plot_final_bars(histories, os.path.join(out_dir, "final_accuracy.png"))
    print(f"\nSaved CSV, JSON and plots to '{out_dir}/'.")
