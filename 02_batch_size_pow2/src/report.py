"""Save results: a console table, a CSV/JSON dump and comparison plots.

The plots highlight the powers of two so you can see at a glance whether they
sit on a different curve from their non-power-of-two neighbours.
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

from .engine import BenchResult

POW2_COLOR = "#DD8452"   # powers of two
OTHER_COLOR = "#4C72B0"  # everything else


def print_summary(results: list[BenchResult]) -> None:
    """Print a timing table plus a power-of-two vs neighbour comparison."""
    ordered = sorted(results, key=lambda r: r.batch_size)

    print("\n" + "=" * 70)
    print("SUMMARY — throughput by batch size")
    print("=" * 70)
    print(f"{'batch':>6}{'pow2':>6}{'steps':>8}{'epoch_s':>10}{'samples/s':>14}{'test_acc':>10}")
    print("-" * 70)
    for r in ordered:
        print(
            f"{r.batch_size:>6}{'yes' if r.is_pow2 else '-':>6}{r.steps_per_epoch:>8}"
            f"{r.mean_epoch_time:>10.2f}{r.throughput:>14,.0f}{r.final_test_acc:>10.4f}"
        )
    print("=" * 70)

    # For each power of two, compare against BOTH immediate neighbours (n-1 and
    # n+1) when they were benchmarked. Checking both sides isolates the "is 2^n
    # special?" question and guards against a one-sided fluke: 2^n only looks
    # special if it beats the values on either side of it.
    by_bs = {r.batch_size: r for r in ordered}
    compared = False
    for r in ordered:
        if not r.is_pow2:
            continue
        for offset in (-1, 1):
            neighbour = by_bs.get(r.batch_size + offset)
            if neighbour is None:
                continue
            delta = (r.throughput / neighbour.throughput - 1.0) * 100.0
            if not compared:
                print("Power-of-two vs neighbours (n-1, n+1) — throughput difference:")
                compared = True
            print(
                f"  {r.batch_size:>4} vs {neighbour.batch_size:<4}: "
                f"{delta:+5.1f}%  ({r.throughput:,.0f} vs {neighbour.throughput:,.0f} samples/s)"
            )
    if compared:
        print("=" * 70)


def save_csv(results: list[BenchResult], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["batch_size", "is_pow2", "steps_per_epoch", "mean_epoch_time",
             "throughput_samples_per_s", "final_test_acc"]
        )
        for r in sorted(results, key=lambda r: r.batch_size):
            writer.writerow(
                [r.batch_size, r.is_pow2, r.steps_per_epoch,
                 f"{r.mean_epoch_time:.4f}", f"{r.throughput:.1f}",
                 f"{r.final_test_acc:.4f}"]
            )


def save_json(results: list[BenchResult], path: str) -> None:
    payload = [
        {
            "batch_size": r.batch_size,
            "is_pow2": r.is_pow2,
            "steps_per_epoch": r.steps_per_epoch,
            "epoch_times": r.epoch_times,
            "mean_epoch_time": r.mean_epoch_time,
            "throughput_samples_per_s": r.throughput,
            "final_test_acc": r.final_test_acc,
        }
        for r in sorted(results, key=lambda r: r.batch_size)
    ]
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def plot_throughput(results: list[BenchResult], path: str) -> None:
    """Throughput vs batch size, powers of two highlighted.

    The x-axis is log2-scaled so powers of two land on round gridlines and their
    neighbours sit right beside them.
    """
    ordered = sorted(results, key=lambda r: r.batch_size)
    xs = [r.batch_size for r in ordered]
    ys = [r.throughput for r in ordered]
    colors = [POW2_COLOR if r.is_pow2 else OTHER_COLOR for r in ordered]

    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, "-", color="#BBBBBB", zorder=1)  # connecting trend line
    plt.scatter(xs, ys, c=colors, s=70, zorder=2, edgecolors="white")
    for r in ordered:
        plt.annotate(
            str(r.batch_size),
            (r.batch_size, r.throughput),
            textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=8,
        )
    plt.xscale("log", base=2)
    plt.xlabel("batch size (log2 scale)")
    plt.ylabel("throughput (samples / second)")
    plt.title("Training throughput vs batch size\n(orange = power of two)")
    plt.grid(True, which="both", alpha=0.3)
    _pow2_legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_accuracy(results: list[BenchResult], path: str) -> None:
    """Final test accuracy vs batch size (a fixed-epoch convergence view)."""
    ordered = sorted(results, key=lambda r: r.batch_size)
    xs = [r.batch_size for r in ordered]
    ys = [r.final_test_acc for r in ordered]
    colors = [POW2_COLOR if r.is_pow2 else OTHER_COLOR for r in ordered]

    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, "-", color="#BBBBBB", zorder=1)
    plt.scatter(xs, ys, c=colors, s=70, zorder=2, edgecolors="white")
    plt.xscale("log", base=2)
    plt.xlabel("batch size (log2 scale)")
    plt.ylabel("final test accuracy")
    plt.title("Final test accuracy vs batch size\n(same epochs & learning rate for all)")
    plt.grid(True, which="both", alpha=0.3)
    _pow2_legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _pow2_legend() -> None:
    """Add a small manual legend distinguishing pow2 from other points."""
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=POW2_COLOR,
               markersize=9, label="power of two"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OTHER_COLOR,
               markersize=9, label="other"),
    ]
    plt.legend(handles=handles)


def save_all(results: list[BenchResult], out_dir: str = "results") -> None:
    """Write CSV + JSON + both plots into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    save_csv(results, os.path.join(out_dir, "results.csv"))
    save_json(results, os.path.join(out_dir, "history.json"))
    plot_throughput(results, os.path.join(out_dir, "throughput.png"))
    plot_accuracy(results, os.path.join(out_dir, "accuracy.png"))
    print(f"\nSaved CSV, JSON and plots to '{out_dir}/'.")
