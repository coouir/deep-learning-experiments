"""Save results: a console table, a CSV/JSON dump and two plots.

* ``error_curves.png``    — training error vs epoch, plain (solid) vs residual
  (dashed), coloured by depth. Shows plain-56 sitting *above* plain-20.
* ``error_vs_depth.png``  — final train/test error as a function of depth, one
  line per family. The plain train-error line goes *up* with depth
  (degradation); the residual line does not.
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt

from .engine import History

DEPTH_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _color_by_depth(histories: list[History]) -> dict[int, str]:
    depths = sorted({h.depth for h in histories})
    return {d: DEPTH_COLORS[i % len(DEPTH_COLORS)] for i, d in enumerate(depths)}


def print_summary(histories: list[History]) -> None:
    """Print a final-error table and the plain-vs-residual degradation check."""
    print("\n" + "=" * 62)
    print("SUMMARY — final error (%) after training")
    print("=" * 62)
    print(f"{'model':<14}{'depth':>7}{'params':>12}{'train_err':>12}{'test_err':>12}")
    print("-" * 62)
    for h in sorted(histories, key=lambda h: (h.residual, h.depth)):
        print(f"{h.name:<14}{h.depth:>7}{h.num_params:>12,}"
              f"{h.final_train_err:>11.2f}%{h.final_test_err:>11.2f}%")
    print("=" * 62)

    # For each family, does going deeper raise or lower the training error?
    for residual in (False, True):
        fam = sorted([h for h in histories if h.residual == residual], key=lambda h: h.depth)
        if len(fam) < 2:
            continue
        shallow, deep = fam[0], fam[-1]
        delta = deep.final_train_err - shallow.final_train_err
        label = "resnet" if residual else "plain"
        verdict = "DEGRADES (deeper is worse)" if delta > 0 else "OK (deeper not worse)"
        print(f"{label:>6}: train_err {shallow.depth}→{deep.depth} layers = "
              f"{shallow.final_train_err:.2f}% → {deep.final_train_err:.2f}%  "
              f"({delta:+.2f}%p)  {verdict}")
    print("=" * 62)


def save_csv(histories: list[History], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "depth", "residual", "num_params",
                         "final_train_err", "final_test_err"])
        for h in histories:
            writer.writerow([h.name, h.depth, h.residual, h.num_params,
                             f"{h.final_train_err:.4f}", f"{h.final_test_err:.4f}"])


def save_json(histories: list[History], path: str) -> None:
    payload = [
        {
            "name": h.name, "depth": h.depth, "residual": h.residual,
            "num_params": h.num_params,
            "train_err": h.train_err, "test_err": h.test_err,
        }
        for h in histories
    ]
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def plot_error_curves(histories: list[History], path: str) -> None:
    """Training error vs epoch: plain (solid) vs residual (dashed), by depth."""
    colors = _color_by_depth(histories)
    plt.figure(figsize=(8, 5))
    for h in histories:
        style = "--" if h.residual else "-"
        epochs = range(1, len(h.train_err) + 1)
        plt.plot(epochs, h.train_err, style, color=colors[h.depth], label=h.name)
    plt.xlabel("epoch")
    plt.ylabel("training error (%)")
    plt.title("Training error vs epoch\nsolid = plain, dashed = residual (colour = depth)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_error_vs_depth(histories: list[History], path: str) -> None:
    """Final train/test error as a function of depth, one pair per family."""
    plt.figure(figsize=(8, 5))
    for residual, color in ((False, "#C44E52"), (True, "#4C72B0")):
        fam = sorted([h for h in histories if h.residual == residual], key=lambda h: h.depth)
        if not fam:
            continue
        xs = [h.depth for h in fam]
        label = "residual" if residual else "plain"
        plt.plot(xs, [h.final_train_err for h in fam], "-o", color=color, label=f"{label} train")
        plt.plot(xs, [h.final_test_err for h in fam], "--o", color=color, alpha=0.55,
                 label=f"{label} test")
    plt.xlabel("depth (layers)")
    plt.ylabel("final error (%)")
    plt.title("Error vs depth\nplain train-error rises with depth (degradation); residual does not")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_all(histories: list[History], out_dir: str = "results") -> None:
    os.makedirs(out_dir, exist_ok=True)
    save_csv(histories, os.path.join(out_dir, "results.csv"))
    save_json(histories, os.path.join(out_dir, "history.json"))
    plot_error_curves(histories, os.path.join(out_dir, "error_curves.png"))
    plot_error_vs_depth(histories, os.path.join(out_dir, "error_vs_depth.png"))
    print(f"\nSaved CSV, JSON and plots to '{out_dir}/'.")
