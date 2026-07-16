"""Console summary, CSV/JSON dumps and the four plots.

* ``accuracy_curves.png``  — test accuracy vs epoch. Colour = arm, style = depth.
  Plain should collapse as depth grows; identity should not (at first).
* ``acc_vs_depth.png``     — final test accuracy vs depth, one line per arm.
  This is where "the gap widens with depth" either shows up or does not.
* ``drift_trajectory.png`` — mean ``fn_drift`` vs epoch, log scale. ``identity``
  and ``resnet`` both start at 0; the question is which one stays low.
* ``drift_heatmap.png``    — ``w_drift`` over (layer x epoch) for ``identity``,
  one panel per depth. Shows *where* in the stack the identity breaks first.
"""

from __future__ import annotations

import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt

from .engine import History

ARM_COLORS = {"plain": "#C44E52", "identity": "#DD8452", "resnet": "#4C72B0"}
DEPTH_STYLES = ["-", "--", ":", "-."]

# fn_drift is *exactly* 0 at epoch 0 for identity and resnet. A log axis cannot
# show that, and flooring it at some epsilon invents an enormous fake rise out of
# the floor. symlog keeps the decades where the action is and still plots the
# true zero: below this threshold the axis is linear.
SYMLOG_LINTHRESH = 1e-3


def _style_by_depth(histories: list[History]) -> dict[int, str]:
    depths = sorted({h.depth for h in histories})
    return {d: DEPTH_STYLES[i % len(DEPTH_STYLES)] for i, d in enumerate(depths)}


def _norms(histories: list[History]) -> list[str]:
    return sorted({h.norm for h in histories}, reverse=True)  # "none" before "bn"


def print_summary(histories: list[History]) -> None:
    print("\n" + "=" * 78)
    print("SUMMARY — final test accuracy and identity drift")
    print("=" * 78)
    print(f"{'arm':<10}{'depth':>7}{'norm':>7}{'params':>11}{'test_acc':>11}"
          f"{'fn_drift(0)':>14}{'fn_drift(end)':>15}")
    print("-" * 78)
    for h in sorted(histories, key=lambda h: (h.norm, h.depth, h.arm)):
        acc = "diverged" if h.diverged else f"{h.final_test_acc:.2f}%"
        print(f"{h.arm:<10}{h.depth:>7}{h.norm:>7}{h.num_params:>11,}{acc:>11}"
              f"{h.fn_drift[0]:>14.3e}{h.fn_drift[-1]:>15.3e}")
    print("=" * 78)

    # The hypothesis, stated as a number: how much accuracy does each arm lose
    # between the shallowest and the deepest network?
    for norm in _norms(histories):
        print(f"\n[norm={norm}] test accuracy across depth")
        for arm in ("plain", "identity", "resnet"):
            fam = sorted([h for h in histories if h.arm == arm and h.norm == norm], key=lambda h: h.depth)
            if len(fam) < 2:
                continue
            shallow, deep = fam[0], fam[-1]
            if shallow.diverged or deep.diverged:
                print(f"  {arm:<9} {shallow.depth}→{deep.depth}: a run diverged")
                continue
            delta = deep.final_test_acc - shallow.final_test_acc
            print(f"  {arm:<9} {shallow.depth}→{deep.depth} layers: "
                  f"{shallow.final_test_acc:.2f}% → {deep.final_test_acc:.2f}% ({delta:+.2f}%p)")


def save_results_csv(histories: list[History], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "depth", "norm", "seed", "num_params", "diverged",
                    "final_train_acc", "final_test_acc", "fn_drift_init", "fn_drift_final"])
        for h in histories:
            w.writerow([h.arm, h.depth, h.norm, h.seed, h.num_params, int(h.diverged),
                        f"{h.train_acc[-1]:.4f}" if h.train_acc else "",
                        f"{h.final_test_acc:.4f}" if h.test_acc else "",
                        f"{h.fn_drift[0]:.6e}", f"{h.fn_drift[-1]:.6e}"])


def save_history_json(histories: list[History], path: str) -> None:
    payload = [
        {"arm": h.arm, "depth": h.depth, "norm": h.norm, "seed": h.seed,
         "num_params": h.num_params, "diverged": h.diverged,
         "train_acc": h.train_acc, "test_acc": h.test_acc, "fn_drift": h.fn_drift}
        for h in histories
    ]
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _panels(histories: list[History], figsize=(6.5, 4.6)):
    norms = _norms(histories)
    fig, axes = plt.subplots(1, len(norms), figsize=(figsize[0] * len(norms), figsize[1]), squeeze=False)
    return fig, dict(zip(norms, axes[0]))


def plot_accuracy_curves(histories: list[History], path: str) -> None:
    styles = _style_by_depth(histories)
    fig, axes = _panels(histories)
    for norm, ax in axes.items():
        for h in [h for h in histories if h.norm == norm]:
            if not h.test_acc:
                continue
            ax.plot(range(1, len(h.test_acc) + 1), h.test_acc,
                    styles[h.depth], color=ARM_COLORS[h.arm], label=h.name)
        ax.set_xlabel("epoch")
        ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"norm = {norm}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Test accuracy — colour = arm, line style = depth")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_acc_vs_depth(histories: list[History], path: str) -> None:
    fig, axes = _panels(histories)
    for norm, ax in axes.items():
        for arm, color in ARM_COLORS.items():
            fam = sorted([h for h in histories if h.arm == arm and h.norm == norm and not h.diverged],
                         key=lambda h: h.depth)
            if not fam:
                continue
            ax.plot([h.depth for h in fam], [h.final_test_acc for h in fam],
                    "-o", color=color, label=arm)
        ax.set_xlabel("depth (layers)")
        ax.set_ylabel("final test accuracy (%)")
        ax.set_title(f"norm = {norm}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Does the gap widen with depth?")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_drift_trajectory(histories: list[History], path: str) -> None:
    """Mean ||block(h)-h||/||h|| per epoch. For ``resnet`` this is ||F(h)||/||h||."""
    styles = _style_by_depth(histories)
    fig, axes = _panels(histories)
    for norm, ax in axes.items():
        for h in [h for h in histories if h.norm == norm]:
            ax.plot(range(len(h.fn_drift)), h.fn_drift, styles[h.depth],
                    color=ARM_COLORS[h.arm], label=h.name)
        ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
        ax.axhline(0.0, color="k", lw=0.6, alpha=0.4)
        ax.set_xlabel("epoch (0 = at initialisation)")
        ax.set_ylabel(r"mean $\|block(h)-h\| \, / \, \|h\|$")
        ax.set_title(f"norm = {norm}")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Identity drift — identity & resnet both start at 0; who stays there?")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_drift_heatmap(weight_rows: list[dict], path: str, arm: str = "identity",
                       norm: str = "none") -> None:
    """``w_drift`` over (layer x epoch) for one arm — where does identity break first?"""
    rows = [r for r in weight_rows if r["arm"] == arm and r["norm"] == norm]
    if not rows:
        return
    depths = sorted({r["depth"] for r in rows})
    fig, axes = plt.subplots(1, len(depths), figsize=(5.2 * len(depths), 4.4), squeeze=False)

    for ax, depth in zip(axes[0], depths):
        sub = [r for r in rows if r["depth"] == depth]
        epochs = sorted({r["epoch"] for r in sub})
        layers = sorted({r["layer_idx"] for r in sub})
        lookup = {(r["epoch"], r["layer_idx"]): r["w_drift"] for r in sub}
        grid = [[lookup.get((e, l), math.nan) for e in epochs] for l in layers]

        im = ax.imshow(grid, aspect="auto", origin="lower", cmap="magma",
                       extent=(epochs[0] - 0.5, epochs[-1] + 0.5, layers[0] - 0.5, layers[-1] + 0.5))
        # Mark the two stage transitions: identity is undefined there for every arm.
        for r in sub:
            if r["is_transition"] and r["epoch"] == epochs[0]:
                ax.axhline(r["layer_idx"], color="#7FDBFF", lw=0.8, alpha=0.7)
        ax.set_xlabel("epoch")
        ax.set_ylabel("conv layer index (input → output)")
        ax.set_title(f"{arm}-{depth} (norm={norm})")
        fig.colorbar(im, ax=ax, label=r"$\|W-\delta\|_F \, / \, \|\delta\|_F$")

    fig.suptitle("Where the identity breaks first (blue lines = stage transitions)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_all(histories: list[History], weight_rows: list[dict], out_dir: str = "results") -> None:
    os.makedirs(out_dir, exist_ok=True)
    save_results_csv(histories, os.path.join(out_dir, "results.csv"))
    save_history_json(histories, os.path.join(out_dir, "history.json"))
    plot_accuracy_curves(histories, os.path.join(out_dir, "accuracy_curves.png"))
    plot_acc_vs_depth(histories, os.path.join(out_dir, "acc_vs_depth.png"))
    plot_drift_trajectory(histories, os.path.join(out_dir, "drift_trajectory.png"))
    for norm in _norms(histories):
        suffix = "" if norm == "none" else f"_{norm}"
        plot_drift_heatmap(weight_rows, os.path.join(out_dir, f"drift_heatmap{suffix}.png"), norm=norm)
    print(f"\nSaved CSVs, JSON and plots to '{out_dir}/'.")
