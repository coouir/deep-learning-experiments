"""Why do residual nets optimise better? Visualise the loss landscape (CIFAR-10).

For each family (plain, residual) at a chosen depth we train the network, then
plot the loss on a filter-normalised 2D plane around the trained weights
(Li et al., 2018). The plain net's surface is expected to be chaotic and
non-convex; the residual net's, a smooth near-convex bowl.

Examples
--------
    python landscape.py                     # plain-56 vs resnet-56, 21x21 grid
    python landscape.py --depth 20 --grid 15
    python landscape.py --device mps --epochs 20
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from src.data import load_cifar
from src.engine import evaluate_error, resolve_device, train_model
from src.landscape import filter_normalized_direction, loss_grid, plot_landscapes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Filter-normalised loss landscape: plain vs residual (CIFAR-10)."
    )
    p.add_argument("--depth", type=int, default=56, help="network depth, 6n+2 (default: 56)")
    p.add_argument("--epochs", type=int, default=20, help="training epochs per net (default: 20)")
    p.add_argument("--grid", type=int, default=21, help="landscape grid resolution (default: 21)")
    p.add_argument("--span", type=float, default=1.0, help="grid half-width in each direction (default: 1.0)")
    p.add_argument("--loss-subset", type=int, default=2000, help="train images used to estimate loss (default: 2000)")
    p.add_argument("--eval-batch", type=int, default=1000, help="forward batch size for loss eval (default: 1000)")
    p.add_argument("--lr", type=float, default=0.1, help="initial SGD learning rate (default: 0.1)")
    p.add_argument("--batch-size", type=int, default=128, help="training batch size (default: 128)")
    p.add_argument("--seed", type=int, default=42, help="training seed (default: 42)")
    p.add_argument("--dir-seed", type=int, default=0, help="seed for the random directions (default: 0)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                   help="device (default: auto = CUDA > MPS > CPU)")
    p.add_argument("--data-dir", default="data", help="where CIFAR-10 is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device} | depth {args.depth} | grid {args.grid}x{args.grid}")

    train_x, train_y, test_x, test_y = load_cifar(args.data_dir)
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)

    coords = np.linspace(-args.span, args.span, args.grid)
    # A fixed, un-augmented slice of the training set defines the loss surface.
    lx, ly = train_x[: args.loss_subset], train_y[: args.loss_subset]
    criterion = nn.CrossEntropyLoss()

    results = []
    for residual in (False, True):
        name = f"{'resnet' if residual else 'plain'}-{args.depth}"
        model = train_model(
            depth=args.depth, residual=residual,
            train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y,
            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
            seed=args.seed, device=device,
        )
        tr = evaluate_error(model, lx, ly)
        te = evaluate_error(model, test_x, test_y)
        print(f"  {name}: train_err(subset) {tr:.2f}% | test_err {te:.2f}%")

        d1 = filter_normalized_direction(model, args.dir_seed, device)
        d2 = filter_normalized_direction(model, args.dir_seed + 1, device)
        print(f"  computing {args.grid}x{args.grid} loss landscape for {name} ...", flush=True)
        grid = loss_grid(model, lx, ly, criterion, d1, d2, coords, eval_batch=args.eval_batch)
        results.append((name, coords, grid))

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(
        os.path.join(args.out_dir, "landscape_grids.npz"),
        coords=coords,
        **{name.replace("-", "_"): grid for name, _, grid in results},
    )
    plot_landscapes(results, os.path.join(args.out_dir, "loss_landscape.png"))

    print("\n" + "=" * 58)
    print("SUMMARY — loss at trained minimum vs across the plane")
    print("=" * 58)
    print(f"{'model':<14}{'center':>10}{'max':>10}{'max/center':>12}")
    print("-" * 58)
    c = args.grid // 2
    for name, _, grid in results:
        center, gmax = grid[c, c], grid.max()
        print(f"{name:<14}{center:>10.3f}{gmax:>10.3f}{gmax / center:>12.1f}")
    print("=" * 58)
    print(f"Saved plot + grids to '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
