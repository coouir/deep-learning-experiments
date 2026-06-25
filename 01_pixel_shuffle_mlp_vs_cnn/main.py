"""Run the four MNIST experiments and compare them.

Experiments
-----------
1. MLP on original MNIST
2. MLP on pixel-shuffled MNIST
3. CNN on original MNIST
4. CNN on pixel-shuffled MNIST

The same fixed pixel permutation is used for experiments 2 and 4, so the only
thing that changes between, say, (3) and (4) is whether the CNN gets to see the
real spatial layout of the digits.

Examples
--------
    python main.py                       # run all four, 5 epochs each
    python main.py --epochs 10           # train longer
    python main.py --only cnn            # just the two CNN runs
    python main.py --only mlp --epochs 8
"""

from __future__ import annotations

import argparse

from src.engine import get_device, run_experiment
from src.report import print_summary, save_all


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLP vs CNN under a fixed pixel shuffle (MNIST).")
    p.add_argument("--epochs", type=int, default=5, help="epochs per experiment (default: 5)")
    p.add_argument("--batch-size", type=int, default=128, help="batch size (default: 128)")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate (default: 1e-3)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--data-dir", default="data", help="where MNIST is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    p.add_argument(
        "--only",
        choices=["mlp", "cnn", "all"],
        default="all",
        help="run only one model's two conditions, or all four (default: all)",
    )
    return p.parse_args()


def build_plan(only: str) -> list[tuple[str, bool]]:
    """Return the list of (model_name, shuffle_pixels) experiments to run."""
    models = ["mlp", "cnn"] if only == "all" else [only]
    return [(m, shuffle) for m in models for shuffle in (False, True)]


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    plan = build_plan(args.only)
    histories = []
    for model_name, shuffle in plan:
        history = run_experiment(
            model_name=model_name,
            shuffle_pixels=shuffle,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            data_dir=args.data_dir,
            seed=args.seed,
            device=device,
        )
        histories.append(history)

    print_summary(histories)
    save_all(histories, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
