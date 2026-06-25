"""Benchmark training throughput across batch sizes (MNIST).

Why are batch sizes "usually" powers of two? The common claim is that GPUs are
happiest with sizes aligned to the warp size (32) and to tensor-core tile sizes
(multiples of 8/16), so 32/64/128/256... should be measurably faster than nearby
non-powers. This script tests that empirically: it trains the *same* small CNN
at every requested batch size and measures throughput (samples/second) and final
accuracy.

By default it benchmarks each power of two together with both neighbours
(31/32/33, 63/64/65, ...). Checking both sides isolates the "is 2^n special?"
question and guards against a one-sided fluke, while keeping the magnitudes
almost equal so batch size's separate effect on convergence is held roughly
constant.

Examples
--------
    python main.py                                   # default sweep, 2 timed epochs
    python main.py --epochs 3 --warmup 1             # average more timed epochs
    python main.py --batch-sizes 64 96 128 192 256   # custom sweep
"""

from __future__ import annotations

import argparse

from src.engine import resolve_device, run_sweep
from src.report import print_summary, save_all

DEFAULT_BATCH_SIZES = [31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Throughput vs batch size: powers of two vs the rest (MNIST)."
    )
    p.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_BATCH_SIZES,
        help="batch sizes to benchmark (default: powers of two and their n+1 neighbours)",
    )
    p.add_argument("--epochs", type=int, default=2, help="timed epochs per batch size (default: 2)")
    p.add_argument("--warmup", type=int, default=1, help="untimed warm-up epochs (default: 1)")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate for Adam (default: 1e-3)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (default: 2)")
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="device to benchmark on (default: auto = CUDA > MPS > CPU)",
    )
    p.add_argument("--data-dir", default="data", help="where MNIST is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Timed epochs: {args.epochs} (+{args.warmup} warm-up) per batch size")

    results = run_sweep(
        batch_sizes=args.batch_sizes,
        data_dir=args.data_dir,
        epochs=args.epochs,
        warmup=args.warmup,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.num_workers,
        device=device,
    )

    print_summary(results)
    save_all(results, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
