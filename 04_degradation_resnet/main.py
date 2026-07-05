"""The degradation problem: do deeper plain nets train *worse*? (CIFAR-10)

Vanishing gradients are handled by BatchNorm + ReLU, yet He et al. (2015)
observed that a deeper *plain* network reaches **higher training error** than a
shallower one — an optimisation failure, not overfitting. Residual (skip)
connections fix it. This script reproduces that comparison: for each requested
depth it trains a plain net and a residual net (identical except for the skip)
and reports training vs test error.

Examples
--------
    python main.py                                  # depths 20 & 56, plain + residual
    python main.py --depths 20 32 44 56 --epochs 30
    python main.py --depths 20 56 --device cuda
"""

from __future__ import annotations

import argparse

import torch.nn as nn

from src.data import load_cifar
from src.engine import resolve_device, run_experiment, set_seed
from src.gradients import conv_grad_norms, print_grad_summary, save_grad_analysis
from src.models import build_model
from src.report import print_summary, save_all

DEFAULT_DEPTHS = [20, 56]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plain vs residual deep nets — the degradation problem (CIFAR-10)."
    )
    p.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=DEFAULT_DEPTHS,
        help="network depths to compare, each 6n+2 (default: 20 56)",
    )
    p.add_argument("--epochs", type=int, default=20, help="epochs per network (default: 20)")
    p.add_argument("--lr", type=float, default=0.1, help="initial SGD learning rate (default: 0.1)")
    p.add_argument("--batch-size", type=int, default=128, help="batch size (default: 128)")
    p.add_argument("--weight-decay", type=float, default=5e-4, help="weight decay (default: 5e-4)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                   help="device (default: auto = CUDA > MPS > CPU)")
    p.add_argument("--data-dir", default="data", help="where CIFAR-10 is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")
    print(f"Depths: {args.depths} | epochs: {args.epochs} | plain + residual each")

    # Load CIFAR-10 once and move it onto the device; every run reuses these
    # GPU-resident tensors (augmentation happens on the GPU, see data.py).
    train_x, train_y, test_x, test_y = load_cifar(args.data_dir)
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(f"Loaded CIFAR-10 onto {device}: train {tuple(train_x.shape)}, test {tuple(test_x.shape)}")

    # For each depth, train the plain net then the residual net (identical but
    # for the skip connection) so the two are directly comparable. For each we
    # also record the per-layer gradient norm at initialisation, to show the
    # gradients do not vanish with depth (i.e. degradation ≠ vanishing gradient).
    fixed_x, fixed_y = train_x[: args.batch_size], train_y[: args.batch_size]
    histories, grad_results = [], []
    for depth in args.depths:
        for residual in (False, True):
            history = run_experiment(
                depth=depth,
                residual=residual,
                train_x=train_x,
                train_y=train_y,
                test_x=test_x,
                test_y=test_y,
                epochs=args.epochs,
                lr=args.lr,
                batch_size=args.batch_size,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=device,
            )
            histories.append(history)

            # Gradient magnitude at init on a fixed batch (same seed as training).
            set_seed(args.seed)
            grad_model = build_model(depth, residual=residual).to(device)
            norms = conv_grad_norms(grad_model, fixed_x, fixed_y, nn.CrossEntropyLoss())
            grad_results.append((history.name, norms))

    print_summary(histories)
    print_grad_summary(grad_results)
    save_all(histories, out_dir=args.out_dir)
    save_grad_analysis(grad_results, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
