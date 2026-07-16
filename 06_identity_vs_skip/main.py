"""Identity initialisation vs skip connections: is starting at the identity enough?

A ResNet block computes ``y = x + F(x)``, so with ``F`` zero-initialised it *is*
the identity at step 0. A plain block ``y = G(x)`` can be made the identity too —
just initialise every conv to a Dirac delta. Both networks therefore start from
the same function. Only one of them is *structurally* held there.

Three arms, one backbone (``plain`` and ``identity`` are the same class; they
differ in one argument to ``initialize``):

    plain      PlainBlock    + Kaiming   — not the identity at init
    identity   PlainBlock    + Dirac     — exact identity at init
    resnet     ResidualBlock + Kaiming   — exact identity at init (F zero-init)

Every epoch we log, per layer, how far the network has drifted from the identity
in weight space (``||W - delta||``) and in function space (``||block(h) - h||``).

Examples
--------
    python main.py --smoke                     # depth 20, 2 epochs, 5k images
    python main.py                             # depths 20/56/110, norm none + bn
    python main.py --depths 20 56 --norms none --epochs 30
"""

from __future__ import annotations

import argparse

from src.data import load_cifar
from src.drift import probe_batch, save_drift_csvs
from src.engine import ARMS, check_identity_init, resolve_device, run_experiment
from src.report import print_summary, save_all

DEFAULT_DEPTHS = [20, 56, 110]
DEFAULT_NORMS = ["none", "bn"]

# The learning rate that works depends on whether BatchNorm is present, not on
# which arm is being trained — so a per-norm default keeps the comparison fair
# while keeping every arm alive. Measured on an RTX 3080, depths 20 and 110:
#
#   norm=none, lr=0.1   -> plain and identity collapse to exactly 10% (chance)
#   norm=none, lr=0.05  -> fine at depth 20, all three stall at depth 110
#   norm=none, lr=0.01  -> all three train at both depths          <- default
#   norm=bn,   lr=0.1   -> the classic ResNet setting (as in 04)   <- default
#
# One LR per norm, applied identically to all three arms and all depths.
DEFAULT_LR = {"none": 0.01, "bn": 0.1}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--depths", type=int, nargs="+", default=DEFAULT_DEPTHS,
                   help="depths to sweep, each 6n+2 (default: 20 56 110)")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS),
                   help="which arms to train (default: all three)")
    p.add_argument("--norms", nargs="+", default=DEFAULT_NORMS, choices=["none", "bn"],
                   help="normalisation variants to run (default: none bn)")
    p.add_argument("--epochs", type=int, default=30, help="epochs per run (default: 30)")
    p.add_argument("--lr", type=float, default=None,
                   help=f"initial SGD learning rate; default depends on --norm {DEFAULT_LR}")
    p.add_argument("--batch-size", type=int, default=128, help="batch size (default: 128)")
    p.add_argument("--weight-decay", type=float, default=5e-4, help="weight decay (default: 5e-4)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--train-subset", type=int, default=0,
                   help="use only the first N training images (0 = all)")
    p.add_argument("--no-residual-zero-init", action="store_true",
                   help="initialise the residual branch with Kaiming instead of zeros; "
                        "the resnet arm then does NOT start at the identity")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                   help="device (default: auto = CUDA > MPS > CPU)")
    p.add_argument("--data-dir", default="data", help="where CIFAR-10 is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    p.add_argument("--smoke", action="store_true",
                   help="fast pipeline check: depth 20, 2 epochs, 5k images, norm=none")
    return p.parse_args()


def apply_smoke_defaults(args: argparse.Namespace) -> None:
    args.depths = [20]
    args.norms = ["none"]
    args.epochs = 2
    args.train_subset = 5000
    args.out_dir = "results/smoke"  # under results/, which the repo .gitignore covers


def main() -> None:
    args = parse_args()
    if args.smoke:
        apply_smoke_defaults(args)

    device = resolve_device(args.device)
    residual_zero_init = not args.no_residual_zero_init
    print(f"Device: {device}")
    print(f"Depths: {args.depths} | norms: {args.norms} | arms: {args.arms} | epochs: {args.epochs}")
    print(f"residual zero-init: {residual_zero_init}")

    train_x, train_y, test_x, test_y = load_cifar(args.data_dir)
    if args.train_subset:
        train_x, train_y = train_x[: args.train_subset], train_y[: args.train_subset]
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(f"Loaded CIFAR-10 onto {device}: train {tuple(train_x.shape)}, test {tuple(test_x.shape)}")

    # Before training anything, verify the premises the whole comparison rests on.
    probe = probe_batch(train_x)
    for norm in args.norms:
        for depth in args.depths:
            check_identity_init(depth, norm, args.seed, device, probe)

    histories, weight_rows, function_rows = [], [], []
    for norm in args.norms:
        lr = args.lr if args.lr is not None else DEFAULT_LR[norm]
        print(f"\n----- norm={norm} | lr={lr} -----")
        for depth in args.depths:
            for arm in args.arms:
                history, w_rows, f_rows = run_experiment(
                    arm=arm, depth=depth, norm=norm,
                    train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y,
                    epochs=args.epochs, lr=lr, batch_size=args.batch_size,
                    weight_decay=args.weight_decay, seed=args.seed,
                    residual_zero_init=residual_zero_init, device=device,
                )
                histories.append(history)
                weight_rows.extend(w_rows)
                function_rows.extend(f_rows)

    print_summary(histories)
    save_all(histories, weight_rows, out_dir=args.out_dir)
    save_drift_csvs(weight_rows, function_rows, args.out_dir)


if __name__ == "__main__":
    main()
