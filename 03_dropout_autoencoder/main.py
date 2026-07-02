"""Demonstrate dropout as a regulariser, using an autoencoder on MNIST.

We deliberately train on a tiny subset of MNIST (default 1000 images) so a
roomy autoencoder overfits: it drives the *train* reconstruction error very low
while the *test* error stays high. We then compare several dropout rates and
watch the train/test gap.

Hypothesis
----------
* ``dropout=0``  → large train/test gap (memorises the training images).
* ``dropout>0``  → smaller gap and lower test error (better generalisation),
  up to a point where too much dropout underfits.

Examples
--------
    python main.py                                   # dropout 0.0 / 0.2 / 0.5
    python main.py --dropouts 0 0.1 0.3 0.5 --epochs 150
    python main.py --train-size 500 --device mps
"""

from __future__ import annotations

import argparse

from src.data import get_sample_images
from src.engine import reconstruct, resolve_device, run_experiment
from src.report import print_summary, save_all
from src.weights import print_weight_summary, save_weight_analysis

DEFAULT_DROPOUTS = [0.0, 0.05, 0.1, 0.2, 0.3]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dropout as a regulariser in an autoencoder (MNIST)."
    )
    p.add_argument(
        "--dropouts",
        type=float,
        nargs="+",
        default=DEFAULT_DROPOUTS,
        help="dropout rates to compare (default: 0.0 0.05 0.1 0.2 0.3)",
    )
    p.add_argument("--epochs", type=int, default=300, help="epochs per run (default: 300)")
    p.add_argument("--train-size", type=int, default=500,
                   help="size of the small training subset that induces overfitting (default: 500)")
    p.add_argument("--latent-dim", type=int, default=64, help="autoencoder latent size (default: 64)")
    p.add_argument("--batch-size", type=int, default=128, help="batch size (default: 128)")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate for Adam (default: 1e-3)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--num-vis", type=int, default=8, help="how many test digits to visualise (default: 8)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                   help="device (default: auto = CUDA > MPS > CPU)")
    p.add_argument("--data-dir", default="data", help="where MNIST is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")
    print(f"Dropout rates: {args.dropouts} | train subset: {args.train_size} images")

    vis_images = get_sample_images(args.num_vis, data_dir=args.data_dir)

    histories, recons, models = [], [], []
    for p in args.dropouts:
        history, model = run_experiment(
            dropout=p,
            epochs=args.epochs,
            train_size=args.train_size,
            latent_dim=args.latent_dim,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )
        histories.append(history)
        recons.append(reconstruct(model, vis_images, device))
        models.append(model)

    labels = [h.label for h in histories]
    print_summary(histories)
    print_weight_summary(models, labels)
    save_all(histories, originals=vis_images, recons=recons, out_dir=args.out_dir)
    save_weight_analysis(models, labels, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
