"""Train a 3-conv CNN on CIFAR-10 and visualise its feature maps.

After training we pick a few test images (one per class) and, for each:
  * save a grid of **all** channels of every conv layer's feature map,
  * save the **sum of the last conv layer's** feature maps overlaid on the image,
    showing where the network responded most.

Examples
--------
    python main.py                       # 20 epochs, 4 sample images
    python main.py --epochs 30 --num-samples 6
    python main.py --device cuda
"""

from __future__ import annotations

import argparse
import os

import torch

from src.data import CIFAR_CLASSES, load_cifar
from src.engine import accuracy, resolve_device, train_model
from src.visualize import activation_response, feature_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-conv CNN feature-map visualisation (CIFAR-10).")
    p.add_argument("--epochs", type=int, default=20, help="training epochs (default: 20)")
    p.add_argument("--lr", type=float, default=0.1, help="initial SGD learning rate (default: 0.1)")
    p.add_argument("--batch-size", type=int, default=128, help="batch size (default: 128)")
    p.add_argument("--weight-decay", type=float, default=5e-4, help="weight decay (default: 5e-4)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--num-samples", type=int, default=4, help="images to visualise, one per class (default: 4)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                   help="device (default: auto = CUDA > MPS > CPU)")
    p.add_argument("--data-dir", default="data", help="where CIFAR-10 is stored (default: data/)")
    p.add_argument("--out-dir", default="results", help="where to write outputs (default: results/)")
    return p.parse_args()


def pick_samples(test_y: torch.Tensor, num_samples: int) -> list[int]:
    """First test index of each of the first ``num_samples`` classes (for variety)."""
    idxs = []
    for cls in range(min(num_samples, 10)):
        hit = (test_y == cls).nonzero(as_tuple=True)[0]
        if len(hit):
            idxs.append(int(hit[0]))
    return idxs


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")

    train_x, train_y, test_x, test_y = load_cifar(args.data_dir)
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(f"CIFAR-10 on {device}: train {tuple(train_x.shape)}, test {tuple(test_x.shape)}")

    model = train_model(
        train_x, train_y, test_x, test_y,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        weight_decay=args.weight_decay, seed=args.seed, device=device,
    )
    print(f"\nFinal test accuracy: {accuracy(model, test_x, test_y):.2f}%")

    os.makedirs(args.out_dir, exist_ok=True)
    model.eval()
    for idx in pick_samples(test_y, args.num_samples):
        image = test_x[idx]
        true_name = CIFAR_CLASSES[int(test_y[idx])]
        with torch.no_grad():
            logits, feats = model(image.unsqueeze(0), return_features=True)
        pred_name = CIFAR_CLASSES[int(logits.argmax(1))]
        tag = f"{true_name}_pred-{pred_name}"
        print(f"  sample '{true_name}' → predicted '{pred_name}'")

        for layer_i, fmap in enumerate(feats, start=1):
            feature_grid(
                fmap[0],
                os.path.join(args.out_dir, f"{tag}_layer{layer_i}.png"),
                title=f"{true_name}: conv layer {layer_i} feature maps ({fmap.shape[1]} channels)",
            )
        activation_response(
            image, feats[-1][0],
            os.path.join(args.out_dir, f"{tag}_response.png"),
            title=f"{true_name} → {pred_name}: where the CNN responded (Σ last conv layer)",
        )

    print(f"\nSaved feature-map visualisations to '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
