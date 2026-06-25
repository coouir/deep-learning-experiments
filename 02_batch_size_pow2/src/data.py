"""MNIST loading for the batch-size benchmark.

Unlike experiment 1 there is no pixel shuffle here: the dataset is fixed and the
*only* thing that changes between runs is the batch size. The datasets are built
once (``get_datasets``) and reused, so we never re-download or re-decode MNIST
when we move on to the next batch size.
"""

from __future__ import annotations

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# MNIST channel statistics (standard values).
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# Fixed batch size for evaluation. We only study the *training* batch size, so
# the test loader is kept constant and large for speed.
EVAL_BATCH_SIZE = 512


def get_datasets(data_dir: str = "data") -> tuple[Dataset, Dataset]:
    """Download/load the MNIST train and test datasets once."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    return train_ds, test_ds


def make_loaders(
    train_ds: Dataset,
    test_ds: Dataset,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Build ``(train_loader, test_loader)`` for one training batch size.

    ``drop_last=True`` on the training loader is important for a *fair* timing
    comparison: it guarantees every step processes exactly ``batch_size``
    samples, so no batch size is penalised (or helped) by a ragged final batch.
    """
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader
