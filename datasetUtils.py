import os

import streamlit as st
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10


@st.cache_resource(show_spinner=False)
def loadCifar10TestLoader(datasetsRoot, batchSize=64, numWorkers=8):
    if not isinstance(datasetsRoot, str) or not datasetsRoot.strip():
        raise ValueError("A valid datasets directory path is required")

    cifar10Root = os.path.join(datasetsRoot, "cifar10")
    os.makedirs(cifar10Root, exist_ok=True)

    transform = transforms.ToTensor()
    try:
        cifar10TestDataset = CIFAR10(
            root=cifar10Root,
            train=False,
            download=True,
            transform=transform,
        )
    except Exception as error:
        raise RuntimeError(
            "Failed to download or load the CIFAR-10 test dataset. Check your internet connection and try again."
        ) from error

    expectedTestBatch = os.path.join(cifar10Root, "cifar-10-batches-py", "test_batch")
    if not os.path.isfile(expectedTestBatch):
        raise FileNotFoundError(
            "CIFAR-10 files are missing from the dataset directory. Delete data/datasets/cifar10 and reload the dataset."
        )

    if len(cifar10TestDataset) == 0:
        raise ValueError("CIFAR-10 test dataset loaded but contains no images")

    if not isinstance(numWorkers, int) or numWorkers < 0:
        raise ValueError("numWorkers must be a non-negative integer")

    try:
        cifar10TestLoader = DataLoader(
            cifar10TestDataset,
            batch_size=batchSize,
            num_workers=numWorkers,
            shuffle=False,
        )
    except Exception as error:
        raise RuntimeError("Failed to create a DataLoader for CIFAR-10") from error

    return cifar10TestDataset, cifar10TestLoader
