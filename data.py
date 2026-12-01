
import numpy as np
import urllib.request
import struct
import gzip
from pathlib import Path

# Dataset folder
DATA_DIR = Path("data/MNIST/raw")

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def download_mnist():
    """Download and extract the four MNIST files."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    files = [
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte"
    ]

    for filename in files:
        path = DATA_DIR / filename

        if path.exists():
            print(f"Already downloaded: {filename}")
            continue

        url = BASE_URL + filename + ".gz"
        compressed_path = DATA_DIR / (filename + ".gz")

        print(f"Downloading: {filename}.gz")

        try:
            urllib.request.urlretrieve(url, compressed_path)

            print(f"Extracting: {filename}")

            with gzip.open(compressed_path, "rb") as source:
                with open(path, "wb") as destination:
                    destination.write(source.read())

            compressed_path.unlink()

        except Exception as error:
            raise RuntimeError(
                f"Could not download or extract: {filename}\n"
                f"URL: {url}"
            ) from error

    print("MNIST download completed!")


def load_images(filename):
    """Read MNIST images from an IDX file."""

    path = DATA_DIR / filename

    with open(path, "rb") as file:
        magic, count, rows, cols = struct.unpack(
            ">IIII", file.read(16)
        )

        if magic != 2051:
            raise ValueError("Invalid image IDX file")

        images = np.frombuffer(
            file.read(),
            dtype=np.uint8
        )

    return images.reshape(count, rows, cols).copy()


def load_labels(filename):
    """Read MNIST labels from an IDX file."""

    path = DATA_DIR / filename

    with open(path, "rb") as file:
        magic, count = struct.unpack(
            ">II", file.read(8)
        )

        if magic != 2049:
            raise ValueError("Invalid label IDX file")

        labels = np.frombuffer(
            file.read(),
            dtype=np.uint8
        ).copy()

    if len(labels) != count:
        raise ValueError("Invalid number of labels")

    return labels


def load_mnist():
    """Download and load the complete MNIST dataset."""

    download_mnist()

    print("\nLoading dataset...")

    X_train = load_images("train-images-idx3-ubyte")
    y_train = load_labels("train-labels-idx1-ubyte")

    X_test = load_images("t10k-images-idx3-ubyte")
    y_test = load_labels("t10k-labels-idx1-ubyte")

    if len(X_train) != len(y_train):
        raise ValueError("Training data size mismatch")

    if len(X_test) != len(y_test):
        raise ValueError("Testing data size mismatch")

    print("\nDataset loaded successfully!")
    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":

    X_train, y_train, X_test, y_test = load_mnist()

    print("\nFirst image label:", y_train[0])
    print("First image shape:", X_train[0].shape)
