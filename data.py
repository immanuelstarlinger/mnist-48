"""Load the original Keras MNIST archive and check its contents."""

from pathlib import Path
from urllib.request import urlopen
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DIGEST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def mnist(path=None, train=False):
    key = "train" if train else "test"
    path = Path(path or ROOT / "mnist.npz")
    if not path.exists():
        print(f"Downloading MNIST to {path}", flush=True)
        with urlopen(URL, timeout=90) as r:
            buf = r.read()
        if hashlib.sha256(buf).hexdigest() != DIGEST:
            raise ValueError("Unexpected download. No file was written.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original Keras MNIST archive")
    with np.load(path, allow_pickle=False) as d:
        return d["x_" + key], d["y_" + key]
