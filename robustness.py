"""Optional check using a local copy of the Depshad MNIST-C mirror."""

import argparse
import hashlib
from pathlib import Path
import tempfile, subprocess
import numpy as np
from data import ROOT, mnist
from verify import PROGRAMS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "images", type=Path, help="Path to test_images_mnist_c.npy from the linked mirror"
)
parser.add_argument("--dataset", type=Path)
args = parser.parse_args()
with args.images.open("rb") as file:
    if (
        hashlib.file_digest(file, "sha256").hexdigest()
        != "66fc4c1e8ea127fbce8aa45edab1c208d914fb3bdd435da29647283176154ed1"
    ):
        raise ValueError("Unexpected image file")
x, y = mnist(args.dataset)
images = np.load(args.images, mmap_mode="r", allow_pickle=False)
# The mirror starts on digit 1 and has a blank at the very end.
# Align the ordered blocks to standard MNIST using their documented order.
aligned = np.roll(images.reshape(-1, 28, 28).astype("u1"), 1, axis=0).reshape(
    16, 10000, 28, 28
)
assert np.array_equal(aligned[2], x)
corrupt = np.delete(aligned, 2, axis=0).reshape(-1, 28, 28)
assert np.flatnonzero(~corrupt.any((1, 2))).tolist() == [0]
with tempfile.TemporaryDirectory() as work:
    exe = Path(work) / "lambda-m"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Os",
            "-ffp-contract=off",
            ROOT / "upstream/lambda-m.c",
            "-lm",
            "-o",
            exe,
        ],
        check=True,
    )
    for (path, _), expected in zip(PROGRAMS, [105869, 105701]):
        buf = subprocess.check_output(
            [exe, "--batch", path], input=corrupt[1:].tobytes()
        )
        p = np.fromstring(buf, sep=" ", dtype=int)
        correct = p == np.tile(y, 15)[1:]
        print(
            path.name,
            int(correct.sum()),
            "/",
            len(p),
            f"{correct.mean():.3%}",
            flush=True,
        )
        assert len(p) == 149999 and correct.sum() == expected
