"""Verify λM programs with the original C interpreter. No test labels reach the interpreter."""

import argparse
import gzip
import hashlib
from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen
import numpy as np
from data import ROOT, mnist

UPSTREAM = ROOT / "upstream"
PROGRAMS = [
    (
        UPSTREAM / "printable.lm",
        "c50f16eeadc4df030700e36df933f43fe728f16a76f4ab6aaa279537e8d7463b",
    ),
    (
        ROOT / "mnist48.lm",
        "226263046170134d3492cf8031d66962150f6fa78a6edcff74f81bd41e3ce6b2",
    ),
]
CASES = {
    "MNIST test": (
        9535,
        9594,
        "3714a5aa9ae358e4fb6a55e8f9d615239de571f51a2eb9348e20fdc6ad3808da",
    ),
    "MNIST train": (
        57136,
        57286,
        "ff44df95ddec3d55322e2f4224ce5b460c3c62c05c0fec8a4ea51441a8419ff3",
    ),
    "Shifted": (
        38141,
        38371,
        "46c822a275aa85aae8985f7ef51807aac8e3d36772d9134a6329353619799afe",
    ),
    "QMNIST extra": (
        47629,
        47736,
        "bd11e87ddbf9e64ecb556e402fc2698803b1b1d8f4f5832532f8bf7eb656056e",
    ),
}


def qmnist(folder):
    def fetch(suffix, digest, offset, dtype):
        file = "qmnist-test-" + suffix + ".gz"
        p = folder / file
        if p.exists():
            blob = p.read_bytes()
        else:
            url = (
                "https://raw.githubusercontent.com/facebookresearch/qmnist/master/"
                + file
            )
            with urlopen(url, timeout=120) as conn:
                blob = conn.read()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("Unexpected checksum for " + file)
        if not p.exists():
            folder.mkdir(parents=True, exist_ok=True)
            p.write_bytes(blob)
        return np.frombuffer(gzip.decompress(blob), dtype=dtype, offset=offset)

    x = fetch(
        "images-idx3-ubyte",
        "43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375",
        16,
        "u1",
    )
    y = fetch(
        "labels-idx2-int",
        "9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06",
        12,
        ">i4",
    )
    # The first ten thousand positions correspond to the standard MNIST test digits.
    return x.reshape(60000, 28, 28)[10000:], y.reshape(60000, 8)[10000:, 0]


def check(exe, title, images, labels):
    ref = CASES[title]
    runs = []
    for i, (path, digest) in enumerate(PROGRAMS):
        output = subprocess.check_output([exe, "--batch", path], input=images.tobytes())
        pred = np.fromstring(output, dtype=int, sep=" ")
        if pred.shape != labels.shape or not np.all((0 <= pred) & (pred <= 9)):
            raise ValueError("Invalid prediction stream")
        correct = pred == labels
        runs.append(correct)
        print(
            f"{title:15} {path.name:13} {correct.sum():,} / {len(pred):,}   {correct.mean():.4%}",
            flush=True,
        )
        if correct.sum() != ref[i]:
            raise SystemExit("Count differs from reference")
        if i and hashlib.sha256(pred.astype("u1").tobytes()).hexdigest() != ref[2]:
            raise SystemExit("Prediction digest differs from reference")
    print(
        "Fixed",
        int((~runs[0] & runs[1]).sum()),
        "lost",
        int((runs[0] & ~runs[1]).sum()),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, help="Local copy of the Keras mnist.npz archive"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also score training images, shifted digits and the separate QMNIST subset",
    )
    parser.add_argument(
        "--q-dir", type=Path, default=ROOT / "data", help="QMNIST cache directory"
    )
    args = parser.parse_args()
    for path, digest in PROGRAMS:
        raw = path.read_bytes()
        if len(raw) != 48 or hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit("Unexpected file " + str(path))
        print(path.name, len(raw), "bytes", digest, flush=True)
    src = UPSTREAM / "lambda-m.c"
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != "8660edd90c7607cab5e1f1699c2042feb48e1fa8a09e0cbee9a19144a5efd8d8"
    ):
        raise ValueError("Unexpected λM source")
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "lambda-m"
        subprocess.run(
            ["cc", "-std=c11", "-Os", "-ffp-contract=off", src, "-lm", "-o", exe],
            check=True,
        )
        x, y = mnist(args.dataset)
        check(exe, "MNIST test", x, y)
        if args.all:
            check(exe, "MNIST train", *mnist(args.dataset, train=True))
            pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
            shifted = np.concatenate(
                [
                    pad[:, 1 - dy : 29 - dy, 1 - dx : 29 - dx]
                    for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]
                ]
            )
            check(exe, "Shifted", shifted, np.tile(y, 4))
            check(exe, "QMNIST extra", *qmnist(args.q_dir))
    print("Reference checks passed.")


if __name__ == "__main__":
    main()
