"""Replay the chosen fitting path using the MNIST training split only."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import tempfile, subprocess, hashlib, argparse
from data import mnist, ROOT
from scipy.special import softmax
import ctypes
from ctypes import c_int, c_void_p, c_float
import numpy as np


def normed(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True) * 4


def center(w):
    return w - w.mean(axis=1, keepdims=True)


class Anneal:
    """Gibbs sweeps on a quadratic approximation to the loss."""

    def __init__(self, H, b, C):
        d, m = b.shape
        self.H = np.ascontiguousarray(H.reshape(d * m, d * m), "f")
        self.b = np.ascontiguousarray(b, "f")
        self.table = np.ascontiguousarray(
            np.r_[C.ravel(), np.zeros(10), C.T.ravel()], "f"
        )
        self.C = C
        diag = H.reshape(d, 10, d, 10)[np.arange(d), :, np.arange(d)]
        self.diag = diag
        self.selfcost = np.ascontiguousarray(
            np.einsum("icd,jc,jd->ij", diag, C, C) * 0.5, "f"
        )
        self.scale = np.mean(self.selfcost)

    def run(self, seed, init=None, epochs=500, start=0.09, end=0.002, fixed=0):
        if init is None:
            init = np.random.default_rng(seed).integers(len(self.C), size=len(self.b))
        codes = np.array(init, dtype="i")
        lib.anneal(
            len(codes),
            len(self.C),
            seed,
            epochs,
            start * self.scale,
            end * self.scale,
            fixed,
            *[
                x.ctypes.data
                for x in (self.H, self.table, self.selfcost, self.b, codes)
            ],
        )
        return codes


def hessian(x, p, uniform=0.1, reg=0.0):
    """Assemble per-class softmax curvature with uniform damping."""
    d = x.shape[1]
    eps = uniform
    H = np.zeros((10, 10, d, d))
    G = x.T @ x
    for i in range(10):
        for j in range(i + 1):
            factors = p[:, i] * p[:, j]
            if i == j:
                factors = p[:, i] - factors
            else:
                factors = -factors
            H[i, j] = H[j, i] = (
                x.T @ (x * factors[:, None]) + ((i == j) - 0.1) * eps * 0.03 * G
            )
    H = H.transpose(2, 0, 3, 1).reshape(10 * d, 10 * d)
    return H + np.eye(d * 10) * reg


def table():
    return np.array(
        [
            [-((i**p + 2**63) % 2**64 - 2**63) / 2**63 for p in range(11, 21)]
            for i in range(32, 127)
        ]
    )


def metrics(idx):
    a = x @ B[idx]
    ok = a[np.arange(len(x)), labels]
    a[np.arange(len(x)), labels] = -1e8
    gap = ok - a.max(1)
    return [
        int((gap[:50000] > 0).sum()),
        int((gap[50000:] > 0).sum()),
        round(float(np.clip(0.5 + gap, 0, 1).sum()), 2),
        round(float(np.clip(0.5 + gap / 2, 0, 1).sum()), 2),
        round(float(np.log(1 + np.exp(-gap / 0.29)).sum()), 1),
    ]


def evolve(idx, seed, iters=100, n=60000):
    rng = np.random.default_rng(seed)
    z = x[:n]
    y = labels[:n]
    Y = np.eye(10)[y]

    def score(ix):
        a, b, s, t, L = metrics(ix)
        return [a + b, s, t, -0.1 * L]

    scores = {tuple(idx): score(idx)}
    weights = np.array([0.48, 0.3, 0.16, 0.06])
    for it in range(iters):
        vec = rng.dirichlet(weights * 3.5)
        a = np.array(
            max(scores, key=lambda k: np.dot(scores[k], vec) + rng.gumbel(0, 6))
        )
        w = C[a]
        sub = rng.choice(n, 5500, False)
        q = z[sub]
        temp = rng.uniform(0.14, 0.46)
        p = softmax(q @ w / temp, axis=1)
        loss = -np.log(p[np.arange(len(sub)), y[sub]].clip(1e-14))
        scaling = (loss + rng.uniform(0.012, 0.14)) ** (-rng.uniform(0.13, 0.85))
        grad = q.T @ ((p - Y[sub]) * scaling[:, None]) * temp
        H = hessian(q * np.sqrt(scaling[:, None]), p, rng.uniform(0.01, 0.22))
        strength = rng.uniform(0.51, 1.35)
        solver = Anneal(H, grad / strength - (H @ w.ravel()).reshape(w.shape), C)
        for j in range(8):
            testa = solver.run(
                int(rng.integers(10**7)),
                a,
                epochs=int(rng.integers(18, 80)),
                start=rng.uniform(0.015, 0.178),
                end=rng.uniform(0.0003, 0.012),
            )
            key = tuple(testa)
            if key not in scores:
                scores[key] = score(testa)
        if it % 20 == 19:
            best = max(scores, key=lambda k: np.dot(scores[k], weights))
            yield it, np.array(best), scores[best], len(scores)


def main():
    global lib, x, labels, B, C
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--dataset", type=Path)
    args.add_argument("--output", type=Path, help="Optional new .lm file")
    args = args.parse_args()
    images, y = mnist(args.dataset, train=True)
    labels = y.astype("i")
    B = table()
    C = center(B)
    orig = (
        np.array(list((ROOT / "upstream" / "printable.lm").read_bytes()[1:]), int) - 32
    )
    with tempfile.TemporaryDirectory() as work:
        folder = ROOT / "training"
        loader = Path(work) / "features.so"
        binary = Path(work) / "search.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                folder / "extract.c",
                "-lm",
                "-o",
                loader,
            ],
            check=True,
        )
        subprocess.run(
            [
                "g++",
                "-Ofast",
                "-march=native",
                "-std=c++17",
                "-shared",
                "-fPIC",
                folder / "jump.cpp",
                folder / "ramp.cpp",
                "-o",
                binary,
            ],
            check=True,
        )
        extract = ctypes.CDLL(str(loader))
        extract.fea.argtypes = [c_void_p, c_void_p, c_int]
        extract.fea.restype = None
        vectors = np.empty((len(images), 47), "f")
        images = np.ascontiguousarray(images, dtype="u1")
        extract.fea(images.ctypes.data, vectors.ctypes.data, len(images))
        x = normed(vectors.astype(float))
        lib = ctypes.CDLL(str(binary))
        lib.anneal.restype = c_float
        lib.anneal.argtypes = [c_int] * 4 + [c_float] * 2 + [c_int] + [c_void_p] * 5
        lib.improve.restype = c_int
        lib.improve.argtypes = [c_int] * 4 + [c_float] * 3 + [c_void_p] * 5
        # The first stage scans a 250-slot table. Its unused slots repeat the
        # first allowed coefficient row. The surviving eighth sweep uses 0..94.
        rng = np.random.default_rng(3)
        history = np.zeros((8, 47), "i")
        inputs = [
            np.ascontiguousarray(x[:50000].T, "f"),
            np.ascontiguousarray(labels[:50000], "i"),
            np.ascontiguousarray(np.concatenate([B, np.tile(B[:1], (155, 1))]), "f"),
            orig.astype("i"),
            history,
        ]
        lib.improve(
            50000,
            47,
            3,
            8,
            rng.uniform(1, 2.1),
            0.08,
            rng.uniform(1, 15),
            *[q.ctypes.data for q in inputs],
        )
        assert history[-1].max() < 95
        # Replay the winning seed up to the saved checkpoint at round 60.
        for k, chosen, scores, count in evolve(history[-1], 203, iters=60):
            print(
                "Round",
                k + 1,
                "distinct candidates so far",
                count,
                "training hits",
                scores[0],
                flush=True,
            )
        raw = b"M" + bytes(int(v + 32) for v in chosen)
        print("SHA-256", hashlib.sha256(raw).hexdigest())
        if args.output:
            with args.output.open("xb") as f:
                f.write(raw)
        if raw != (ROOT / "mnist48.lm").read_bytes():
            raise SystemExit(
                "Replay diverged. Check compiler, CPU, NumPy and SciPy versions."
            )
        print("All 48 bytes match.")


if __name__ == "__main__":
    main()
