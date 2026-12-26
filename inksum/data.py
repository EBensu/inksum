"""MNIST (downloaded once, checksum verified) plus the synthetic symbols."""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

from . import CLASSES, glyphs

ROOT = Path(__file__).resolve().parent.parent / "data"
MIRROR = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def _read(name):
    path = ROOT / name
    if not path.exists():
        ROOT.mkdir(exist_ok=True)
        print("downloading", name)
        path.write_bytes(urllib.request.urlopen(MIRROR + name, timeout=60).read())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        path.unlink()
        raise ValueError(f"{name}: checksum mismatch, file removed; run again")
    raw = gzip.decompress(raw)
    if "labels" in name:
        return np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255


def mnist(split):
    p = "train" if split == "train" else "t10k"
    return _read(f"{p}-images-idx3-ubyte.gz"), _read(f"{p}-labels-idx1-ubyte.gz")


def _synthetic(n_symbol, n_digit, seed):
    X, y = [], []
    for k, c in enumerate(CLASSES):
        n = n_symbol if k >= 10 else n_digit if c in "17" else 0
        if n:
            X.append(glyphs.make(c, n, seed + k))
            y.append(np.full(n, k))
    return np.vstack(X), np.concatenate(y)


def load(seed=0):
    """Returns {'train','val','test'}. Validation comes out of the training split;
    the test split is touched only for the final report."""
    X, y = mnist("train")
    order = np.random.default_rng(seed).permutation(len(X))
    val, tr = order[:5000], order[5000:]
    A, a = _synthetic(6000, 2000, 1000)
    B, b = _synthetic(500, 200, 2000)
    C, c = _synthetic(1000, 500, 3000)
    T, t = mnist("test")
    return {"train": (np.vstack([X[tr], A]), np.concatenate([y[tr], a])),
            "val": (np.vstack([X[val], B]), np.concatenate([y[val], b])),
            "test": (np.vstack([T, C]), np.concatenate([t, c])),
            "n_mnist_test": len(T)}
