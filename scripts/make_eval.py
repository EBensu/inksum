"""Build data/eval.bin and data/eval.json for scripts/evaluate.js, from test digits only.

* 2000 written expressions: MNIST *test* digits and fresh synthetic symbols pasted on one line
* the MNIST test split, plus the same digits as written by "unusual writers" (a fixed strong
  slant and rotation per writer) for the learning experiment
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inksum import CLASSES, data, glyphs  # noqa: E402

rng = np.random.default_rng(99)
X, y = data.mnist("test")
X8 = (X * 255).astype(np.uint8)
by = [np.where(y == k)[0] for k in range(10)]


def expression():
    num = lambda: str(rng.integers(1, 10 ** rng.integers(1, 3)))
    op = lambda: str(rng.choice(list("+-*/")))
    k = rng.integers(0, 4)
    if k == 0:
        return num() + op() + num()
    if k == 1:
        return num() + op() + num() + op() + num()
    if k == 2:
        return num() + op() + "(" + num() + op() + num() + ")"
    return "(" + num() + op() + num() + ")" + op() + num()


def ink(im):
    ys, xs = np.where(im > 25)
    return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def render(text):
    H, parts = 110, []
    for c in text:
        if c.isdigit():
            im = Image.fromarray(X8[rng.choice(by[int(c)])].reshape(28, 28)).resize((90, 90), Image.BICUBIC)
            g = ink(np.asarray(im))
        else:
            g = ink((glyphs.draw(c, rng) * 255).astype(np.uint8))
        g = g[:H]
        gap = np.zeros((H, int(rng.integers(8, 22))), np.uint8)
        col = np.zeros((H, g.shape[1]), np.uint8)
        mid = (H - g.shape[0]) // 2
        top = int(np.clip(mid + rng.integers(-6, 7), 0, H - g.shape[0]))
        col[top:top + g.shape[0]] = g
        parts += [gap, col]
    return np.hstack(parts + [np.zeros((H, 10), np.uint8)])


def writer(deg, shear):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    m = (c, s + shear, 13.5 - 13.5 * (c + s + shear), -s, c, 13.5 - 13.5 * (c - s))
    return np.stack([np.asarray(Image.fromarray(v.reshape(28, 28)).transform((28, 28), Image.AFFINE, m, Image.BILINEAR))
                     for v in X8[:3000]])


blob, meta, pos = [], {"expressions": [], "writers": []}, 0


def put(arr):
    global pos
    raw = np.ascontiguousarray(arr, np.uint8).tobytes()
    blob.append(raw)
    pos += len(raw)
    return pos - len(raw)


for _ in range(2000):
    t = expression()
    im = render(t)
    meta["expressions"].append({"text": t, "w": im.shape[1], "h": im.shape[0], "at": put(im)})
meta["mnist"] = {"at": put(X8), "y": y.tolist()}
for deg, shear in [(28, .25), (-28, -.25), (22, .45), (-22, -.45), (35, 0), (-35, 0)]:
    meta["writers"].append({"rotate": deg, "shear": shear, "at": put(writer(deg, shear))})
(ROOT / "data/eval.bin").write_bytes(b"".join(blob))
(ROOT / "data/eval.json").write_text(json.dumps(meta))
print(f"{pos / 1e6:.1f} MB")
