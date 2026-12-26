"""Turning a drawing into the 28x28 image the network expects, and augmenting batches.

`normalise` is mirrored in docs/core.js; tests/test_browser.py checks that both agree.
"""
import numpy as np


def _area_matrix(n_out, n_in):
    """Row i averages the slice [i, i+1) * n_in/n_out of the input."""
    edge = np.arange(n_out + 1) * n_in / n_out
    lo, hi = edge[:-1, None], edge[1:, None]
    j = np.arange(n_in)[None]
    overlap = np.clip(np.minimum(hi, j + 1) - np.maximum(lo, j), 0, None)
    return overlap / (hi - lo)


def normalise(img):
    """Crop to the ink, fit into 20x20, centre by mass in 28x28 (as MNIST does)."""
    img = np.asarray(img, np.float64)
    ys, xs = np.where(img > 0.1)
    if len(ys) == 0:
        return np.zeros((28, 28), np.float32)
    c = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = c.shape
    s = 20 / max(h, w)
    nh, nw = max(1, int(h * s + 0.5)), max(1, int(w * s + 0.5))
    small = _area_matrix(nh, h) @ c @ _area_matrix(nw, w).T
    small /= small.max()
    m = small.sum()
    cy = (small.sum(axis=1) * (np.arange(nh) + 0.5)).sum() / m
    cx = (small.sum(axis=0) * (np.arange(nw) + 0.5)).sum() / m
    top = int(np.clip(np.floor(14 - cy + 0.5), 0, 28 - nh))
    left = int(np.clip(np.floor(14 - cx + 0.5), 0, 28 - nw))
    out = np.zeros((28, 28), np.float32)
    out[top:top + nh, left:left + nw] = small
    return out


def augment(X, rng, rotate=12, scale=0.12, shear=0.15, shift=1.5, thickness=0.35):
    """Random affine map per image (bilinear sampling), sometimes a thicker pen."""
    n = len(X)
    X = X.reshape(n, 28, 28)
    a = np.deg2rad(rng.uniform(-rotate, rotate, n))
    sx, sy = rng.uniform(1 - scale, 1 + scale, (2, n))
    k = rng.uniform(-shear, shear, n)
    tx, ty = rng.uniform(-shift, shift, (2, n))
    gy, gx = np.mgrid[0:28, 0:28].astype(np.float32) - 13.5
    ca, sa = np.cos(a), np.sin(a)
    m = [((ca / sx), (sa / sx + k)), ((-sa / sy), (ca / sy))]
    f = lambda v: v[:, None, None].astype(np.float32)
    u = f(m[0][0]) * gx + f(m[0][1]) * gy + f(13.5 + tx)
    v = f(m[1][0]) * gx + f(m[1][1]) * gy + f(13.5 + ty)
    P = np.pad(X, ((0, 0), (1, 1), (1, 1)))
    u, v = np.clip(u + 1, 0, 28.999), np.clip(v + 1, 0, 28.999)
    x0, y0 = u.astype(np.int32), v.astype(np.int32)
    fx, fy = u - x0, v - y0
    flat, base = P.ravel(), (np.arange(n) * 900)[:, None, None] + y0 * 30 + x0
    out = ((flat[base] * (1 - fx) + flat[base + 1] * fx) * (1 - fy)
           + (flat[base + 30] * (1 - fx) + flat[base + 31] * fx) * fy)
    thick = np.where(rng.random(n) < thickness)[0]
    if len(thick):
        t = out[thick]
        wide = t.copy()
        wide[:, :, 1:] = np.maximum(wide[:, :, 1:], t[:, :, :-1])
        wide[:, 1:] = np.maximum(wide[:, 1:], t[:, :-1])
        w = f(rng.uniform(0.3, 1, len(thick)))
        out[thick] = t * (1 - w) + wide * w
    return out.reshape(n, 784).astype(np.float32)
