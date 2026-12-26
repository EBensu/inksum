"""Synthetic pen strokes.

MNIST has digits only, so the six other symbols are drawn here with random size,
slant, curvature and pen width. The same generator also adds two digit styles that
MNIST barely contains but that are common in Turkey and most of Europe:
a 1 with a flag, and a 7 with a crossbar.
"""
import numpy as np
from PIL import Image, ImageDraw

from .images import normalise

SIZE = 128


def _curve(p, q, bend, n=14):
    """Quadratic Bezier from p to q whose midpoint is pushed sideways by `bend`."""
    p, q = np.array(p, float), np.array(q, float)
    d = q - p
    c = (p + q) / 2 + 2 * bend * np.array([-d[1], d[0]])
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p + 2 * t * (1 - t) * c + t ** 2 * q


def strokes(symbol, r):
    """List of polylines in a unit box. `r` is a numpy Generator."""
    j = lambda s=0.05: r.normal(0, s)
    b = lambda s=0.03: r.normal(0, s)
    if symbol == "-":
        return [_curve((0.1, 0.5 + j(.06)), (0.9, 0.5 + j(.06)), b(.035))]
    if symbol == "+":
        cx, cy = 0.5 + j(.07), 0.5 + j(.07)
        up, dn, lf, rt = r.uniform(0.27, 0.48, 4)
        return [_curve((cx - lf, cy + j(.04)), (cx + rt, cy + j(.04)), b()),
                _curve((cx + j(.04), cy - up), (cx + j(.04), cy + dn), b())]
    if symbol == "*":
        w, h = r.uniform(0.26, 0.45, 2)
        return [_curve((.5 - w + j(), .5 - h + j()), (.5 + w + j(), .5 + h + j()), b(.05)),
                _curve((.5 + w + j(), .5 - h + j()), (.5 - w + j(), .5 + h + j()), b(.05))]
    if symbol == "/":
        gap, x = r.uniform(0.2, 0.42), 0.5 + j(.05)
        dot = lambda y: _curve((x + j(.03), y), (x + j(.03), y + abs(j(.02))), 0)
        return [_curve((.08, .5 + j(.05)), (.92, .5 + j(.05)), b()), dot(.5 - gap), dot(.5 + gap)]
    if symbol in "()":
        s = 1 if symbol == "(" else -1
        lean, bend = j(.05), r.uniform(0.1, 0.3)
        return [_curve((.5 + lean, .03), (.5 - lean, .97), s * bend, 24)]
    if symbol == "1":
        x, lean = 0.55, r.uniform(-.02, .14)
        top, foot = (x + lean, .05), (x - lean / 2, .95)
        out = [_curve((x + lean - r.uniform(.14, .32), r.uniform(.2, .42)), top, b()),
               _curve(top, foot, b(.015))]
        if r.random() < .25:
            out.append(_curve((foot[0] - .22, .95), (foot[0] + .22, .95 + j(.02)), 0))
        return out
    if symbol == "7":
        w, foot = r.uniform(.24, .36), r.uniform(.3, .5)
        corner = (.5 + w, .06 + j(.03))
        y = r.uniform(.42, .6)
        t = (y - .06) / .89
        mid = corner[0] + (foot - corner[0]) * t
        arm = r.uniform(.13, .24)
        return [_curve((.5 - w, .08 + j(.03)), corner, b()), _curve(corner, (foot, .95), b(.04)),
                _curve((mid - arm, y + j(.03)), (mid + arm, y + j(.03)), b())]
    raise ValueError(symbol)


def draw(symbol, r):
    """Raster of one symbol, ink = 1."""
    im = Image.new("L", (SIZE, SIZE))
    d = ImageDraw.Draw(im)
    size, pen = r.uniform(60, 98), r.uniform(5, 13)
    if symbol == "-":
        size = r.uniform(34, 90)
    a, k = np.deg2rad(r.normal(0, 5)), r.normal(0, .07)
    aspect = r.uniform(.82, 1.2)
    M = np.array([[np.cos(a) * aspect, -np.sin(a) + k], [np.sin(a), np.cos(a)]]) * size
    for line in strokes(symbol, r):
        p = (line - .5) @ M.T + SIZE / 2
        d.line([tuple(q) for q in p], fill=255, width=int(round(pen)), joint="curve")
        for x, y in p:
            d.ellipse((x - pen / 2, y - pen / 2, x + pen / 2, y + pen / 2), fill=255)
    return np.asarray(im, np.float32) / 255


def make(symbol, n, seed):
    r = np.random.default_rng(seed)
    return np.stack([normalise(draw(symbol, r)).ravel() for _ in range(n)])
