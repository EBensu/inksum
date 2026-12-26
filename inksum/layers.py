"""Layers. Each one knows two things: its value, and its derivative.

Shapes: a batch is a matrix X of shape (n, d), one example per row.
`backward` receives dL/d(output) and returns dL/d(input); see docs/MATH.md.
"""
import numpy as np


class Dense:
    """Y = X W + b"""

    def __init__(self, n_in, n_out, rng, dtype=np.float32):
        # He initialisation: keeps the variance of activations steady under ReLU.
        self.W = (rng.standard_normal((n_in, n_out)) * np.sqrt(2 / n_in)).astype(dtype)
        self.b = np.zeros(n_out, dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, X, train=False):
        self.X = X
        return X @ self.W + self.b

    def backward(self, G):
        self.dW[...] = self.X.T @ G      # dL/dW = X^T G
        self.db[...] = G.sum(axis=0)     # dL/db = 1^T G
        return G @ self.W.T              # dL/dX = G W^T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    """y = max(0, x)"""

    def forward(self, X, train=False):
        self.on = X > 0
        return X * self.on

    def backward(self, G):
        return G * self.on

    def params(self):
        return []


class Dropout:
    """Zeroes each unit with probability p while training, and rescales the rest
    by 1/(1-p) so the expected activation is the same at test time."""

    def __init__(self, p, rng):
        self.p, self.rng, self.mask = p, rng, None

    def forward(self, X, train=False):
        if not train or self.p == 0:
            self.mask = None
            return X
        keep = 1 - self.p
        self.mask = (self.rng.random(X.shape, np.float32) < keep).astype(X.dtype) / X.dtype.type(keep)
        return X * self.mask

    def backward(self, G):
        return G if self.mask is None else G * self.mask

    def params(self):
        return []
