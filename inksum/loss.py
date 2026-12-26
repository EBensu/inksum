"""Softmax and cross-entropy, taken together because their joint derivative is simple."""
import numpy as np


def softmax(Z):
    # Subtracting the row maximum changes nothing mathematically and prevents overflow.
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


class SoftmaxCrossEntropy:
    """L = -(1/n) sum_i sum_k t_ik log p_ik,  with dL/dZ = (P - T) / n"""

    def __init__(self, smoothing=0.0):
        self.smoothing = smoothing

    def forward(self, Z, y):
        n, k = Z.shape
        shifted = Z - Z.max(axis=1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        T = np.full_like(Z, self.smoothing / k)
        T[np.arange(n), y] += 1 - self.smoothing
        self.G = (np.exp(logp) - T) / n
        return float(-(T * logp).sum() / n)

    def backward(self):
        return self.G
