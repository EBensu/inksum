"""A feed-forward network: a list of layers, run forwards and then backwards."""
import numpy as np

from .layers import Dense, Dropout, ReLU
from .loss import softmax


class Network:
    def __init__(self, sizes, dropout=0.0, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.sizes, self.layers = list(sizes), []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            self.layers.append(Dense(a, b, rng, dtype))
            if i < len(sizes) - 2:
                self.layers += [ReLU(), Dropout(dropout, rng)]

    def forward(self, X, train=False):
        for layer in self.layers:
            X = layer.forward(X, train)
        return X

    def backward(self, G):
        """Returns the gradient with respect to the input as well."""
        for layer in reversed(self.layers):
            G = layer.backward(G)
        return G

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def predict_proba(self, X, batch=2048):
        return np.vstack([softmax(self.forward(X[i:i + batch])) for i in range(0, len(X), batch)])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    @property
    def dense(self):
        return [layer for layer in self.layers if isinstance(layer, Dense)]

    def save(self, path):
        arrays = {}
        for i, d in enumerate(self.dense):
            arrays[f"W{i}"], arrays[f"b{i}"] = d.W, d.b
        np.savez_compressed(path, sizes=self.sizes, **arrays)

    @classmethod
    def load(cls, path):
        f = np.load(path)
        net = cls([int(s) for s in f["sizes"]])
        for i, d in enumerate(net.dense):
            d.W[...], d.b[...] = f[f"W{i}"], f[f"b{i}"]
        return net
