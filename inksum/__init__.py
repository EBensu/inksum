"""Inksum: a neural network written from scratch that reads handwritten arithmetic."""
from .layers import Dense, Dropout, ReLU
from .loss import SoftmaxCrossEntropy, softmax
from .network import Network
from .optim import Adam, cosine

CLASSES = "0123456789+-*/()"
SHOWN = "0123456789+−×÷()"

__all__ = ["Dense", "ReLU", "Dropout", "Network", "SoftmaxCrossEntropy",
           "softmax", "Adam", "cosine", "CLASSES", "SHOWN"]
