"""The heart of the project: is the calculus right?"""
import numpy as np
import pytest

from inksum import Adam, Network, SoftmaxCrossEntropy


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    net = Network([7, 9, 6, 4], seed=seed, dtype=np.float64)
    return net, rng.normal(size=(5, 7)), rng.integers(0, 4, 5), SoftmaxCrossEntropy(0.1)


def _numeric(f, A, h=1e-6):
    G = np.zeros_like(A)
    for i in np.ndindex(A.shape):
        old = A[i]
        A[i] = old + h
        up = f()
        A[i] = old - h
        G[i] = (up - f()) / (2 * h)
        A[i] = old
    return G


@pytest.mark.parametrize("seed", range(5))
def test_backprop_matches_central_differences(seed):
    net, X, y, loss = _setup(seed)
    f = lambda: loss.forward(net.forward(X), y)
    f()
    gX = net.backward(loss.backward())
    exact = [g.copy() for _, g in net.params()] + [gX]
    for A, g in zip([p for p, _ in net.params()] + [X], exact):
        num = _numeric(f, A)
        err = np.linalg.norm(num - g) / max(1e-12, np.linalg.norm(num) + np.linalg.norm(g))
        assert err < 1e-7


def test_matches_pytorch_after_training_steps():
    torch = pytest.importorskip("torch")
    net, X, y, loss = _setup(3)
    P = [torch.tensor(p.copy(), requires_grad=True) for p, _ in net.params()]
    ours, theirs = Adam(net.params(), lr=0.01), torch.optim.Adam(P, lr=0.01)
    tx, ty = torch.tensor(X), torch.tensor(y)
    for _ in range(50):
        a = loss.forward(net.forward(X, train=True), y)
        net.backward(loss.backward())
        ours.step()
        z = tx
        for i in range(3):
            z = z @ P[2 * i] + P[2 * i + 1]
            z = torch.relu(z) if i < 2 else z
        b = torch.nn.functional.cross_entropy(z, ty, label_smoothing=0.1)
        theirs.zero_grad()
        b.backward()
        theirs.step()
        assert abs(a - b.item()) < 1e-10
    for (p, _), q in zip(net.params(), P):
        assert np.abs(p - q.detach().numpy()).max() < 1e-9


def test_can_memorise_a_small_batch():
    net, X, y, _ = _setup(1)
    loss, opt = SoftmaxCrossEntropy(), Adam(net.params(), lr=0.02)
    for _ in range(300):
        v = loss.forward(net.forward(X, train=True), y)
        net.backward(loss.backward())
        opt.step()
    assert v < 1e-2


def test_loss_survives_huge_logits():
    loss = SoftmaxCrossEntropy()
    v = loss.forward(np.array([[1e4, -1e4, 0.0]]), np.array([0]))
    assert np.isfinite(v) and np.isfinite(loss.backward()).all()
