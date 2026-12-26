"""Train the network, then report on the untouched test split.

    python scripts/train.py            # about 6 minutes on two CPU cores
    python scripts/train.py --epochs 2 # quick check
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inksum import CLASSES, Adam, Network, SoftmaxCrossEntropy, cosine, data  # noqa: E402
from inksum.images import augment  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--dropout", type=float, default=0.15)
p.add_argument("--hidden", type=int, nargs="+", default=[384, 128])
p.add_argument("--seed", type=int, default=7)
p.add_argument("--no-augment", action="store_true")
p.add_argument("--out", default="model")
a = p.parse_args()

d = data.load()
X, y = d["train"]
Xv, yv = d["val"]
print(f"train {len(X)}  val {len(Xv)}  test {len(d['test'][0])}")
rng = np.random.default_rng(a.seed)
net = Network([784, *a.hidden, len(CLASSES)], a.dropout, a.seed)
loss, opt = SoftmaxCrossEntropy(0.02), Adam(net.params(), a.lr, weight_decay=0.01)
steps, step, hist, t0 = len(X) // a.batch, 0, [], time.time()

for ep in range(a.epochs):
    order, total = rng.permutation(len(X)), 0.0
    for chunk in np.array_split(order, max(1, len(X) // 8192)):
        B = X[chunk] if a.no_augment else augment(X[chunk], rng)
        for i in range(0, len(chunk) - a.batch + 1, a.batch):
            opt.lr = cosine(step, steps * a.epochs, a.lr)
            total += loss.forward(net.forward(B[i:i + a.batch], train=True), y[chunk[i:i + a.batch]])
            net.backward(loss.backward())
            opt.step()
            step += 1
    acc = float((net.predict(Xv) == yv).mean())
    hist.append({"epoch": ep + 1, "loss": total / steps, "val_acc": acc})
    print(f"epoch {ep + 1:3d}  loss {total / steps:.4f}  val {acc:.4%}  {time.time() - t0:.0f}s", flush=True)

Xt, yt = d["test"]
n, pred = d["n_mnist_test"], net.predict(Xt)
conf = np.zeros((16, 16), int)
np.add.at(conf, (yt, pred), 1)
report = {"mnist_test_acc": float((pred[:n] == yt[:n]).mean()),
          "synthetic_test_acc": float((pred[n:] == yt[n:]).mean()),
          "parameters": int(sum(q.size for q, _ in net.params())),
          "seconds": round(time.time() - t0), "history": hist, "confusion": conf.tolist()}
(ROOT / "assets").mkdir(exist_ok=True)
net.save(ROOT / "assets" / f"{a.out}.npz")
(ROOT / "assets" / f"{a.out}.json").write_text(json.dumps(report))
print({k: v for k, v in report.items() if k not in ("history", "confusion")})
