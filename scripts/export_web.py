"""Write docs/model.js: 8-bit weights plus a few stored examples per class for in-browser learning."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inksum import Network, data  # noqa: E402

PER_CLASS = 14
source = sys.argv[1] if len(sys.argv) > 1 else ROOT / "assets/model.npz"
target = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/model.js"
net, layers = Network.load(source), []
for d in net.dense:
    scale = np.maximum(np.abs(d.W).max(axis=0) / 127, 1e-12)
    q = np.round(d.W / scale).astype(np.int8)
    layers.append({"in": d.W.shape[0], "out": d.W.shape[1], "W": base64.b64encode(q.tobytes()).decode(),
                   "scale": [float(f"{s:.6g}") for s in scale], "b": [float(f"{b:.6g}") for b in d.b]})
X, y = data.load()["train"]
rng = np.random.default_rng(0)
idx = np.concatenate([rng.choice(np.where(y == k)[0], PER_CLASS, replace=False) for k in range(16)])
replay = {"X": base64.b64encode(np.round(X[idx] * 255).astype(np.uint8).tobytes()).decode(), "y": y[idx].tolist()}
target.write_text("const INKSUM_MODEL = " + json.dumps({"layers": layers, "replay": replay}, separators=(",", ":"))
               + "\nif (typeof module !== 'undefined') module.exports = INKSUM_MODEL\n")
print(target, f"{target.stat().st_size / 1024:.0f} KB")
