# Inksum

**Write arithmetic by hand. A neural network built from scratch reads it, solves it, and learns your handwriting.**

[![tests](https://github.com/EBensu/inksum/actions/workflows/tests.yml/badge.svg)](https://github.com/EBensu/inksum/actions/workflows/tests.yml)

[Türkçe](README.tr.md) · [Try it in your browser](https://ebensu.github.io/inksum/) · [The maths](docs/MATH.md)

![Writing 12×(3+4) by hand; the network marks each symbol in red and answers 84](assets/demo.gif)

No PyTorch or TensorFlow in the training code, and no server behind the page. The layers, the backpropagation and the Adam optimiser are written in NumPy; the page runs the same network, forwards *and* backwards, in about 320 lines of plain JavaScript.

## What it does

- Finds the symbols in a drawing and reads `0–9 + − × ÷ ( )`.
- Uses the rules of arithmetic to settle doubtful symbols: a Viterbi search picks the most probable reading that is also a valid expression.
- Computes with exact fractions, so `1÷3+1÷6` is exactly `1/2` before it is displayed.
- Shows its reasoning: which pixels argued for the decision, and how both hidden layers responded.
- Learns from corrections inside the browser. Nothing you write leaves your device: the page's Content Security Policy blocks requests to any other server.

## Results

Every number comes from data the network never saw in training. The second table runs the page's own JavaScript with its 8-bit weights.

| Single symbols | Accuracy |
|---|---|
| MNIST test split, 10,000 digits | 98.70% |
| Generated symbols, 7,000 (same generator as training, so an easy test) | 99.99% |

| 2,000 written expressions, every symbol must be right | Read correctly |
|---|---|
| No augmentation, no grammar | 85.0% |
| No augmentation, with grammar | 87.4% |
| Augmentation, no grammar | 92.2% |
| **Augmentation and grammar** | **93.2%** |

The expressions are assembled from MNIST test digits and freshly generated operators. In the final model the grammar repaired 21 wrong readings and spoiled none. Of the remaining errors, a large part comes before the network: in 2.5% of expressions the symbols were not separated correctly. The most common confusion is a slanted `1` read as `(`.

**Does it really learn your handwriting?** Six simulated writers with a strong, unusual slant corrected their first *k* mistakes. The error rate is measured on their *other* digits:

| Corrections | Error, this writer | Accuracy, standard digits |
|---|---|---|
| 0 | 13.9% | 99.34% |
| 1 | 14.4% | 99.32% |
| 3 | 15.0% | 99.14% |
| 5 | 14.1% | 99.14% |
| 10 | 11.9% | 99.03% |
| 20 | 10.0% | 99.06% |

So the first few corrections only teach that one shape and can even cost a little elsewhere. A general gain starts at around ten, for a small loss on standard digits. (Standard digits here are the second half of the MNIST test split.)

## How it is checked

- Backpropagation agrees with central differences to a relative error below 10⁻⁷, for the weights and for the input.
- After 50 Adam steps the weights match PyTorch's to within 10⁻⁹.
- Python and JavaScript turn the same drawing into the same 28×28 image.
- The JavaScript gradient is compared with a numerical derivative too.

## Run it

```bash
python -m http.server -d docs   # the app, at http://localhost:8000

pip install -r requirements-dev.txt
python -m pytest                # 28 tests
python scripts/train.py         # downloads MNIST; 6 minutes on 2 CPU cores
python scripts/export_web.py    # writes docs/model.js
python scripts/make_eval.py && node scripts/evaluate.js   # reproduces the tables
```

## Where things are

| Path | Contents |
|---|---|
| `inksum/layers.py`, `loss.py`, `optim.py`, `network.py` | the neural network |
| `inksum/images.py` | normalising and augmenting images |
| `inksum/glyphs.py` | generates operators, plus the flagged `1` and crossed `7` that MNIST barely has |
| `docs/core.js` | segmentation, network, grammar, exact arithmetic, learning |
| `docs/index.html`, `app.js` | the page |
| `docs/MATH.md` | every derivative, step by step |

The network is 784 → 384 → 128 → 16 with ReLU and dropout: 352,784 parameters.

## Limits

It reads a single line, cannot separate symbols that touch, and does not know fraction bars, powers or decimal points. Operators were learned from generated strokes, not from real people's writing, and the expressions in the test are assembled rather than written in one go. Real accuracy will depend on your hand.

## Data and licence

Digits: [MNIST](https://yann.lecun.com/exdb/mnist/) by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. The code is under the MIT licence; the digit images inside `docs/model.js` are not, see [DATA_LICENSE](DATA_LICENSE). The Andika and Playpen Sans fonts (OFL) are bundled in `docs/fonts`.
