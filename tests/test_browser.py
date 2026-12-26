"""The page runs JavaScript, training runs Python. These tests hold the two together."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from inksum import CLASSES, Network, glyphs
from inksum.images import normalise

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")


def node(code, data=None):
    head = "const K=require('./docs/core.js');const D=JSON.parse(require('fs').readFileSync(0));"
    out = subprocess.run(["node", "-e", head + code], cwd=ROOT, input=json.dumps(data), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_normalise_is_identical():
    rng = np.random.default_rng(0)
    imgs = [glyphs.draw(c, rng) for c in CLASSES if c in "17+-*/()"]
    js = node("console.log(JSON.stringify(D.map(i=>[...K.normalise(i.flat(),128,128)])))", [i.tolist() for i in imgs])
    assert np.abs(np.array(js) - [normalise(i).ravel() for i in imgs]).max() < 1e-5


def test_8bit_network_agrees_with_the_trained_one():
    rng = np.random.default_rng(1)
    X = np.stack([normalise(glyphs.draw(c, rng)).ravel() for c in "17+-*/()" * 5])
    js = node("const n=K.load(require('./docs/model.js'));console.log(JSON.stringify(D.map(x=>K.softmax(K.forward(n,x).at(-1)))))", X.tolist())
    assert np.abs(np.array(js) - Network.load(ROOT / "assets/model.npz").predict_proba(X)).max() < 0.05


def test_js_backward_matches_numeric_derivative():
    err = node("""
      const n=K.load(require('./docs/model.js')), x=Float32Array.from(D), y=8
      const L=v=>-Math.log(K.softmax(K.forward(n,v).at(-1))[y])
      const a=K.forward(n,x), g=Float32Array.from(K.softmax(a.at(-1))); g[y]-=1
      const d=K.backward(n,a,g); let num=0,den=0
      for(let i=0;i<784;i+=13){const p=x.slice(),q=x.slice();p[i]+=2e-3;q[i]-=2e-3
        const e=(L(p)-L(q))/4e-3;num+=(e-d[i])**2;den+=e*e}
      console.log(Math.sqrt(num/den))""", normalise(glyphs.draw("7", np.random.default_rng(2))).ravel().tolist())
    assert err < 0.05   # float32 and ReLU kinks


@pytest.mark.parametrize("text,value", [
    ("12*(3+4)", "84/1"), ("7/2+5", "17/2"), ("-3+1", "-2/1"), ("2(3+4)", "14/1"), ("1/3+1/6", "1/2"),
    ("8/4/2", "1/1"), ("10-4-3", "3/1"), ("(1+2)(3-5)", "-6/1"), ("2*(-3)", "-6/1")])
def test_exact_arithmetic(text, value):
    assert node("const v=K.evaluate(D);console.log(JSON.stringify(v.n+'/'+v.d))", text) == value


@pytest.mark.parametrize("text", ["1/0", "3/(2-2)", "2+", "(1", "()", "+3"])
def test_refuses_nonsense(text):
    assert node("let e=0;try{K.evaluate(D)}catch{e=1}console.log(e)", text) == 1


def test_grammar_overrules_a_near_tie():
    # "(" is slightly less likely than "1", yet the later ")" needs it.
    def p(**k):
        v = np.full(16, 1e-6)
        for c, q in k.items():
            v[CLASSES.index({"open": "(", "close": ")", "plus": "+"}.get(c, c[1:]))] = q
        return v.tolist()
    r = node("console.log(JSON.stringify(K.decode(D)))", [p(d1=.55, open=.45), p(d2=.99), p(plus=.99), p(d3=.99), p(close=.97)])
    assert r["valid"] and "".join(CLASSES[c] for c in r["path"]) == "(2+3)" and r["corrected"][0]


def test_a_correction_is_learned():
    x = normalise(glyphs.draw("7", np.random.default_rng(5))).ravel().tolist()
    before, after = node("const n=K.load(require('./docs/model.js')),c=K.teach(n,Float32Array.from(D),2);console.log(JSON.stringify([c[0],c.at(-1)]))", x)
    assert before < 0.1 and after > 0.75
