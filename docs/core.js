/* Inksum: everything between a drawing and an answer. No dependencies.
   Used by the page (window.Inksum) and by Node (scripts/evaluate.js, tests). */
(function (root) {
'use strict'

const CLASSES = '0123456789+-*/()'
const SHOWN = '0123456789+−×÷()'

/* ---------- model ---------- */

function bytes(b64) {
  if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(b64, 'base64'))
  return Uint8Array.from(atob(b64), c => c.charCodeAt(0))
}

/* Weights ship as 8-bit integers with one scale per output unit. */
function load(json) {
  const layers = json.layers.map(l => {
    const q = new Int8Array(bytes(l.W).buffer), W = new Float32Array(l.in * l.out)
    for (let i = 0; i < l.in; i++)
      for (let j = 0; j < l.out; j++) W[i * l.out + j] = q[i * l.out + j] * l.scale[j]
    return { in: l.in, out: l.out, W, b: Float32Array.from(l.b) }
  })
  const replay = json.replay
    ? { X: Float32Array.from(bytes(json.replay.X), v => v / 255), y: json.replay.y }
    : { X: new Float32Array(0), y: [] }
  return { layers, replay, taught: [], original: layers.map(l => ({ W: l.W.slice(), b: l.b.slice() })) }
}

function reset(net) {
  net.layers.forEach((l, i) => { l.W.set(net.original[i].W); l.b.set(net.original[i].b) })
  net.taught = []
}

/* ---------- forward and backward ---------- */

/* Returns the activation of every layer; the last entry holds the logits. */
function forward(net, x) {
  const acts = [x]
  net.layers.forEach((l, k) => {
    const a = acts[k], z = Float32Array.from(l.b), last = k === net.layers.length - 1
    for (let i = 0; i < l.in; i++) {
      const v = a[i]
      if (v === 0) continue
      const o = i * l.out
      for (let j = 0; j < l.out; j++) z[j] += v * l.W[o + j]
    }
    if (!last) for (let j = 0; j < l.out; j++) if (z[j] < 0) z[j] = 0
    acts.push(z)
  })
  return acts
}

function softmax(z) {
  const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0)
  return e.map(v => v / s)
}

/* Backpropagates g = dL/dz. Adds weight gradients to `grads` when given,
   and always returns the gradient with respect to the input pixels. */
function backward(net, acts, g, grads) {
  for (let k = net.layers.length - 1; k >= 0; k--) {
    const l = net.layers[k], a = acts[k], gx = new Float32Array(l.in)
    for (let i = 0; i < l.in; i++) {
      const o = i * l.out
      if (a[i] !== 0 || k === 0) {
        let s = 0
        for (let j = 0; j < l.out; j++) s += g[j] * l.W[o + j]
        gx[i] = s
        if (grads && a[i] !== 0) for (let j = 0; j < l.out; j++) grads[k].W[o + j] += a[i] * g[j]
      }
    }
    if (grads) for (let j = 0; j < l.out; j++) grads[k].b[j] += g[j]
    g = gx
  }
  return g
}

/* Which ink argues for class c? Pixel value times d(logit_c - mean logit)/d(pixel). */
function evidence(net, x, c) {
  const acts = forward(net, x), n = CLASSES.length
  const g = new Float32Array(n).fill(-1 / n)
  g[c] += 1
  return backward(net, acts, g).map((v, i) => v * x[i])
}

/* ---------- from pixels to symbols ---------- */

function areaMatrix(nOut, nIn) {
  const rows = []
  for (let i = 0; i < nOut; i++) {
    const lo = i * nIn / nOut, hi = (i + 1) * nIn / nOut, row = []
    for (let j = Math.floor(lo); j < Math.min(nIn, Math.ceil(hi)); j++) {
      const w = (Math.min(hi, j + 1) - Math.max(lo, j)) / (hi - lo)
      if (w > 0) row.push([j, w])
    }
    rows.push(row)
  }
  return rows
}

/* Mirrors inksum/images.py: crop, fit into 20x20, centre by mass in 28x28. */
function normalise(img, w, h) {
  let x0 = w, x1 = -1, y0 = h, y1 = -1
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (img[y * w + x] > 0.1) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
  }
  const out = new Float32Array(784)
  if (x1 < 0) return out
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1, s = 20 / Math.max(cw, ch)
  const nh = Math.max(1, Math.floor(ch * s + 0.5)), nw = Math.max(1, Math.floor(cw * s + 0.5))
  const R = areaMatrix(nh, ch), C = areaMatrix(nw, cw), small = new Float64Array(nh * nw)
  let max = 0, m = 0, my = 0, mx = 0
  for (let i = 0; i < nh; i++) for (let j = 0; j < nw; j++) {
    let v = 0
    for (const [y, a] of R[i]) for (const [x, b] of C[j]) v += a * b * img[(y0 + y) * w + x0 + x]
    small[i * nw + j] = v
    if (v > max) max = v
    m += v; my += v * (i + 0.5); mx += v * (j + 0.5)
  }
  const clip = (v, n) => Math.min(Math.max(v, 0), 28 - n)
  const top = clip(Math.floor(14 - my / m + 0.5), nh), left = clip(Math.floor(14 - mx / m + 0.5), nw)
  for (let i = 0; i < nh; i++) for (let j = 0; j < nw; j++) out[(top + i) * 28 + left + j] = small[i * nw + j] / max
  return out
}

/* Connected pieces of ink, then pieces stacked above each other (÷, a loose bar on a 5) are joined. */
function segment(img, w, h) {
  const seen = new Uint8Array(w * h), parts = []
  for (let s = 0; s < w * h; s++) {
    if (seen[s] || img[s] <= 0.1) continue
    const px = [s]
    let x0 = w, x1 = 0, y0 = h, y1 = 0
    seen[s] = 1
    for (let q = 0; q < px.length; q++) {
      const x = px[q] % w, y = (px[q] - x) / w
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
      for (let dy = -1; dy < 2; dy++) for (let dx = -1; dx < 2; dx++) {
        const u = x + dx, v = y + dy, t = v * w + u
        if (u >= 0 && v >= 0 && u < w && v < h && !seen[t] && img[t] > 0.1) { seen[t] = 1; px.push(t) }
      }
    }
    if (px.length >= 6) parts.push({ x0, x1, y0, y1, px })
  }
  for (let again = true; again;) {
    again = false
    for (let i = 0; i < parts.length && !again; i++) for (let j = i + 1; j < parts.length && !again; j++) {
      const a = parts[i], b = parts[j]
      const over = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) + 1
      if (over / (Math.min(a.x1 - a.x0, b.x1 - b.x0) + 1) > 0.5) {
        parts[i] = { x0: Math.min(a.x0, b.x0), x1: Math.max(a.x1, b.x1), y0: Math.min(a.y0, b.y0),
          y1: Math.max(a.y1, b.y1), px: a.px.concat(b.px) }
        parts.splice(j, 1)
        again = true
      }
    }
  }
  /* A lone speck is a slip of the pen, not a symbol. */
  const tallest = Math.max(0, ...parts.map(p => Math.max(p.y1 - p.y0, p.x1 - p.x0)))
  return parts.filter(p => Math.max(p.y1 - p.y0, p.x1 - p.x0) > 0.16 * tallest)
    .sort((a, b) => a.x0 + a.x1 - b.x0 - b.x1)
    .map(p => {
      const bw = p.x1 - p.x0 + 1, bh = p.y1 - p.y0 + 1, crop = new Float32Array(bw * bh)
      for (const i of p.px) { const x = i % w; crop[((i - x) / w - p.y0) * bw + x - p.x0] = img[i] }
      return { box: [p.x0, p.y0, bw, bh], x: normalise(crop, bw, bh) }
    })
}

/* ---------- from probabilities to an expression ---------- */

/* Viterbi search for the most probable reading that is also valid arithmetic.
   State = (what came before, how many brackets are open).
   S start or after "(", O after an operator or sign, D after a digit, C after ")". */
function decode(probs, floor = 0.004) {
  const n = probs.length
  const greedy = probs.map(p => p.indexOf(Math.max(...p)))
  if (!n) return { path: [], valid: false }
  const next = (s, c) => {
    if (c < 10) return s === 'C' ? null : ['D', 0]
    if (c === 14) return ['S', 1]                               // "(", also 2(3+4)
    if (c === 15) return s === 'D' || s === 'C' ? ['C', -1] : null
    if (s === 'D' || s === 'C') return ['O', 0]
    return c === 11 && s === 'S' ? ['O', 0] : null              // leading minus
  }
  let beam = new Map([['S0', { s: 'S', d: 0, lp: 0, prev: null, c: -1 }]])
  for (const p of probs) {
    const nb = new Map()
    for (const st of beam.values()) for (let c = 0; c < 16; c++) {
      if (p[c] < floor) continue
      const t = next(st.s, c)
      if (!t) continue
      const d = st.d + t[1], lp = st.lp + Math.log(p[c]), key = t[0] + d
      if (d < 0) continue
      if (!nb.has(key) || nb.get(key).lp < lp) nb.set(key, { s: t[0], d, lp, prev: st, c })
    }
    beam = nb
  }
  const all = [...beam.values()].sort((a, b) => b.lp - a.lp)
  const best = all.find(s => s.d === 0 && (s.s === 'D' || s.s === 'C'))
  if (!best) return { path: greedy, valid: false, unfinished: all.length > 0 }
  const path = []
  for (let s = best; s.prev; s = s.prev) path.unshift(s.c)
  return { path, valid: true, corrected: path.map((c, i) => c !== greedy[i]) }
}

/* ---------- exact arithmetic on fractions ---------- */

const gcd = (a, b) => { a = a < 0n ? -a : a; while (b) [a, b] = [b, a % b]; return a }
function frac(n, d) {
  if (d === 0n) throw new RangeError('division by zero')
  if (d < 0n) { n = -n; d = -d }
  const g = gcd(n, d) || 1n
  return { n: n / g, d: d / g }
}

function evaluate(text) {
  let i = 0
  const sum = () => {
    let sign = 1n
    if (text[i] === '-') { sign = -1n; i++ }
    let a = product()
    a = { n: a.n * sign, d: a.d }
    while (text[i] === '+' || text[i] === '-') {
      const s = text[i++] === '+' ? 1n : -1n, b = product()
      a = frac(a.n * b.d + s * b.n * a.d, a.d * b.d)
    }
    return a
  }
  const product = () => {
    let a = atom()
    for (;;) {
      if (text[i] === '*') { i++; const b = atom(); a = frac(a.n * b.n, a.d * b.d) }
      else if (text[i] === '/') { i++; const b = atom(); a = frac(a.n * b.d, a.d * b.n) }
      else if (text[i] === '(') { const b = atom(); a = frac(a.n * b.n, a.d * b.d) }
      else return a
    }
  }
  const atom = () => {
    if (text[i] === '(') {
      i++
      const v = sum()
      if (text[i++] !== ')') throw new SyntaxError('expected )')
      return v
    }
    const s = i
    while (text[i] >= '0' && text[i] <= '9') i++
    if (s === i) throw new SyntaxError('expected a number')
    return { n: BigInt(text.slice(s, i)), d: 1n }
  }
  const v = sum()
  if (i < text.length) throw new SyntaxError('unexpected ' + text[i])
  return v
}

/* ---------- reading a whole drawing ---------- */

function read(net, img, w, h) {
  const symbols = segment(img, w, h)
  for (const s of symbols) s.p = softmax(forward(net, s.x).at(-1))
  const r = decode(symbols.map(s => s.p))
  symbols.forEach((s, i) => { s.c = r.path[i]; s.corrected = !!(r.corrected && r.corrected[i]) })
  const out = { symbols, valid: r.valid, unfinished: r.unfinished, text: r.path.map(c => CLASSES[c]).join('') }
  if (r.valid) try { out.value = evaluate(out.text) } catch (e) { out.error = e instanceof RangeError ? 'zero' : 'syntax' }
  return out
}

/* ---------- learning from a correction ---------- */

/* Small random shifts, slants and rotations, so one example teaches a shape and not a pixel grid. */
function jitter(x, rnd) {
  const a = (rnd() - 0.5) * 0.5, k = (rnd() - 0.5) * 0.4, tx = (rnd() - 0.5) * 2, ty = (rnd() - 0.5) * 2
  const c = Math.cos(a), s = Math.sin(a), out = new Float32Array(784)
  for (let y = 0; y < 28; y++) for (let i = 0; i < 28; i++) {
    const X = i - 13.5, Y = y - 13.5, u = c * X + (s + k) * Y + 13.5 + tx, v = -s * X + c * Y + 13.5 + ty
    const x0 = Math.floor(u), y0 = Math.floor(v), fx = u - x0, fy = v - y0
    const at = (p, q) => p < 0 || q < 0 || p > 27 || q > 27 ? 0 : x[q * 28 + p]
    out[y * 28 + i] = (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy)
      + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  }
  return out
}

function random(seed) {
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed)
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
}

/* A few SGD steps on all weights. Each step mixes jittered copies of what the
   person has taught with stored examples of every symbol, so that learning one
   shape does not erase the others. Stops once the example is read confidently. */
function* lesson(net, x, label, { steps = 40, lr = 0.03, target = 0.8, seed = 1 } = {}) {
  net.taught.push({ x, y: label })
  const rnd = random(seed + net.taught.length), R = net.replay
  let conf = softmax(forward(net, x).at(-1))[label]
  yield conf
  for (let s = 0; s < steps && (conf < target || s < 4); s++) {
    const batch = []
    for (let i = 0; i < 12; i++) {
      const t = i < 6 ? net.taught.at(-1) : net.taught[Math.floor(rnd() * net.taught.length)]
      batch.push([jitter(t.x, rnd), t.y])
    }
    for (let i = 0; i < 36 && R.y.length; i++) {
      const k = Math.floor(rnd() * R.y.length)
      batch.push([R.X.subarray(k * 784, k * 784 + 784), R.y[k]])
    }
    const grads = net.layers.map(l => ({ W: new Float32Array(l.W.length), b: new Float32Array(l.b.length) }))
    for (const [xi, yi] of batch) {
      const acts = forward(net, xi), g = Float32Array.from(softmax(acts.at(-1)), v => v / batch.length)
      g[yi] -= 1 / batch.length
      backward(net, acts, g, grads)
    }
    net.layers.forEach((l, k) => {
      for (let i = 0; i < l.W.length; i++) l.W[i] -= lr * grads[k].W[i]
      for (let i = 0; i < l.b.length; i++) l.b[i] -= lr * grads[k].b[i]
    })
    yield conf = softmax(forward(net, x).at(-1))[label]
  }
}

/* The page steps through `lesson` to show progress; everything else runs it in one go. */
const teach = (net, x, label, options) => [...lesson(net, x, label, options)]

const api = { CLASSES, SHOWN, load, reset, forward, backward, softmax, evidence, normalise, segment, decode, evaluate, read, lesson, teach }
if (typeof module !== 'undefined' && module.exports) module.exports = api
else root.Inksum = api
})(typeof self !== 'undefined' ? self : this)
