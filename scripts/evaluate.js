/* Measures the code that actually runs in the browser. Usage: node scripts/evaluate.js [model.js] [--no-learning] */
const fs = require('fs'), path = require('path'), K = require('../docs/core.js')
const root = path.join(__dirname, '..'), at = f => path.join(root, f)
const net = K.load(require(process.argv[2] ? path.resolve(process.argv[2]) : '../docs/model.js'))
const meta = JSON.parse(fs.readFileSync(at('data/eval.json'))), bin = fs.readFileSync(at('data/eval.bin'))
const slice = (o, n) => Float32Array.from(bin.subarray(o, o + n), v => v / 255)
const argmax = a => a.indexOf(Math.max(...a))
const pct = v => (100 * v).toFixed(2) + '%'

const accuracy = (o, y, from, to, step = 1) => {
  let ok = 0, n = 0
  for (let i = from; i < to; i += step, n++) ok += argmax(K.forward(net, slice(o + i * 784, 784)).at(-1)) === y[i]
  return ok / n
}

const r = { mnist_8bit: accuracy(meta.mnist.at, meta.mnist.y, 0, 10000) }

let seg = 0, greedy = 0, full = 0, ms = 0, fixed = 0, broken = 0
for (const e of meta.expressions) {
  const img = slice(e.at, e.w * e.h), t = performance.now(), out = K.read(net, img, e.w, e.h)
  ms += performance.now() - t
  const g = out.symbols.map(s => K.CLASSES[argmax(s.p)]).join('')
  seg += out.symbols.length === e.text.length
  greedy += g === e.text
  full += out.text === e.text
  fixed += g !== e.text && out.text === e.text
  broken += g === e.text && out.text !== e.text
}
const n = meta.expressions.length
Object.assign(r, { expressions: n, segmented: seg / n, read_without_grammar: greedy / n, read_with_grammar: full / n,
  grammar_fixed: fixed, grammar_broke: broken, ms_per_expression: ms / n })

/* An unusual writer corrects the first k mistakes. Is their *other* handwriting read better? */
const lessons = [0, 1, 3, 5, 10, 20], sum = lessons.map(() => [0, 0])
for (const w of process.argv.includes('--no-learning') ? [] : meta.writers) {
  K.reset(net)
  let i = 0
  lessons.forEach((k, j) => {
    while (net.taught.length < k && i < 1000) {
      const x = slice(w.at + i * 784, 784), y = meta.mnist.y[i++]
      if (argmax(K.forward(net, x).at(-1)) !== y) K.teach(net, x, y)
    }
    sum[j][0] += accuracy(w.at, meta.mnist.y, 1000, 3000)
    sum[j][1] += accuracy(meta.mnist.at, meta.mnist.y, 5000, 10000)
  })
}
r.learning = lessons.map((k, j) => ({ corrections: k, writer: sum[j][0] / meta.writers.length, everyone_else: sum[j][1] / meta.writers.length }))

console.log(JSON.stringify(r, (k, v) => typeof v === 'number' && v < 1 && v > 0 && k !== 'ms_per_expression' ? pct(v) : v, 1))
if (!process.argv[2]) {
  r.parameters = JSON.parse(fs.readFileSync(at('assets/model.json'))).parameters
  fs.writeFileSync(at('assets/evaluation.json'), JSON.stringify(r, null, 1))
  fs.writeFileSync(at('docs/results.js'), 'const INKSUM_RESULTS = ' + JSON.stringify(r) + '\n')   // the page reads this
}
