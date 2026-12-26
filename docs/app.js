/* The page: paper, pen, the view inside the network, and learning from corrections. */
{
const K = Inksum, R = INKSUM_RESULTS, $ = id => document.getElementById(id)
const net = K.load(INKSUM_MODEL)
let lang = 'en', strokes = [], result = null, sel = -1, demo = true, busy = false, timer = 0, run = 0

const num = (v, d = 1) => v.toLocaleString(lang, { minimumFractionDigits: d, maximumFractionDigits: d })
const pct = (v, d = 1) => lang === 'tr' ? '%' + num(100 * v, d) : num(100 * v, d) + '%'
const L0 = R.learning[0], L1 = R.learning.at(-1)

const T = {
tr: {
  other: 'English', lead: 'Bir işlemi elinle yaz. Sıfırdan yazılmış bir sinir ağı okuyup hesaplasın.',
  undo: 'Geri al', clear: 'Temizle', sample: 'Örnek yaz', pad: 'Yazı alanı. Parmağınla, kalemle ya da fareyle işlem yaz.',
  empty: 'Kareli alana bir işlem yaz, örneğin 8×7. Rakamlar, + − × ÷ ve parantez okunur.',
  read: t => `Okunan: ${t}. Yanlış okunan bir işaret varsa altındaki kırmızı yazıya dokun.`,
  gram: (a, b) => ` Ağ tek başına “${a}” diyordu, ama işlem ancak “${b}” ile geçerli oluyor.`,
  unfinished: t => `Buraya kadar okunan: ${t}. İşlem henüz bitmedi.`,
  invalid: t => `Okunan: ${t}. Bu geçerli bir işlem değil. Yanlış okunan işarete dokunup düzelt.`,
  zero: t => `Okunan: ${t}. Sıfıra bölme tanımsızdır.`, undef: 'tanımsız',
  lookH: 'Ağ bu işareti nasıl gördü?', lookP: 'Kâğıtta bir işarete dokun, burada açılsın. Mavi pikseller ağın kararını destekledi, kırmızılar karşı çıktı.',
  cap0: '28×28 piksellik girdi', cap1: 'Birinci gizli katman, 384 nöron', cap2: 'İkinci gizli katman, 128 nöron',
  tap: 'Çıktı: 16 olasılık. Yanlışsa doğru işarete dokun, ağ bu yazıyı öğrensin.', none: 'Önce bir işlem yaz.',
  learning: (c, p) => `“${c}” öğreniliyor: ${p}`, learned: (c, n) => `Öğrendi: bu artık “${c}”. Toplam ${n} düzeltme yaptın, bu tarayıcıda saklanıyor.`,
  forget: 'Öğrendiklerini unut', forgot: 'Ağ ilk haline döndü.',
  learnH: 'Düzelttikçe senin yazına alışır', learnP: `Her düzeltme tarayıcıda birkaç geri yayılım adımı çalıştırır; yazın hiçbir yere gönderilmez. İlk düzeltmeler yalnızca o şekli öğretir, genel kazanç 10 düzeltme civarında başlar. Ağ eski bildiklerini unutmasın diye her adıma saklanmış örnekler de katılır. Deneyde standart rakamlardaki başarı ${pct(L0.everyone_else)} iken 20 düzeltmeden sonra ${pct(L1.everyone_else)} oldu.`,
  learnC: 'Alışılmadık derecede eğik yazan 6 yapay yazarda, tek bir rakamı yanlış okuma oranı', rows: n => n ? `${n} düzeltme` : 'Başlangıç',
  howH: 'İçinde ne var?', mathH: 'Elle çıkarılmış türevler', mathP: `Ağın kodu yalnızca NumPy kullanır. ${R.parameters.toLocaleString('tr')} parametrenin türevi zincir kuralıyla hesaplanır; sayısal türevle ve PyTorch ile karşılaştırılarak doğrulanır.`,
  accP: `MNIST test kümesindeki 10.000 rakamda, tarayıcıda çalışan 8 bitlik ağın doğruluğu. Test rakamlarından kurulan ${R.expressions.toLocaleString('tr')} işlemde baştan sona hatasız okuma oranı ${pct(R.read_with_grammar)}.`,
  gramH: 'İşlem kuralları da oy verir', gramP: `Açılan parantez kapanmalı, iki rakamın arasına anlamsız işaret gelmemeli. Viterbi araması geçerli okumalar içinden en olası olanı seçer. Deneyde ${R.grammar_fixed} hatalı okumayı düzeltti, ${R.grammar_broke} doğru okumayı bozdu.`,
  limH: 'Neyi yapamaz?', limP: 'Tek satır okur. Birbirine değen işaretleri ayıramaz. Kesir çizgisi, üs ve ondalık virgül bilmez. İşlem işaretleri yapay olarak üretilmiş çizimlerle öğretildi; senin çizimin çok farklıysa düzeltmen gerekebilir.',
  code: 'Kaynak kodu ve matematiği GitHub’da' },
en: {
  other: 'Türkçe', lead: 'Write some arithmetic by hand. A neural network built from scratch reads it and works it out.',
  undo: 'Undo', clear: 'Clear', sample: 'Write an example', pad: 'Writing area. Write arithmetic with a finger, pen or mouse.',
  empty: 'Write some arithmetic on the squared paper, such as 8×7. It reads digits, + − × ÷ and brackets.',
  read: t => `Read as ${t}. If a symbol is wrong, tap the red mark under it.`,
  gram: (a, b) => ` On its own the network said “${a}”, but only “${b}” makes valid arithmetic.`,
  unfinished: t => `Read so far: ${t}. The expression is not finished.`,
  invalid: t => `Read as ${t}, which is not valid arithmetic. Tap the symbol that is wrong and correct it.`,
  zero: t => `Read as ${t}. Division by zero is undefined.`, undef: 'undefined',
  lookH: 'What did the network see?', lookP: 'Tap a symbol on the paper to open it here. Blue pixels supported the decision, red ones argued against it.',
  cap0: 'Input, 28×28 pixels', cap1: 'First hidden layer, 384 neurons', cap2: 'Second hidden layer, 128 neurons',
  tap: 'Output: 16 probabilities. If it is wrong, tap the right symbol and the network learns your version.', none: 'Write something first.',
  learning: (c, p) => `Learning “${c}”: ${p}`, learned: (c, n) => `Learned: this is now “${c}”. Corrections so far: ${n}, kept in this browser.`,
  forget: 'Forget my handwriting', forgot: 'The network is back to its original state.',
  learnH: 'It adapts to you as you correct it', learnP: `Each correction runs a few steps of backpropagation in your browser; your writing is never sent anywhere. The first few only teach that one shape; a general gain starts at around 10. Stored examples are mixed into every step so that older knowledge survives. In the experiment, accuracy on standard digits went from ${'§0'} to ${'§1'} after 20 corrections.`,
  learnC: 'Share of single digits misread, for 6 simulated writers with an unusually strong slant', rows: n => n ? `${n} correction${n > 1 ? 's' : ''}` : 'At first',
  howH: 'What is inside?', mathH: 'Derivatives worked out by hand', mathP: `The network code uses only NumPy. The chain rule gives the derivative of all ${R.parameters.toLocaleString('en')} parameters, checked against numerical derivatives and PyTorch.`,
  accP: `Accuracy of the 8-bit network in this page on the 10,000 MNIST test digits. Of ${R.expressions.toLocaleString('en')} expressions built from test digits, §2 were read without a single mistake.`,
  gramH: 'The rules of arithmetic get a vote', gramP: `An open bracket must close, and operators need something on both sides. A Viterbi search picks the most probable reading that is valid. In the experiment it repaired ${R.grammar_fixed} wrong readings and spoiled ${R.grammar_broke} right ones.`,
  limH: 'What can it not do?', limP: 'It reads one line. It cannot separate symbols that touch. It knows no fraction bars, powers or decimal points. Operators were taught from generated drawings, so if yours look very different you may need to correct it.',
  code: 'Source code and maths on GitHub' } }
const t = k => T[lang][k]
const show = c => K.SHOWN[c], pretty = s => [...s].map(c => show(K.CLASSES.indexOf(c))).join('')

/* ---------- paper ---------- */
const pad = $('pad'), g = pad.getContext('2d')
let W = 0, H = 0
const penWidth = () => W < 600 ? 6 : 9
function trace(c, line, width) {
  c.lineWidth = width; c.lineCap = c.lineJoin = 'round'
  c.beginPath(); c.moveTo(line[0][0], line[0][1])
  if (line.length === 1) c.lineTo(line[0][0] + .1, line[0][1])
  for (let i = 1; i < line.length - 1; i++) c.quadraticCurveTo(line[i][0], line[i][1], (line[i][0] + line[i + 1][0]) / 2, (line[i][1] + line[i + 1][1]) / 2)
  if (line.length > 1) c.lineTo(...line.at(-1))
  c.stroke()
}
const css = v => getComputedStyle($(v === '--red' ? 'answer' : 'undo')).color
function paint() {
  const d = devicePixelRatio || 1
  if (pad.width !== Math.round(W * d) || pad.height !== Math.round(H * d)) { pad.width = Math.round(W * d); pad.height = Math.round(H * d) }
  g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, W, H); g.strokeStyle = css('--ink')
  for (const s of strokes) trace(g, s, penWidth())
}
function raster() {
  const c = document.createElement('canvas'); c.width = Math.round(W); c.height = Math.round(H)
  const x = c.getContext('2d', { willReadFrequently: true }); x.strokeStyle = '#000'
  for (const s of strokes) trace(x, s, penWidth())
  const a = x.getImageData(0, 0, c.width, c.height).data, o = new Float32Array(c.width * c.height)
  for (let i = 0; i < o.length; i++) o[i] = a[i * 4 + 3] / 255
  return [o, c.width, c.height]
}

/* ---------- reading ---------- */
function answerText(v) {
  if (v.d === 1n) return '= ' + v.n
  let d = v.d; while (d % 2n === 0n) d /= 2n; while (d % 5n === 0n) d /= 5n
  const f = Number(v.n) / Number(v.d), s = f.toLocaleString(lang, { maximumFractionDigits: 4, useGrouping: false })
  return d === 1n && Math.abs(f * 1e4 - Math.round(f * 1e4)) < 1e-7 ? '= ' + s : '≈ ' + f.toLocaleString(lang, { maximumFractionDigits: 3, useGrouping: false })
}
function readNow(keep) {
  clearTimeout(timer)
  result = strokes.length ? K.read(net, ...raster()) : null
  if (result && !result.symbols.length) result = null
  if (!result) sel = -1
  else if (!keep || sel >= result.symbols.length || sel < 0) {
    let low = 2; result.symbols.forEach((s, i) => { if (s.p[s.c] < low) { low = s.p[s.c]; sel = i } })
  }
  render()
}
function render() {
  $('undo').disabled = $('clear').disabled = !strokes.length
  const A = $('answer'), M = $('marks'), S = result ? result.symbols : []
  M.replaceChildren(...S.map((s, i) => {
    const b = document.createElement('button'), [x, y, w, h] = s.box
    b.className = 'mark' + (s.p[s.c] < .6 ? ' unsure' : ''); b.textContent = show(s.c)
    b.style.cssText = `left:${x + w / 2}px;top:${Math.min(H - 46, Math.max(...S.map(q => q.box[1] + q.box[3])) + 10)}px;--w:${Math.max(16, Math.min(w, 60))}px`
    b.setAttribute('aria-pressed', i === sel); b.setAttribute('aria-label', `${show(s.c)}, ${pct(s.p[s.c], 0)}`)
    b.onclick = () => { sel = i; render() }
    return b
  }))
  const txt = result ? pretty(result.text) : ''
  let say = t('empty'), ans = ''
  if (result) {
    if (result.error === 'zero') { say = t('zero')(txt); ans = '= ' + t('undef') }
    else if (result.valid && !result.error) {
      say = t('read')(txt); ans = answerText(result.value)
      const k = S.findIndex(s => s.corrected)
      if (k >= 0) say += t('gram')(show(S[k].p.indexOf(Math.max(...S[k].p))), show(S[k].c))
    } else say = t(result.unfinished ? 'unfinished' : 'invalid')(txt)
  }
  $('say').textContent = say
  if (A.textContent !== ans) { A.textContent = ans; A.classList.remove('in'); void A.offsetWidth; A.classList.add('in') }
  if (ans) {
    const right = Math.max(...S.map(s => s.box[0] + s.box[2])), top = Math.min(...S.map(s => s.box[1])), bot = Math.max(...S.map(s => s.box[1] + s.box[3]))
    const aw = A.offsetWidth, ah = A.offsetHeight
    if (right + 24 + aw < W - 12) { A.style.left = right + 24 + 'px'; A.style.top = (top + bot - ah) / 2 + 'px' }
    else { A.style.left = Math.max(30, W - aw - 20) + 'px'; A.style.top = (bot + 60 + ah < H ? bot + 60 : Math.max(8, top - ah - 14)) + 'px' }
  }
  inspect()
}

/* ---------- inside the network ---------- */
const rgb = v => css(v).match(/[\d.]+/g).slice(0, 3).map(Number)
function cells(id, w, values, color) {
  const c = $(id).getContext('2d'), h = values.length / w, im = c.createImageData(w, h)
  for (let i = 0; i < values.length; i++) { const [r, gg, b, a] = color(values[i], i); im.data.set([r, gg, b, a * 255], i * 4) }
  c.putImageData(im, 0, 0)
}
function inspect() {
  const s = result && result.symbols[sel], ink = rgb('--ink'), red = rgb('--red')
  const x = s ? s.x : new Float32Array(784), acts = K.forward(net, x), ev = K.evidence(net, x, s ? s.c : 0), m = Math.max(1e-9, ...ev.map(Math.abs))
  cells('seen', 28, x, (v, i) => { const e = Math.max(-1, Math.min(1, ev[i] / m * 2.2)), c = e < 0 ? red : ink
    return [...c.map(q => 150 + (q - 150) * Math.min(1, Math.abs(e) * 1.3)), v] })
  for (const [id, w, k] of [['h1', 16, 1], ['h2', 8, 2]]) { const top = Math.max(1e-9, ...acts[k]); cells(id, w, acts[k], v => [...ink, s ? v / top : 0]) }
  const p = s ? K.softmax(acts[3]) : null
  $('out').querySelectorAll('button').forEach((b, c) => {
    b.style.setProperty('--p', p ? 100 * p[c] : 0); b.disabled = !s
    b.setAttribute('aria-pressed', !!s && s.c === c); b.lastChild.textContent = p && p[c] >= .005 ? pct(p[c], 0) : ''
  })
  if (!busy) $('teachsay').textContent = s ? t('tap') : t('none')
  $('forget').hidden = !taught
}
$('out').innerHTML = [...K.SHOWN].map(c => `<button>${c}<small></small></button>`).join('')
$('out').querySelectorAll('button').forEach((b, c) => b.onclick = () => learn(c))

/* ---------- learning, remembered in this browser ---------- */
const KEY = 'inksum-1-' + INKSUM_MODEL.layers[0].W.slice(0, 24)
let taught = 0
const pack = a => { const u = new Uint8Array(a.buffer); let s = ''; for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode(...u.subarray(i, i + 8192)); return btoa(s) }
const unpack = s => new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer)
function save() { try { localStorage.setItem(KEY, JSON.stringify({ n: taught, l: net.layers.map(l => [pack(l.W), pack(l.b)]),
  t: net.taught.slice(-20).map(e => ({ y: e.y, x: pack(e.x) })) })) } catch {} }
try { const d = JSON.parse(localStorage.getItem(KEY)); if (d) { d.l.forEach(([w, b], i) => { net.layers[i].W.set(unpack(w)); net.layers[i].b.set(unpack(b)) })
  net.taught = d.t.map(e => ({ y: e.y, x: unpack(e.x) })); taught = d.n } } catch { K.reset(net) }
async function learn(c) {
  const s = result && result.symbols[sel]
  if (!s || busy) return
  busy = true
  for (const conf of K.lesson(net, s.x, c)) {
    $('teachsay').textContent = t('learning')(show(c), pct(conf, 0)); inspect()
    await new Promise(r => setTimeout(r))
  }
  taught++; save(); readNow(true); busy = false
  $('teachsay').textContent = t('learned')(show(c), taught)
}
$('forget').onclick = () => { if (busy) return; K.reset(net); taught = 0; try { localStorage.removeItem(KEY) } catch {} ; readNow(true); $('teachsay').textContent = t('forgot') }

/* ---------- pen ---------- */
let line = null
const pos = e => { const r = pad.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] }
pad.addEventListener('pointerdown', e => {
  if (e.button || line) return
  run++
  if (demo) { strokes = []; demo = false; result = null; sel = -1; render() }
  pad.setPointerCapture(e.pointerId); clearTimeout(timer)
  line = [pos(e)]; strokes.push(line); paint()
})
pad.addEventListener('pointermove', e => { if (!line) return
  for (const q of e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]) { const p = pos(q), l = line.at(-1); if (Math.hypot(p[0] - l[0], p[1] - l[1]) > 1.5) line.push(p) }
  paint() })
for (const n of ['pointerup', 'pointercancel']) pad.addEventListener(n, () => { if (!line) return; line = null; $('undo').disabled = $('clear').disabled = false; timer = setTimeout(readNow, 380) })
$('undo').onclick = () => { run++; demo = false; strokes.pop(); paint(); readNow() }
$('clear').onclick = () => { run++; demo = false; strokes = []; paint(); readNow() }
addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'z' && strokes.length) { e.preventDefault(); $('undo').click() } })

/* ---------- examples, written stroke by stroke ---------- */
const PEN = { 0: 'M32 5C5 5 2 95 30 95C58 95 56 7 30 5', 1: 'M14 30L36 6L33 95', 2: 'M8 26C10 0 52 0 50 28C48 52 18 72 6 93C20 88 40 92 56 91',
  3: 'M10 14C25-2 54 4 48 26C45 42 30 45 22 46C45 44 58 60 50 78C42 98 14 98 6 82', 4: 'M32 4L6 62L56 60M42 34L40 96',
  5: 'M50 6L16 8L12 44C30 34 54 42 52 66C50 96 16 98 6 84', 6: 'M42 4C18 20 6 50 8 72C10 98 50 98 50 72C50 48 18 48 9 70',
  7: 'M6 8L54 7L24 95M18 50L48 47', 8: 'M46 18C36 0 10 4 12 24C14 42 50 52 50 74C50 98 8 98 8 76C8 52 46 44 46 18',
  9: 'M48 24C40 2 10 4 10 28C10 52 44 52 49 26C50 50 46 76 38 96', '+': 'M6 52L54 50M31 27L30 76', '-': 'M6 52L52 50',
  '*': 'M11 30L50 74M50 29L10 75', '/': 'M4 52L56 50M30 25L30.5 28M30 76L30.5 79', '(': 'M40 0C12 30 12 70 38 100', ')': 'M20 0C48 30 48 70 22 100' }
const EXAMPLES = ['12*(3+4)', '90/4', '(8-3)*6', '7/2+5']
let nextExample = 0
async function example() {
  const my = ++run, text = EXAMPLES[nextExample++ % EXAMPLES.length], p = document.createElementNS('http://www.w3.org/2000/svg', 'path')
  const size = Math.min(1.25, (W - (W > 700 ? 270 : 60)) / (text.length * 72), (H - 130) / 100), all = []
  let x = Math.max(34, Math.min((innerWidth - 1120) / 2 + 20, W * .16))
  for (const c of text) {
    const dy = Math.sin(x) * 3
    for (const d of PEN[c].match(/M[^M]+/g)) {
      p.setAttribute('d', d); const n = Math.max(2, Math.round(p.getTotalLength() / 5))
      all.push(Array.from({ length: n + 1 }, (_, i) => { const q = p.getPointAtLength(p.getTotalLength() * i / n); return [x + q.x * size, H * .4 + (q.y - 50 + dy) * size] }))
    }
    x += 72 * size
  }
  clearTimeout(timer); demo = true; strokes = []; result = null; sel = -1; render(); paint()
  if (matchMedia('(prefers-reduced-motion:reduce)').matches) strokes = all
  else for (const s of all) {
    const l = []; strokes.push(l)
    for (let i = 0; i < s.length; i += 3) { l.push(...s.slice(i, i + 3)); paint(); await new Promise(r => setTimeout(r, 12)); if (my !== run) return }
  }
  paint(); readNow()
}
$('sample').onclick = example

/* ---------- words ---------- */
function speak(l) {
  lang = l; document.documentElement.lang = l
  const fill = s => s.replace('§0', pct(L0.everyone_else)).replace('§1', pct(L1.everyone_else)).replace('§2', pct(R.read_with_grammar))
  document.querySelectorAll('[data-t]').forEach(e => e.textContent = fill(t(e.dataset.t)))
  $('lang').textContent = t('other'); $('lang').lang = l === 'tr' ? 'en' : 'tr'; pad.setAttribute('aria-label', t('pad'))
  $('acc').textContent = pct(R.mnist_8bit)
  $('rows').innerHTML = R.learning.map(r => `<div><span>${t('rows')(r.corrections)}</span><b style="width:${100 * (1 - r.writer) / Math.max(...R.learning.map(q => 1 - q.writer))}%">${pct(1 - r.writer)}</b></div>`).join('')
  try { localStorage.setItem('inksum-lang', l) } catch {}
  render()
}
$('lang').onclick = () => speak(lang === 'tr' ? 'en' : 'tr')
if (location.hostname.endsWith('.github.io')) {
  $('code').href = `https://github.com/${location.hostname.split('.')[0]}/${location.pathname.split('/')[1]}`; $('code').hidden = false
}

/* ---------- start ---------- */
document.fonts?.addEventListener('loadingdone', () => render())   // the answer is placed by its width
const measure = () => { const r = $('sheet').getBoundingClientRect(), c = W; W = r.width; H = $('sheet').clientHeight; return c !== W }
measure()
try { lang = localStorage.getItem('inksum-lang') || 'en' } catch {}
const sizes = new ResizeObserver(() => { measure(); paint(); if (result) readNow(true) }); sizes.observe($('sheet'))
matchMedia('(prefers-color-scheme:dark)').addEventListener('change', () => { paint(); render() })
new MutationObserver(() => { paint(); render() }).observe(document.documentElement, { attributeFilter: ['data-theme'] })
speak(lang)
example()
}
