// Converted from the private verify-bias-fast script, run on a store built from the committed
// fixtures instead of a copy of a live database.
//
// Bias is the ruler the thresholds are centred on (recall's z-score). The folded + wasm fast path
// changes *how* it is computed; if it ever changed *what* is computed, the UI would be smooth and
// recall silently warped. So: same solution, three real fallbacks, and a red control proving the
// cell-by-cell comparison can actually fail.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { buildFixtureStore, tmpdir, rm, count } from './_helpers.mjs'
import { biasReductions } from '../src/bias-fast.js'
import { BIAS_MAX_Q } from '../src/curator.js'
import { DIM, embedText } from '../src/embed.js'

function maxAbs(d1, d2, c1, c2) {
  let m = 0
  for (let i = 0; i < d1.length; i++) {
    const v1 = c1[i] ? d1[i] / c1[i] : NaN, v2 = c2[i] ? d2[i] / c2[i] : NaN
    if (!Number.isFinite(v1) && !Number.isFinite(v2)) continue
    if (!Number.isFinite(v1) || !Number.isFinite(v2)) { m = Infinity; break }
    m = Math.max(m, Math.abs(v1 - v2))
  }
  return m
}

/** Rank by ascending bias; returns Int32Array of ranks (-1 = no samples). */
function ranks(d, c) {
  const idx = [...d.keys()].filter((i) => c[i] > 0)
  const v = idx.map((i) => [i, d[i] / c[i]])
  v.sort((a, b) => a[1] - b[1])
  const r = new Int32Array(d.length).fill(-1)
  v.forEach(([i], rank) => { r[i] = rank })
  return r
}

let sys, fast, ref
test.before(async () => {
  const dir = tmpdir('weave-bfast-')
  sys = await buildFixtureStore(path.join(dir, 'mem.sqlite'))
  sys._tmpDir = dir
  sys._ensurePool()
  const opt = { DIM, BIAS_MAX_Q }
  fast = await biasReductions(sys, opt)                                     // real kernel
  ref = await biasReductions(sys, { ...opt, forceJs: true })                // definition
})
test.after(() => { const d = sys?._tmpDir; sys?.close(); if (d) rm(d) })

test('bias-fast: precondition — a real pool and anchor pool, from the fixtures', () => {
  assert.ok(sys._pool.n > 50, 'cards in pool: ' + sys._pool.n)
  assert.ok(sys._anchorPool.spans > 20 && sys._anchorPool.n > 0, 'anchored events: ' + sys._anchorPool.spans)
  assert.equal(typeof DIM, 'number')
  assert.equal(fast.empty, undefined, JSON.stringify(fast))
})

test('bias-fast ①: the fast path really used wasm + folding and matches the definition cell by cell', () => {
  assert.ok(fast.collapsed === true && fast.mode === 'wasm', `mode=${fast.mode} collapsed=${fast.collapsed} note=${fast.note}`)
  const devS = maxAbs(fast.sumS, ref.sumS, fast.cntS, ref.cntS)
  const devE = maxAbs(fast.sumE, ref.sumE, fast.cntE, ref.cntE)
  assert.ok(devS <= 1e-5, 'S-view max abs deviation ' + devS.toExponential(2))
  assert.ok(devE <= 1e-5, 'E-view max abs deviation ' + devE.toExponential(2))
  assert.ok(ref.cntS.some((c) => c > 0) && ref.cntE.some((c) => c > 0), 'both views have samples')
})

test('bias-fast ①: ordering by bias is preserved (thresholds consume rank and gap, not just values)', () => {
  const rf = ranks(fast.sumS, fast.cntS), rr = ranks(ref.sumS, ref.cntS)
  let shift = 0, inversions = 0
  for (let i = 0; i < rf.length; i++) if (rf[i] >= 0 && rr[i] >= 0) shift = Math.max(shift, Math.abs(rf[i] - rr[i]))
  for (let i = 0; i < rf.length; i++) for (let j = i + 1; j < rf.length; j++) {
    if (rf[i] < 0 || rf[j] < 0 || rr[i] < 0 || rr[j] < 0) continue
    if ((rf[i] - rf[j]) * (rr[i] - rr[j]) < 0) inversions++
  }
  // Folded summation (f32 after summing pseudo-queries) vs per-item f64 differ by ~3e-7 in sum
  // order; boundary pairs may swap. Inherited tolerance: shift <= 2, inversions <= 2.
  assert.ok(shift <= 2 && inversions <= 2, `max rank shift ${shift}, inversions ${inversions}`)
})

test('bias-fast ③: three fallbacks — forceJs, DIM not a multiple of 4, norm off by 5%', async () => {
  const opt = { DIM, BIAS_MAX_Q }
  const back1 = await biasReductions(sys, { ...opt, forceJs: true })
  assert.ok(back1.mode === 'js' && back1.collapsed === false, 'forceJs ⇒ definition')
  assert.ok(maxAbs(back1.sumS, ref.sumS, back1.cntS, ref.cntS) <= 1e-5, '…and still the same solution')
  const back2 = await biasReductions(sys, { DIM: 6, BIAS_MAX_Q })
  assert.ok(back2.mode === 'js' && back2.collapsed === false, 'DIM=6 ⇒ definition (' + String(back2.note).slice(0, 40) + ')')
  // scale one whole vector of each pool (vector 0 is always sampled by the norm probe): 1 → 1.05
  const scale = (vecs, i, k) => { for (let d = 0; d < DIM; d++) vecs[i * DIM + d] *= k }
  const saveP = sys._pool.vecs.slice(0, DIM)
  const saveA = sys._anchorPool.vecs.slice(0, DIM)
  scale(sys._pool.vecs, 0, 1.05)
  scale(sys._anchorPool.vecs, 0, 1.05)
  let back3
  try { back3 = await biasReductions(sys, opt) } finally { sys._pool.vecs.set(saveP); sys._anchorPool.vecs.set(saveA) }
  assert.equal(back3.collapsed, false, 'norm 1 → 1.05 ⇒ definition (' + String(back3.note).slice(0, 46) + ')')
  // (back3 is computed on the perturbed vectors, so it is not compared with `ref`)
  // restored ⇒ the fast path is used again (the fallbacks are predicates, not one-way state damage)
  const after3 = await biasReductions(sys, opt)
  assert.equal(after3.collapsed, true)
  assert.ok(maxAbs(after3.sumS, ref.sumS, after3.cntS, ref.cntS) <= 1e-5, '…and reproduces the reference solution')
})

test('bias-fast ④: red control — a kernel whose dots are always 0 must fail the ① comparison', async () => {
  const stub = {
    mode: 'wasm', upload: () => 0, scratch: () => stub, setQ: () => stub,
    dots: (p, n, dim, out) => { out.fill(0); return stub }, dotOne: () => 0, free: () => {},
  }
  const stubbed = await biasReductions(sys, { DIM, BIAS_MAX_Q, engine: stub })
  const devStubS = maxAbs(stubbed.sumS, ref.sumS, stubbed.cntS, ref.cntS)
  const devStubE = maxAbs(stubbed.sumE, ref.sumE, stubbed.cntE, ref.cntE)
  assert.ok(devStubS > 1e-5 && devStubE > 1e-5, `stubbed deviation S ${devStubS.toExponential(2)} / E ${devStubE.toExponential(2)} — ① would be insensitive otherwise`)
})

test('bias-fast: jobBias persists a bias row for every card in the pool (stage + swap in one transaction)', () => {
  const rows = count(sys.db, 'score_bias', "view='S'")
  assert.equal(rows, sys._pool.n)
  assert.equal(count(sys.db, 'score_bias_stage'), 0, 'staging table is empty after the swap')
  const some = sys.db.prepare("SELECT bias, n FROM score_bias WHERE view='S' AND n > 0 ORDER BY bias LIMIT 1").get()
  assert.ok(some && Number.isFinite(some.bias))
})
