// The embedding layer without a model: hash vectors are unit-norm and deterministic, blobs
// round-trip, the model init resolves (never hangs, never downloads) when weights are absent.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { embed, embedText, encodeBlob, decodeBlob, cosine, initEmbedder, embedMode, embedInitError, embedWorkerAlive, closeEmbedder, DIM, DEFAULT_MODEL_ID, DEFAULT_EMBED_MIRROR, modelConfig, embedModelId, embedBatch } from '../src/embed.js'
import { tmpdir, rm } from './_helpers.mjs'

test('hash vectors: DIM floats, unit norm, deterministic, text-sensitive', () => {
  assert.equal(typeof DIM, 'number')
  assert.ok(DIM >= 256 && DIM % 4 === 0, 'DIM=' + DIM + ' (the wasm dot kernel needs a multiple of 4)')
  const a = embed('提交前要跑回归测试')
  const b = embed('提交前要跑回归测试')
  const c = embed('网球发球应该怎么练')
  assert.ok(a instanceof Float32Array && a.length === DIM)
  assert.ok(Number.isFinite(a[0]))
  let na = 0, nc = 0
  for (let i = 0; i < DIM; i++) { na += a[i] * a[i]; nc += c[i] * c[i] }
  assert.ok(Math.abs(Math.sqrt(na) - 1) < 1e-5 && Math.abs(Math.sqrt(nc) - 1) < 1e-5, 'unit norm')
  assert.ok(Math.abs(cosine(a, b) - 1) < 1e-5, 'identical text ⇒ identical direction')
  assert.ok(Math.abs(cosine(a, c)) < 0.5, 'unrelated texts are far apart: ' + cosine(a, c))
  assert.notDeepEqual([...a], [...c], 'different text ⇒ different hash positions/signs')
  assert.equal(embed('').length, DIM, 'empty text still yields a vector')
})

test('embedText: async, uses the hash mode while no model is loaded; embedBatch is model-only', async () => {
  assert.equal(embedMode(), 'hash')
  assert.equal(embedWorkerAlive(), false)
  const v = await embedText('hello', { isQuery: true })
  assert.ok(v instanceof Float32Array && v.length === DIM)
  assert.ok(Math.abs(cosine(v, embed('hello')) - 1) < 1e-5)
  assert.deepEqual(await embedBatch(['a', 'b', 'c']), [null, null, null], 'documented: batch embedding needs the model worker')
  assert.deepEqual(await embedBatch([]), [])
})

test('blobs: float32 round-trip; wrong lengths are rejected, the legacy int8+scale format still decodes', () => {
  const v = embed('round trip')
  const blob = encodeBlob(v)
  assert.ok(Buffer.isBuffer(blob) && blob.length === DIM * 4)
  const back = decodeBlob(blob)
  assert.equal(back.length, DIM)
  for (let i = 0; i < DIM; i++) assert.equal(back[i], v[i])
  assert.equal(decodeBlob(null), null)
  assert.equal(decodeBlob(Buffer.alloc(10)), null, 'garbage length is not a vector')
  assert.equal(decodeBlob(Buffer.alloc((DIM / 2) * 4)), null, 'a 512-dim float32 blob from another model is not read as garbage')
  const legacy = Buffer.alloc(DIM + 4)
  for (let i = 0; i < DIM; i++) legacy.writeInt8(i % 2 ? 100 : -100, i)
  legacy.writeFloatLE(100, DIM)
  const lv = decodeBlob(legacy)
  assert.equal(lv.length, DIM)
  assert.ok(lv[0] < 0 && lv[1] > 0 && Math.abs(lv[0] + lv[1]) < 1e-6, 'signs preserved (the decoded vector is re-normalised to unit length)')
  let ln = 0
  for (let i = 0; i < DIM; i++) ln += lv[i] * lv[i]
  assert.ok(Math.abs(Math.sqrt(ln) - 1) < 1e-5)
})

test('model registry: default id, mirror, dimension; unlisted ids get the bge-family convention', () => {
  assert.equal(DEFAULT_MODEL_ID, 'Xenova/bge-m3')
  assert.equal(DEFAULT_EMBED_MIRROR, 'https://hf-mirror.com')
  const cfg = modelConfig()
  assert.equal(cfg.id, DEFAULT_MODEL_ID)
  assert.equal(cfg.dim, DIM)
  assert.ok(cfg.pooling && cfg.queryPrefix !== undefined)
  const small = modelConfig('Xenova/bge-small-zh-v1.5')
  assert.equal(small.dim, 512)
  const other = modelConfig('org/other')
  assert.deepEqual(other, { id: 'org/other', dim: 1024, pooling: 'cls', queryPrefix: '' })
  assert.equal(modelConfig('').id, DEFAULT_MODEL_ID, 'empty id ⇒ default')
})

test('initEmbedder with no cached weights: resolves quickly to a documented failure, downloads nothing, stays in hash mode', async () => {
  const dir = tmpdir('weave-embed-')
  const cache = path.join(dir, 'models')
  fs.mkdirSync(cache)
  try {
    const t0 = Date.now()
    const r = await initEmbedder({ cacheDir: cache, mirror: '', timeoutMs: 5000, allowRemote: false })
    const ms = Date.now() - t0
    assert.match(String(r), /^hash:/, 'result=' + r)
    assert.ok(ms < 5000, 'init resolved in ' + ms + ' ms (must not hang)')
    assert.equal(embedMode(), 'hash')
    assert.equal(embedWorkerAlive(), false, 'the failed worker is terminated')
    assert.ok(embedInitError() && embedInitError().length > 0, 'the reason is kept: ' + embedInitError())
    assert.deepEqual(fs.readdirSync(cache), [], 'nothing was written to the model cache')
    const v = await embedText('still works')
    assert.equal(v.length, DIM)
  } finally { closeEmbedder(); rm(dir) }
})

test('initEmbedder with a missing cache directory and no network permission is also just a failure', async () => {
  const r = await initEmbedder({ cacheDir: path.join(os_tmp(), 'definitely-not-here-' + process.pid), allowRemote: false, timeoutMs: 5000 })
  assert.match(String(r), /^hash:/)
  assert.equal(embedMode(), 'hash')
  closeEmbedder()
})

const os_tmp = () => require_os.tmpdir()
import * as require_os from 'node:os'
