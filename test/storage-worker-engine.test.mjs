// storageWorker: the engine's heavy maintenance runs in the storage worker thread.
//   · config.storageWorker is opt-in — the default engine is unchanged and spawns no worker
//   · with it on: init (bulk re-embed + anchor rebuild), curate and ingest run in the worker,
//     stats() reads through the worker's read-only connection, and the store the worker leaves
//     behind holds the same rows as the in-process path
//   · a slow maintenance job no longer blocks the main thread: timers keep firing, and the
//     same job on the calling thread does block (the control case)
import { test } from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { Worker } from 'node:worker_threads'
import { createMemory, resolveConfig } from '../src/engine.js'
import { StorageClient, StorageError } from '../src/storage/client.js'
import { ERR } from '../src/storage/protocol.js'
import { encodeBlob, DIM } from '../src/embed.js'
import { ANCHOR_SCHEMA } from '../src/curator.js'
import { tmpdir, rm, quiet, FIXTURES } from './_helpers.mjs'

/** A heavy but deterministic store: N spans, N event anchors, N embedded facts. */
function seedHeavyStore(dbPath, n) {
  const mem = createMemory({}, { db: dbPath, logger: quiet })
  const d = mem.db
  const now = Date.now()
  const insSpan = d.prepare('INSERT OR REPLACE INTO spans(session_id,start_seq,end_seq,time,user_head,assistant_tail,tools,errors,tokens) VALUES(?,?,?,?,?,?,?,?,?)')
  const insAnchor = d.prepare("INSERT OR REPLACE INTO span_anchor(span_key,seq,off,len,embedding) VALUES(?,?,NULL,NULL,?)")
  const insFact = d.prepare("INSERT INTO facts(scope,subject,predicate,object,content,keywords,kind,confidence,strength,last_touch,op,event_time,ingest_time,status,embedding) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")
  const vec = new Float32Array(DIM)
  for (let i = 0; i < DIM; i++) vec[i] = Math.sin(i + 1)
  const blob = encodeBlob(vec)
  const setMeta = d.prepare('INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value')
  d.exec('BEGIN')
  for (let i = 0; i < n; i++) {
    const sid = 'sess-' + (i % 20)
    const key = sid + ':' + i
    insSpan.run(sid, i, i, now - i * 1000, '用户原话 ' + i + '：关于部署与迁移的讨论', '好的。', '[]', 0, 10)
    insAnchor.run(key, 0, blob)
    insFact.run('user', 'user', 'prefers', '对象' + i, '用户偏好：对象' + i + ' 的部署方案', 'token' + i,
      'preference', 0.5, 1, now, 'ADD', now, now, 'active', blob)
  }
  setMeta.run('embed_version', 'hash')
  setMeta.run('anchor_version', 'hash|' + ANCHOR_SCHEMA)
  setMeta.run('fts_version', '3')
  d.exec('COMMIT')
  return mem
}

/** Run fn() while a 5 ms timer measures how often the calling thread got to run. */
async function measure(fn) {
  let ticks = 0
  let last = Date.now()
  let maxGap = 0
  const t0 = last
  const timer = setInterval(() => { const t = Date.now(); ticks++; if (t - last > maxGap) maxGap = t - last; last = t }, 5)
  let value
  try { value = await fn() } finally { clearInterval(timer) }
  const end = Date.now()
  if (end - last > maxGap) maxGap = end - last
  return { ticks, maxGap, elapsed: end - t0, value }
}

async function buildFixtureStore(db, extra) {
  const mem = createMemory({}, { db, sessions: FIXTURES, logger: quiet, ...extra })
  await mem.init()
  await mem.ingest({ sinceDays: 3650, limit: 1000 })
  await mem.curate({ budgetMs: 60000 })
  return mem
}

test('storageWorker is opt-in: the default engine spawns no storage worker', async () => {
  assert.equal(resolveConfig({}).storageWorker, false)
  assert.equal(resolveConfig({ storageWorker: true }).storageWorker, true)
  const dir = tmpdir('weave-sw-')
  const mem = createMemory({}, { db: path.join(dir, 'store.sqlite'), logger: quiet })
  try {
    await mem.init()
    assert.equal(mem._storage, null, 'the in-process path stays the default')
  } finally {
    await mem.close()
    rm(dir)
  }
})

test('storageWorker: init, ingest and curate run in the worker and leave the same rows as the in-process path', async () => {
  const dir = tmpdir('weave-sw-parity-')
  const plain = await buildFixtureStore(path.join(dir, 'plain.sqlite'), {})
  const worker = await buildFixtureStore(path.join(dir, 'worker.sqlite'), { storageWorker: true })
  try {
    assert.ok(worker._storage instanceof StorageClient, 'the engine opened a storage client')
    assert.ok(worker._storage.worker instanceof Worker, 'and it owns a worker thread')
    assert.equal(worker._storageInit.ok, true)
    assert.equal(worker._storageInit.embedMode, worker.embedMode)
    assert.equal(worker.vectorReady, true)
    assert.equal(worker.degraded, false)

    const a = await plain.stats()
    const b = await worker.stats()
    assert.deepEqual(b.ftsHealth, a.ftsHealth)
    assert.equal(b.embedVersion, a.embedVersion)
    for (const k of ['spans', 'factsActive', 'factsPending', 'factsCold', 'nodes', 'edges', 'skills']) {
      assert.equal(b[k], a[k], `stats().${k} must match the in-process path`)
    }
    assert.ok(b.spans > 0 && b.factsActive > 0, 'the worker really wrote spans and facts')
    // the anchor sidecar the worker's anchor job wrote is on disk next to the store
    const anchors = await worker._storage.query('SELECT COUNT(DISTINCT span_key) c FROM span_anchor')
    assert.ok(Number(anchors[0].c) > 0)
    // and the read path still works off the main-thread connection
    const r = await worker.recall('只读 代码 审计')
    assert.ok(Array.isArray(r.hits))
  } finally {
    await plain.close()
    await worker.close()
    rm(dir)
  }
})

test('storage worker job: unknown jobs are refused, the stats job answers on the worker connection', async () => {
  const dir = tmpdir('weave-sw-job-')
  const client = await StorageClient.open({ path: path.join(dir, 'store.sqlite') })
  try {
    await assert.rejects(client.job('nope'), (e) => e instanceof StorageError && e.code === ERR.BAD_REQUEST)
    const out = await client.job('stats', { db: path.join(dir, 'store.sqlite') })
    assert.equal(typeof out.stats.spans, 'number')
    assert.deepEqual(out.stats.ftsHealth, { ftsRows: 0, actRows: 0, ok: true })
  } finally {
    await client.close()
    rm(dir)
  }
})

test('storageWorker: a heavy curate runs in the worker while main-thread timers keep firing', async () => {
  const dir = tmpdir('weave-sw-heavy-')
  const db = path.join(dir, 'store.sqlite')
  await seedHeavyStore(db, 8000).close()
  const mem = createMemory({}, { db, logger: quiet, storageWorker: true })
  try {
    await mem.init()
    assert.ok(mem._storage instanceof StorageClient)
    const res = await measure(() => mem.curate({ jobs: ['probe'], budgetMs: 60000 }))
    assert.ok(res.value && res.value.probe, 'the probe job reported a result')
    assert.ok(res.elapsed >= 80, `the probe job should take measurable time (was ${res.elapsed} ms)`)
    // If the job had run on the calling thread, no timer could have fired between t0 and the
    // result. Running it in the worker leaves the loop free.
    assert.ok(res.ticks >= 5, `main-thread timers kept firing during the job (ticks=${res.ticks}, elapsed=${res.elapsed} ms)`)
    assert.ok(res.maxGap < 100, `no long main-thread stall while the job ran (maxGap=${res.maxGap} ms)`)
  } finally {
    await mem.close()
    rm(dir)
  }
})

test('control: the same heavy curate on the calling thread blocks the event loop', async () => {
  const dir = tmpdir('weave-sw-control-')
  const db = path.join(dir, 'store.sqlite')
  await seedHeavyStore(db, 8000).close()
  const mem = createMemory({}, { db, logger: quiet })
  try {
    await mem.init()
    const res = await measure(() => mem.curate({ jobs: ['probe'], budgetMs: 60000 }))
    assert.ok(res.elapsed >= 80, `the probe job should take measurable time (was ${res.elapsed} ms)`)
    // No worker: the whole job runs between two timer ticks.
    assert.ok(res.maxGap >= res.elapsed / 2, `the in-process path blocks the loop (maxGap=${res.maxGap} of ${res.elapsed} ms)`)
  } finally {
    await mem.close()
    rm(dir)
  }
})
