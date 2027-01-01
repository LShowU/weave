// Phase 2 foundation: the single-owner storage worker.
//   · the main thread holds no DatabaseSync; SQL runs in a worker thread
//   · tx is the only write path (query goes through a read-only connection)
//   · one transaction = one seq bump; errors roll back completely; expectSeq guards staleness
//   · FIFO write queue, snapshots with transferred buffers, intent overlay, checkpoint, lock
//   · a dead worker rejects instead of hanging, and a slow query does not block the main loop
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { Worker } from 'node:worker_threads'
import { StorageClient, StorageError } from '../src/storage/client.js'
import { ERR, PROTOCOL_VERSION, OPS, encodeError } from '../src/storage/protocol.js'
import { Snapshot, IntentOverlay } from '../src/storage/snapshot.js'
import { tmpdir, rm } from './_helpers.mjs'

const HEAVY = 'WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 2500000) SELECT count(*) AS n FROM c'

async function openStore(prefix = 'weave-storage-', opts = {}) {
  const dir = tmpdir(prefix)
  const db = path.join(dir, 'store.sqlite')
  const client = await StorageClient.open({ path: db, ...opts })
  return { dir, db, client }
}

test('storage client source never imports node:sqlite (the worker owns the only connection)', () => {
  for (const f of ['client.js', 'snapshot.js', 'protocol.js']) {
    const src = fs.readFileSync(new URL(`../src/storage/${f}`, import.meta.url), 'utf8')
    assert.ok(!/from ['"]node:sqlite['"]/.test(src), `${f} must not import node:sqlite`)
    assert.ok(!/new\s+DatabaseSync/.test(src), `${f} must not construct a DatabaseSync`)
  }
  const workerSrc = fs.readFileSync(new URL('../src/storage/worker.js', import.meta.url), 'utf8')
  assert.match(workerSrc, /openMemoryDb/)
  assert.equal(PROTOCOL_VERSION, 1)
})

test('open: worker applies the Weave schema, starts at seq 0, and answers queries', async () => {
  const { dir, client } = await openStore()
  try {
    assert.equal(client.schemaVersion, 5)
    assert.equal(client.seq, 0)
    assert.equal(client.readOnly, false)
    assert.ok(client.worker instanceof Worker)
    const rows = await client.query("SELECT value FROM meta WHERE key='schema_version'")
    assert.equal(rows[0].value, '5')
    const tables = await client.query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    const names = tables.map((r) => r.name)
    for (const t of ['facts', 'spans', 'meta', 'edges', 'watermark', 'facts_fts']) assert.ok(names.includes(t), t)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('tx: statements commit atomically, bump storage_seq once, and report changes', async () => {
  const { dir, client } = await openStore()
  try {
    const r1 = await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT NOT NULL)'])
    assert.equal(r1.seq, 1)
    const r2 = await client.tx([
      { sql: 'INSERT INTO t(id, v) VALUES (?, ?)', params: [1, 'a'] },
      { sql: 'INSERT INTO t(id, v) VALUES (?, ?)', params: [2, 'b'] },
      { sql: "INSERT INTO t(id, v) VALUES (?, ?)", params: [3, 'c'] },
    ])
    assert.equal(r2.seq, 2)
    assert.equal(r2.changes, 3)
    assert.equal(client.seq, 2)
    const rows = await client.query('SELECT id, v FROM t ORDER BY id')
    assert.deepEqual(rows.map((x) => [x.id, x.v]), [[1, 'a'], [2, 'b'], [3, 'c']])
    // string statements are accepted as { sql }
    const r3 = await client.tx(["UPDATE t SET v='z' WHERE id=2"])
    assert.equal(r3.seq, 3)
    assert.equal(r3.changes, 1)
    const seqRow = await client.query("SELECT value FROM meta WHERE key='storage_seq'")
    assert.equal(seqRow[0].value, '3')
  } finally {
    await client.close()
    rm(dir)
  }
})

test('tx: a failing statement rolls the whole transaction back (no partial writes, no seq bump)', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)'])
    await client.tx([{ sql: 'INSERT INTO t(id, v) VALUES (1, ?)', params: ['one'] }])
    await assert.rejects(
      client.tx([
        { sql: 'INSERT INTO t(id, v) VALUES (2, ?)', params: ['two'] },
        { sql: 'INSERT INTO t(id, v) VALUES (1, ?)', params: ['duplicate pk'] }, // fails
        { sql: 'INSERT INTO t(id, v) VALUES (3, ?)', params: ['three'] },
      ]),
      (e) => e instanceof StorageError && e.code === ERR.SQLITE,
    )
    assert.equal(client.seq, 2) // table + first insert; the failed tx did not bump it
    const rows = await client.query('SELECT id FROM t ORDER BY id')
    assert.deepEqual(rows.map((r) => r.id), [1])
    const seqRow = await client.query("SELECT value FROM meta WHERE key='storage_seq'")
    assert.equal(seqRow[0].value, '2')
    // the connection is still usable after the rollback
    const ok = await client.tx([{ sql: 'INSERT INTO t(id, v) VALUES (4, ?)', params: ['four'] }])
    assert.equal(ok.seq, 3)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('tx: expectSeq rejects a stale writer without touching anything', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY)']) // seq 1
    await assert.rejects(
      client.tx(['INSERT INTO t(id) VALUES (1)'], { expectSeq: 0 }),
      (e) => e instanceof StorageError && e.code === ERR.STALE,
    )
    assert.equal(client.seq, 1)
    assert.deepEqual(await client.query('SELECT COUNT(*) AS c FROM t'), [{ c: 0 }])
    const ok = await client.tx(['INSERT INTO t(id) VALUES (1)'], { expectSeq: 1 })
    assert.equal(ok.seq, 2)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('query runs on a read-only connection: SQLite itself refuses writes outside tx', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY)']) // seq 1
    await assert.rejects(
      client.query('INSERT INTO t(id) VALUES (1)'),
      (e) => e instanceof StorageError && e.code === ERR.READ_ONLY,
    )
    assert.equal(client.seq, 1)
    assert.deepEqual(await client.query('SELECT COUNT(*) AS c FROM t'), [{ c: 0 }])
  } finally {
    await client.close()
    rm(dir)
  }
})

test('read-only client: queries work, tx is refused, a missing store is an error not a creation', async () => {
  const { dir, db, client } = await openStore()
  await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY)'])
  await client.tx(['INSERT INTO t(id) VALUES (7)'])
  const seq = client.seq
  await client.close()

  const ro = await StorageClient.open({ path: db, readOnly: true })
  try {
    assert.equal(ro.readOnly, true)
    assert.equal(ro.seq, seq)
    assert.deepEqual(await ro.query('SELECT id FROM t'), [{ id: 7 }])
    await assert.rejects(ro.tx(['INSERT INTO t(id) VALUES (8)']), (e) => e instanceof StorageError && e.code === ERR.READ_ONLY)
    await assert.rejects(ro.checkpoint('PASSIVE'), (e) => e instanceof StorageError && e.code === ERR.READ_ONLY)
    assert.equal(fs.existsSync(db + '.lock'), false, 'a reader takes no lock')
  } finally {
    await ro.close()
  }
  await assert.rejects(
    StorageClient.open({ path: path.join(dir, 'nope.sqlite'), readOnly: true }),
    (e) => e instanceof StorageError && e.code === ERR.NOT_FOUND,
  )
  assert.equal(fs.existsSync(path.join(dir, 'nope.sqlite')), false)
  rm(dir)
})

test('seq is durable: reopening the store continues from the last storage_seq', async () => {
  const { dir, db, client } = await openStore()
  await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY)'])
  await client.tx(['INSERT INTO t(id) VALUES (1)'])
  await client.tx(['INSERT INTO t(id) VALUES (2)'])
  assert.equal(client.seq, 3)
  await client.close()

  const again = await StorageClient.open({ path: db })
  try {
    assert.equal(again.seq, 3, 'seq survives close/reopen')
    const r = await again.tx(['INSERT INTO t(id) VALUES (3)'])
    assert.equal(r.seq, 4)
    assert.deepEqual((await again.query('SELECT id FROM t ORDER BY id')).map((x) => x.id), [1, 2, 3])
  } finally {
    await again.close()
    rm(dir)
  }
})

test('concurrent tx calls run in FIFO order and get strictly increasing seqs', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE q (n INTEGER PRIMARY KEY)'])
    const base = client.seq
    const pending = []
    for (let i = 0; i < 30; i++) {
      pending.push(client.tx([{ sql: 'INSERT INTO q(n) VALUES (?)', params: [i] }]))
    }
    const results = await Promise.all(pending)
    assert.deepEqual(results.map((r) => r.seq), Array.from({ length: 30 }, (_, i) => base + 1 + i))
    assert.equal(client.seq, base + 30)
    const rows = await client.query('SELECT n FROM q ORDER BY rowid')
    assert.deepEqual(rows.map((r) => r.n), Array.from({ length: 30 }, (_, i) => i))
    // a failed tx in the middle of the queue does not block the ones behind it
    const mixed = await Promise.allSettled([
      client.tx([{ sql: 'INSERT INTO q(n) VALUES (?)', params: [100] }]),
      client.tx([{ sql: 'INSERT INTO q(n) VALUES (?)', params: [100] }]), // duplicate pk
      client.tx([{ sql: 'INSERT INTO q(n) VALUES (?)', params: [101] }]),
    ])
    assert.equal(mixed[0].status, 'fulfilled')
    assert.equal(mixed[1].status, 'rejected')
    assert.equal(mixed[2].status, 'fulfilled')
    assert.equal(mixed[2].value.seq, mixed[0].value.seq + 1, 'the failed tx spent no seq: only commits bump it')
  } finally {
    await client.close()
    rm(dir)
  }
})

test('export: named queries return a Snapshot at the committed seq with transferred BLOB buffers', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE blobs (k TEXT PRIMARY KEY, b BLOB, n INTEGER)'])
    const payload = new Uint8Array([0, 1, 2, 250, 251, 252, 253, 254, 255])
    await client.tx([
      { sql: 'INSERT INTO blobs(k, b, n) VALUES (?, ?, ?)', params: ['a', payload, 1] },
      { sql: 'INSERT INTO blobs(k, b, n) VALUES (?, ?, ?)', params: ['b', null, 2] },
      { sql: 'INSERT INTO blobs(k, b, n) VALUES (?, ?, ?)', params: ['c', new Uint8Array([9]), 3] },
    ])
    const seqBefore = client.seq
    const snap = await client.export({
      blobs: { sql: 'SELECT k, b, n FROM blobs ORDER BY k' },
      count: { sql: 'SELECT COUNT(*) AS c FROM blobs' },
    })
    assert.ok(snap instanceof Snapshot)
    assert.equal(snap.seq, seqBefore)
    assert.equal(snap.seq, client.seq)
    const rows = snap.rows('blobs')
    assert.deepEqual(rows.map((r) => r.k), ['a', 'b', 'c'])
    assert.ok(rows[0].b instanceof Uint8Array)
    assert.deepEqual([...rows[0].b], [...payload])
    assert.equal(rows[1].b, null)
    assert.deepEqual([...rows[2].b], [9])
    assert.deepEqual(snap.rows('count'), [{ c: 3 }])
    assert.deepEqual(snap.rows('not-exported'), [])
    // the exported bytes are independent copies: mutating the snapshot never touches the store
    rows[0].b[0] = 77
    const fresh = await client.export({ blobs: { sql: "SELECT b FROM blobs WHERE k='a'" } })
    assert.equal(fresh.rows('blobs')[0].b[0], 0)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('atLeast + IntentOverlay: read-your-writes across the window between tx and the next snapshot', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)'])
    const queries = { kv: { sql: 'SELECT k, v FROM kv ORDER BY k' } }
    const snap0 = await client.export(queries)
    assert.equal(snap0.seq, 1)

    const r = await client.tx([{ sql: "INSERT INTO kv(k, v) VALUES ('a', '1')" }]) // seq 2
    // the snapshot the reader still holds is stale; the overlay covers the gap
    assert.equal(snap0.rows('kv').length, 0)
    client.intent.set('kv:count', 1, r.seq)
    assert.equal(client.intent.get('kv:count', snap0.seq).value, 1)
    assert.equal(client.intent.get('kv:count', r.seq), undefined, 'an intent is invisible to a snapshot that already has it')

    const snap1 = await client.atLeast(r.seq, queries)
    assert.equal(snap1.seq, r.seq)
    assert.deepEqual(snap1.rows('kv'), [{ k: 'a', v: '1' }])
    assert.equal(client.intent.size, 0, 'adopting a snapshot at seq resolves the intents it reflects')
    // already new enough: no extra export, same snapshot object
    assert.equal(await client.atLeast(r.seq, queries), snap1)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('IntentOverlay: newest seq wins, older writes never overwrite, resolveUpTo and delete work', () => {
  const o = new IntentOverlay()
  o.set('a', 1, 5)
  o.set('a', 2, 3) // older seq: ignored
  assert.equal(o.get('a', 4).value, 1)
  assert.equal(o.get('a', 5), undefined)
  o.set('a', 3, 7)
  assert.equal(o.get('a', 4).value, 3)
  assert.equal(o.get('a', 4).seq, 7)
  o.set('b', 'x', 6)
  assert.equal(o.size, 2)
  o.resolveUpTo(6)
  assert.equal(o.get('b', 4), undefined)
  assert.equal(o.get('a', 4).value, 3)
  o.delete('a')
  assert.equal(o.size, 0)
  assert.equal(o.get('missing', 0), undefined)
})

test('checkpoint runs in the worker and reports the WAL state', async () => {
  const { dir, client } = await openStore()
  try {
    await client.tx(['CREATE TABLE t (id INTEGER PRIMARY KEY, pad TEXT)'])
    for (let i = 0; i < 20; i++) {
      await client.tx([{ sql: 'INSERT INTO t(id, pad) VALUES (?, ?)', params: [i, 'x'.repeat(200)] }])
    }
    const res = await client.checkpoint('PASSIVE')
    assert.equal(typeof res.busy, 'number')
    assert.equal(typeof res.log, 'number')
    assert.equal(typeof res.checkpointed, 'number')
    assert.equal(res.busy, 0)
    await assert.rejects(client.checkpoint('BOGUS'), (e) => e instanceof StorageError && e.code === ERR.BAD_REQUEST)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('single-writer lock: a second writer is refused with EBUSY; closing releases the lock', async () => {
  const { dir, db, client } = await openStore()
  try {
    assert.ok(fs.existsSync(db + '.lock'))
    await assert.rejects(
      StorageClient.open({ path: db }),
      (e) => e instanceof StorageError && e.code === ERR.BUSY,
    )
    // readers do not take the lock and can read while a writer holds it
    const ro = await StorageClient.open({ path: db, readOnly: true })
    assert.deepEqual(await ro.query('SELECT 1 AS one'), [{ one: 1 }])
    await ro.close()
  } finally {
    await client.close()
  }
  assert.equal(fs.existsSync(db + '.lock'), false)
  const again = await StorageClient.open({ path: db })
  await again.close()
  rm(dir)
})

test('a dead worker rejects pending and later requests instead of hanging', async () => {
  const { dir, db, client } = await openStore()
  try {
    const inflight = client.query(HEAVY)
    const p2 = client.query('SELECT 1 AS one')
    await new Promise((r) => setTimeout(r, 5))
    await client.worker.terminate()
    await assert.rejects(inflight, (e) => e instanceof StorageError && e.code === ERR.UNAVAILABLE)
    await assert.rejects(p2, (e) => e instanceof StorageError && e.code === ERR.UNAVAILABLE)
    await assert.rejects(client.query('SELECT 1'), (e) => e instanceof StorageError && e.code === ERR.UNAVAILABLE)
    await assert.rejects(client.tx(['INSERT INTO nowhere VALUES (1)']), (e) => e instanceof StorageError && e.code === ERR.UNAVAILABLE)
    assert.equal(fs.existsSync(db + '.lock'), true, 'the lock is still held until close()')
  } finally {
    await client.close() // must not throw even though the worker is gone
  }
  assert.equal(fs.existsSync(db + '.lock'), false)
  rm(dir)
})

test('a slow query runs in the worker while the main thread keeps ticking', async () => {
  const { dir, client } = await openStore()
  try {
    let ticks = 0
    const timer = setInterval(() => { ticks++ }, 10)
    const t0 = Date.now()
    const rows = await client.query(HEAVY)
    const elapsed = Date.now() - t0
    clearInterval(timer)
    assert.deepEqual(rows, [{ n: 2500000 }])
    assert.ok(elapsed >= 80, `heavy query should take measurable time (was ${elapsed} ms)`)
    // If the query had run synchronously on the main thread, no timer could have fired
    // between t0 and the result. Running in the worker leaves the loop free.
    assert.ok(ticks >= 5, `main-thread timers kept firing during the query (ticks=${ticks}, elapsed=${elapsed} ms)`)
  } finally {
    await client.close()
    rm(dir)
  }
})

test('protocol error mapping classifies the common failures', () => {
  assert.equal(encodeError(new Error('Weave: database not found: /x')).code, ERR.NOT_FOUND)
  assert.equal(encodeError(new Error('attempt to write a readonly database')).code, ERR.READ_ONLY)
  assert.equal(encodeError(Object.assign(new Error('x'), { code: ERR.STALE })).code, ERR.STALE)
  assert.equal(encodeError(new Error('UNIQUE constraint failed: t.id')).code, ERR.SQLITE)
  assert.equal(OPS.TX, 'tx')
  assert.equal(ERR.UNAVAILABLE, 'EUNAVAILABLE')
})
