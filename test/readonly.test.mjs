// Phase 0 #5 — read-only open mode: no DDL, no migrations, every write refuses with a clear error,
// and the main database file is left byte-identical.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { createMemory, ReadOnlyError } from '../src/engine.js'
import { openMemoryDb } from '../src/db.js'
import { isReadOnly, withTxn } from '../src/txn.js'
import { tmpdir, rm, buildFixtureStore, quiet, sha256, count, FIXTURES, collectLogger } from './_helpers.mjs'

const QUERY = '迁移脚本放在哪里'

test('read-only: init / stats / recall / recallTool work; every write entry point throws "Weave is open read-only"; file untouched', async () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const w = await buildFixtureStore(db)
  w.close()
  const before = sha256(fs.readFileSync(db))
  const sidecar = db.replace(/\.sqlite$/, '') + '-anchors.bin'
  const sidecarBefore = sha256(fs.readFileSync(sidecar))

  const ro = createMemory({}, { db, readOnly: true, sessions: FIXTURES, logger: quiet })
  try {
    assert.equal(ro.readOnly, true)
    assert.equal(isReadOnly(ro.db), true)
    await ro.init()
    const s = await ro.stats()
    assert.ok(s.factsActive > 0 && s.readOnly === true)
    const r = await ro.recall(QUERY)
    assert.equal(typeof r.abstain, 'boolean')
    assert.ok(r.hits.length > 0, 'lexical recall still answers')
    const tool = await ro.recallTool({ query: QUERY, scope: 'memory' })
    assert.equal(Array.isArray(tool.hits), true)

    for (const [name, fn] of [
      ['curate', () => ro.curate()],
      ['ingestSession', () => ro.ingestSession('fixture-01-aurora')],
      ['ingest', () => ro.ingest({})],
      ['dedupFacts(apply)', () => ro.dedupFacts({ dryRun: false })],
    ]) {
      await assert.rejects(fn, (e) => e instanceof ReadOnlyError && e.message === 'Weave is open read-only', name + ' must refuse')
    }
    const dry = await ro.dedupFacts({ dryRun: true })
    assert.equal(typeof dry.groups, 'number', 'a dry-run report is a read: allowed')
    assert.equal(fs.existsSync(db + '.lock'), false, 'readers take no writer lock')
  } finally { ro.close() }
  assert.equal(sha256(fs.readFileSync(db)), before, 'main database file is byte-identical after a read-only session')
  assert.equal(sha256(fs.readFileSync(sidecar)), sidecarBefore, 'anchor sidecar untouched')
  assert.equal(fs.existsSync(db + '.lock'), false)
  rm(dir)
})

test('read-only: a mismatched corpus signature is healed in memory only — the read path writes nothing', async () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const w = await buildFixtureStore(db)
  w.close()
  // simulate a crashed half-maintenance: corpus tables wiped, signature stale
  const raw = new DatabaseSync(db)
  raw.exec('DELETE FROM corpus_df; DELETE FROM corpus_len;')
  raw.prepare("INSERT INTO meta(key,value) VALUES('corpus_sig','stale') ON CONFLICT(key) DO UPDATE SET value=excluded.value").run()
  const corpusSigBefore = raw.prepare("SELECT value FROM meta WHERE key='corpus_sig'").get().value
  raw.close()
  const ro = createMemory({}, { db, readOnly: true, sessions: FIXTURES, logger: quiet })
  try {
    await ro.init()
    const r = await ro.recall(QUERY)
    assert.equal(typeof r.abstain, 'boolean', 'recall completes on a stale corpus')
    assert.equal(count(ro.db, 'corpus_df'), 0, 'the heal is not persisted on a read-only connection')
    assert.equal(ro.db.prepare("SELECT value FROM meta WHERE key='corpus_sig'").get().value, corpusSigBefore)
    assert.equal(ro._bm25Stats && ro._bm25Stats.N > 0, true, 'statistics were computed in memory for this query')
  } finally { ro.close() }
  // and the read-write path does persist the heal (regression guard for the fix itself)
  const rw = createMemory({}, { db, readOnly: false, sessions: FIXTURES, logger: quiet })
  try {
    await rw.init()
    await rw.recall(QUERY)
    assert.ok(count(rw.db, 'corpus_df') > 0, 'corpus_df rebuilt in one transaction')
    assert.notEqual(rw.db.prepare("SELECT value FROM meta WHERE key='corpus_sig'").get().value, 'stale')
  } finally { rw.close() }
  rm(dir)
})

test('read-only: openMemoryDb on an empty file runs no DDL; on a missing file it refuses and creates nothing', () => {
  const dir = tmpdir()
  const empty = path.join(dir, 'empty.sqlite')
  fs.writeFileSync(empty, '')
  const db = openMemoryDb(empty, { readOnly: true })
  assert.equal(isReadOnly(db), true)
  assert.equal(db.prepare("SELECT COUNT(*) c FROM sqlite_master WHERE type='table'").get().c, 0, 'no tables were created')
  assert.throws(() => withTxn(db, () => {}), /Weave is open read-only/)
  assert.throws(() => db.prepare('SELECT value FROM meta').get(), /no such table/i, 'schema is not created for a read-only connection')
  db.close()
  assert.equal(fs.statSync(empty).size, 0, 'empty file left empty')
  const missing = path.join(dir, 'nope.sqlite')
  assert.throws(() => openMemoryDb(missing, { readOnly: true }), /not found/)
  assert.equal(fs.existsSync(missing), false)
  rm(dir)
})

test('read-only: the constructor and the online entry points tolerate a read-only store', async () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const w = await buildFixtureStore(db)
  w.close()
  const { logs, logger } = collectLogger()
  const ro = createMemory({}, { db, readOnly: true, sessions: FIXTURES, logger })
  try {
    await ro.init()
    assert.equal(logs.warn.filter((m) => /read-only/.test(m)).length, 0, 'nothing to warn about: versions already match')
    const online = ro.start()          // a host may still wire hooks against a read-only store
    assert.equal(typeof online.stop, 'function')
    await ro.stats(); await ro.recall(QUERY)
    assert.equal(fs.existsSync(db + '.lock'), false)
    await assert.rejects(ro.curate(), /Weave is open read-only/)
    ro.stop()
  } finally { ro.close() }
  rm(dir)
})
