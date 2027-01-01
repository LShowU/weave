// Phase 0 #7 — sidecar safety: rebuilds go through a temp file and an atomic swap; the live
// sidecar is fsynced before the transaction that records its bytes commits; a crash between the
// metadata commit and the swap is completed on the next open; offsets are never taken from a
// stale cached size.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { createMemory } from '../src/engine.js'
import { jobAnchors, ANCHOR_SCHEMA } from '../src/curator.js'
import { openMemoryDb, defaultDbPath } from '../src/db.js'
import * as store from '../src/anchor-store.js'
import { onEmbedCall } from '../src/embed.js'
import { tmpdir, rm, buildFixtureStore, quiet, sha256, FIXTURES } from './_helpers.mjs'

const tmpLeft = (dir) => fs.readdirSync(dir).filter((f) => f.includes('.tmp-'))

test('#7 resetAnchorStore builds into a temp file and swaps atomically — the live file is never truncated', () => {
  const dir = tmpdir()
  const live = path.join(dir, 'a-anchors.bin')
  fs.writeFileSync(live, Buffer.from('LIVE-V1'))
  const { tmp, epoch } = store.resetAnchorStore(live)
  assert.ok(fs.existsSync(tmp) && tmp !== live && tmp.includes(epoch))
  assert.deepEqual(store.appendAnchorBlob(live, Buffer.from('NEW')), { off: 0, len: 3 }, 'bytes go to the temp file')
  assert.equal(fs.readFileSync(live, 'utf8'), 'LIVE-V1', 'live untouched while building (the old code truncated it first)')
  const sealed = store.sealAnchorStore(live)
  assert.deepEqual(sealed, { tmp, bytes: 3, epoch })
  assert.equal(fs.readFileSync(live, 'utf8'), 'LIVE-V1', 'sealing alone does not publish')
  store.swapAnchorStore(live)
  assert.equal(fs.readFileSync(live, 'utf8'), 'NEW')
  assert.equal(fs.existsSync(tmp), false)
  // abort path: temp removed, live untouched
  store.resetAnchorStore(live)
  store.appendAnchorBlob(live, Buffer.from('XX'))
  store.abortAnchorStore(live)
  assert.equal(fs.readFileSync(live, 'utf8'), 'NEW')
  assert.equal(tmpLeft(dir).length, 0)
  store.closeAnchorStore(); rm(dir)
})

test('#7 incremental appends are fsynced before the transaction that records them commits', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), sessions: FIXTURES, logger: quiet })
  const events = []
  const db = mem.db
  const origExec = db.exec.bind(db)
  const origFsync = fs.fsyncSync
  db.exec = (sql) => { if (/^(BEGIN|COMMIT|ROLLBACK)/.test(sql.trim())) events.push(sql.trim()); return origExec(sql) }
  fs.fsyncSync = (fd) => { events.push('FSYNC'); return origFsync(fd) }
  try {
    await mem.init()
    await mem.ingest({ sinceDays: 3650, limit: 1000 })
    events.length = 0
    const r = await jobAnchors(mem, 60000)
    assert.ok(r.processed > 0, 'anchors were written')
    assert.deepEqual(events, ['BEGIN IMMEDIATE', 'FSYNC', 'COMMIT'], 'exactly one transaction, fsynced before COMMIT')
    const rows = store.loadAnchorRows(mem.db, mem.sidecarPath)
    assert.ok(rows.length === r.vecs && rows.every((x) => x.vec && x.vec.length > 0), 'every recorded offset resolves to a vector')
  } finally { fs.fsyncSync = origFsync; db.exec = origExec; mem.close(); rm(dir) }
})

test('#7 a full rebuild never exposes a truncated sidecar: live bytes stay intact until the atomic swap', async () => {
  const dir = tmpdir()
  const mem = await buildFixtureStore(path.join(dir, 'm.sqlite'))
  try {
    const live = mem.sidecarPath
    const before = sha256(fs.readFileSync(live))
    mem._setMeta('anchor_version', 'stale')
    let checks = 0
    onEmbedCall(() => { checks++; assert.equal(sha256(fs.readFileSync(live)), before, 'live sidecar intact while vectors are still being computed') })
    try { await mem._ensureAnchors('hash|' + ANCHOR_SCHEMA) } finally { onEmbedCall(null) }
    assert.ok(checks > 0, 'the rebuild embedded something')
    assert.notEqual(sha256(fs.readFileSync(live)), before, 'replaced — once, atomically')
    assert.equal(mem._meta('anchor_version'), 'hash|' + ANCHOR_SCHEMA)
    assert.equal(mem._meta('sidecar_epoch_state'), 'done')
    const rows = store.loadAnchorRows(mem.db, live)
    assert.ok(rows.length > 0 && rows.every((r) => r.vec), 'all anchors readable from the new file')
    assert.equal(tmpLeft(dir).length, 0, 'no temp file left behind')
  } finally { mem.close(); rm(dir) }
})

test('#7 crash after the metadata commit but before the swap: the temp is kept and the next open completes the swap', async () => {
  const dir = tmpdir()
  const dbPath = path.join(dir, 'm.sqlite')
  const mem = await buildFixtureStore(dbPath)
  const live = mem.sidecarPath
  const v1 = fs.readFileSync(live)
  mem._setMeta('anchor_version', 'stale')
  const origRename = fs.renameSync
  fs.renameSync = (a, b) => { if (String(a).includes('.tmp-')) throw new Error('simulated crash before swap'); return origRename(a, b) }
  try { await assert.rejects(mem._ensureAnchors('hash|' + ANCHOR_SCHEMA), /simulated crash/) } finally { fs.renameSync = origRename }
  assert.ok(fs.readFileSync(live).equals(v1), 'live is still the old file')
  assert.equal(mem._meta('sidecar_epoch_state'), 'pending', 'metadata committed, swap not done')
  assert.equal(tmpLeft(dir).length, 1, 'the temp file is kept for recovery, not deleted')
  mem.close()
  // the metadata already points into the new layout; a cold open must not serve the stale file as-is
  const mem2 = createMemory({}, { db: dbPath, sessions: FIXTURES, logger: quiet })
  try {
    assert.equal(mem2._meta('sidecar_epoch_state'), 'done')
    assert.equal(tmpLeft(dir).length, 0, 'temp renamed over live')
    assert.equal(fs.readFileSync(live).equals(v1), false, 'live replaced')
    const rows = store.loadAnchorRows(mem2.db, live)
    assert.ok(rows.length > 0 && rows.every((r) => r.vec))
  } finally { mem2.close(); rm(dir) }
})

test('#7 pending rebuild whose temp was lost: the metadata is invalidated for a later rebuild, not trusted blindly', () => {
  const dir = tmpdir()
  const db = openMemoryDb(path.join(dir, 'm.sqlite'))
  const live = store.anchorStorePath(path.join(dir, 'm.sqlite'))
  fs.writeFileSync(live, 'OLD')
  db.prepare("INSERT INTO meta(key,value) VALUES('anchor_version','something') ON CONFLICT(key) DO UPDATE SET value=excluded.value").run()
  store.recordAnchorEpoch(db, 'lost-epoch', 9999)
  const r = store.reconcileAnchorStore(db, live)
  assert.deepEqual(r, { state: 'recovered', action: 'invalidated' })
  assert.equal(db.prepare("SELECT value FROM meta WHERE key='anchor_version'").get().value, '', 'a healthy embedder will rebuild')
  assert.equal(db.prepare("SELECT value FROM meta WHERE key='sidecar_epoch_state'").get().value, 'done')
  assert.equal(store.reconcileAnchorStore(db, live).state, 'clean', 'idempotent')
  db.close(); rm(dir)
})

test('#7 append offsets come from the file, not a stale cached size (another writer grew the sidecar)', () => {
  const dir = tmpdir()
  const live = path.join(dir, 'x-anchors.bin')
  try {
    assert.deepEqual(store.appendAnchorBlob(live, Buffer.alloc(10)), { off: 0, len: 10 })   // opens the cached fd
    fs.appendFileSync(live, Buffer.alloc(5))                                                    // another process appends
    assert.deepEqual(store.appendAnchorBlob(live, Buffer.alloc(7)), { off: 15, len: 7 }, 'the stale cached size would have said 10')
    assert.equal(fs.statSync(live).size, 22)
  } finally { store.closeAnchorStore(); rm(dir) }
})

test('#7 path helpers: sidecar sits next to the store, default store lives under WEAVE_HOME', () => {
  assert.equal(store.anchorStorePath('C:/x/memory.sqlite'), 'C:/x/memory-anchors.bin')
  assert.equal(store.anchorStorePath('C:/x/other.db'), 'C:/x/other.db-anchors.bin')
  const dir = tmpdir()
  const prev = process.env.WEAVE_HOME
  process.env.WEAVE_HOME = dir
  try { assert.equal(defaultDbPath(), path.join(dir, 'memory.sqlite')) } finally { if (prev === undefined) delete process.env.WEAVE_HOME; else process.env.WEAVE_HOME = prev }
  rm(dir)
})
