// Converted from the private verify-store script (integrity + ledger health of the memory store),
// run on a store built from the committed fixtures.
// ① integrity_check  ② FTS5 self-check  ③ ledger: core tables non-empty and the span→fact chain is closed
// ④ size/WAL: after a clean close no WAL/SHM remains and the lock file is gone (replaces the live-WAL
//    growth sentinel, which only made sense against a long-running host).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { buildFixtureStore, tmpdir, rm } from './_helpers.mjs'
import { lockPath } from '../src/lock.js'

let dir, dbPath, mem
test.before(async () => { dir = tmpdir('weave-store-'); dbPath = path.join(dir, 'mem.sqlite'); mem = await buildFixtureStore(dbPath) })
test.after(() => { try { mem?.close() } catch {} rm(dir) })

test('store ①: PRAGMA integrity_check passes on the live handle and on a fresh read-only open', () => {
  assert.equal(mem.db.prepare('PRAGMA integrity_check').get().integrity_check, 'ok')
  const ro = new DatabaseSync(dbPath, { readOnly: true })
  try { assert.equal(ro.prepare('PRAGMA integrity_check').get().integrity_check, 'ok') } finally { ro.close() }
})

test('store ②: FTS5 integrity-check passes (index and content agree)', () => {
  // the FTS5 'integrity-check' command is issued as a special INSERT, which SQLite only allows on a writable handle
  assert.doesNotThrow(() => mem.db.prepare("INSERT INTO facts_fts(facts_fts) VALUES('integrity-check')").run())
  const ro = new DatabaseSync(dbPath, { readOnly: true })
  try {
    assert.equal(ro.prepare("SELECT COUNT(*) c FROM facts_fts WHERE facts_fts MATCH '迁移'").get().c > 0, true, 'the index actually answers')
  } finally { ro.close() }
})

test('store ③: ledger — core tables non-empty, no dangling evidence, no active-and-superseded card', () => {
  const db = mem.db
  const n = (sql) => Number(db.prepare(sql).get().c)
  const counts = { facts: n('SELECT COUNT(*) c FROM facts'), spans: n('SELECT COUNT(*) c FROM spans'), evidence: n('SELECT COUNT(*) c FROM fact_evidence'), anchors: n('SELECT COUNT(*) c FROM span_anchor'), watermark: n('SELECT COUNT(*) c FROM watermark') }
  for (const [k, v] of Object.entries(counts)) assert.ok(v > 0, k + ' is empty')
  assert.equal(n('SELECT COUNT(*) c FROM fact_evidence e LEFT JOIN facts f ON f.id = e.fact_id WHERE f.id IS NULL'), 0, 'dangling evidence')
  assert.equal(n("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NOT NULL"), 0, 'active card that is also superseded')
  assert.equal(n('SELECT COUNT(*) c FROM facts WHERE superseded_by IS NOT NULL AND superseded_by NOT IN (SELECT id FROM facts)'), 0, 'superseded_by points at a missing card')
  // the evidence chain is closed at the span end too (when the evidence names a span)
  assert.equal(n('SELECT COUNT(*) c FROM fact_evidence e WHERE e.session_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM spans s WHERE s.session_id = e.session_id AND s.start_seq = e.start_seq)'), 0, 'evidence points at a span that does not exist')
  // every active non-NOOP card is in the lexical index and the BM25 corpus
  assert.equal(n("SELECT COUNT(*) c FROM facts f WHERE f.status='active' AND f.op<>'NOOP' AND NOT EXISTS (SELECT 1 FROM facts_fts t WHERE t.rowid = f.id)"), 0, 'active card missing from FTS')
  assert.equal(n("SELECT COUNT(*) c FROM facts f WHERE f.status='active' AND f.superseded_by IS NULL AND NOT EXISTS (SELECT 1 FROM corpus_len l WHERE l.fact_id = f.id)"), 0, 'active card missing from the BM25 corpus')
  // watermark consistency: every projected session has exactly one row with a sane high-water mark
  const wm = db.prepare('SELECT session_id, projected_max_seq FROM watermark').all()
  assert.equal(wm.length, counts.watermark)
  for (const w of wm) {
    assert.ok(Number(w.projected_max_seq) >= 0)
    assert.ok(n(`SELECT COUNT(*) c FROM spans WHERE session_id='${w.session_id}' AND start_seq<=${Number(w.projected_max_seq)}`) > 0, 'watermark session has spans')
  }
  assert.ok(wm.length >= 15, 'most fixture sessions were projected: ' + wm.length)
  // nothing is projected past its high-water mark (the watermark is written in the same transaction as the spans)
  assert.equal(n('SELECT COUNT(*) c FROM spans s JOIN watermark w ON w.session_id = s.session_id WHERE s.start_seq > w.projected_max_seq'), 0)
})

test('store ③: every anchor row resolves to bytes inside the sidecar', () => {
  const rows = mem.db.prepare('SELECT off, len FROM span_anchor').all()
  const size = fs.statSync(mem.sidecarPath).size
  for (const r of rows) assert.ok(Number(r.off) >= 0 && Number(r.off) + Number(r.len) <= size, `anchor ${r.off}+${r.len} beyond sidecar ${size}`)
})

test('store ④: after close, no WAL / SHM / lock / temp file is left behind', () => {
  mem.close()
  const left = fs.readdirSync(dir)
  assert.deepEqual(left.sort(), ['mem-anchors.bin', 'mem.sqlite'], 'files left: ' + left.join(', '))
  assert.ok(fs.statSync(dbPath).size > 100 * 1024, 'store has content')
  const ro = new DatabaseSync(dbPath, { readOnly: true })
  try { assert.equal(ro.prepare('PRAGMA integrity_check').get().integrity_check, 'ok') } finally { ro.close() }
  assert.equal(fs.existsSync(lockPath(dbPath)), false)
})
