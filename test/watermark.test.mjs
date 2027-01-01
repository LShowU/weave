// Phase 0 #4 — the watermark commits in the same transaction as its spans/facts, and the
// strength bump is idempotent under replay (a crash after the spans were written must not
// inflate strength when the same batch is projected again).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { createMemory } from '../src/engine.js'
import { projectSession, projectSessionAsync } from '../src/write.js'
import { openMemoryDb } from '../src/db.js'
import { inTransaction } from '../src/txn.js'
import { tmpdir, rm, memorySource, dialog, quiet, count } from './_helpers.mjs'

const POLICY = '以后提交前都跑 npm test，别跳过。'
const repeated = (n) => memorySource({ s1: dialog(Array.from({ length: n }, () => POLICY)) })

test('replay from an old watermark yields identical strengths: the +0.25 bump only fires on a newly inserted evidence row', () => {
  const dir = tmpdir()
  const db = openMemoryDb(path.join(dir, 'm.sqlite'))
  const src = repeated(3)
  const r1 = projectSession(db, src, 's1')
  assert.equal(r1.inserted, 1)
  assert.equal(r1.merged, 2)
  const card = db.prepare("SELECT id, strength FROM facts WHERE predicate='policy'").get()
  assert.equal(card.strength, 1.5, 'first projection: 1.0 + 0.25 + 0.25')
  assert.equal(count(db, 'fact_evidence', 'fact_id=' + card.id), 3)

  // simulate a lost watermark (crash before it was written): the same batch is projected again
  db.prepare("UPDATE watermark SET projected_max_seq=-1 WHERE session_id='s1'").run()
  const spansBefore = count(db, 'spans')
  const r2 = projectSession(db, src, 's1')
  assert.equal(r2.inserted, 0)
  assert.equal(r2.merged, 3, 'all three candidates still resolve to the existing card')
  assert.equal(+db.prepare('SELECT strength FROM facts WHERE id=?').get(card.id).strength, 1.5, 'replay must NOT inflate strength (the pre-fix behaviour was 2.25)')
  assert.equal(count(db, 'fact_evidence', 'fact_id=' + card.id), 3, 'INSERT OR IGNORE keeps the evidence set a set')
  assert.equal(count(db, 'spans'), spansBefore, 'spans are INSERT OR REPLACE: replay is a no-op')
  db.close(); rm(dir)
})

test('a genuinely new occurrence after a replay still bumps exactly once', () => {
  const dir = tmpdir()
  const db = openMemoryDb(path.join(dir, 'm.sqlite'))
  projectSession(db, repeated(3), 's1')
  db.prepare("UPDATE watermark SET projected_max_seq=-1 WHERE session_id='s1'").run()
  projectSession(db, repeated(3), 's1')                       // replay: no bump
  const next = memorySource({ s2: dialog([POLICY, '别的。']) })   // a fourth occurrence in another session
  const r = projectSession(db, next, 's2')
  assert.equal(r.merged, 1)
  assert.equal(+db.prepare("SELECT strength FROM facts WHERE predicate='policy'").get().strength, 1.75, '1.5 + 0.25 for the new evidence row only')
  db.close(); rm(dir)
})

test('crash simulation (async path, multi-batch): spans stay, watermark does not move, replay completes with identical strengths', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), logger: quiet })
  try {
    const N = 260   // > BATCH (200): two candidate batches
    const turns = Array.from({ length: N }, (_, i) => `以后都要先跑检查${i}再提交。`)
    const src = memorySource({ big: dialog(turns) })
    // let the first 200 card inserts through, then "crash" on the 201st (inside the last batch's transaction)
    const db = mem.db
    const orig = db.prepare.bind(db)
    let inserts = 0
    db.prepare = (sql) => {
      if (/INSERT INTO facts\(/.test(sql)) return { run(...a) { if (++inserts > 200) throw new Error('simulated crash'); return orig(sql).run(...a) } }
      return orig(sql)
    }
    await assert.rejects(projectSessionAsync(db, src, 'big'), /simulated crash/)
    db.prepare = orig
    assert.equal(inTransaction(db), false, 'the crashed batch was rolled back, nothing left open')
    assert.equal(count(db, 'spans'), N, 'spans batches committed before the crash are durable')
    assert.equal(count(db, 'facts'), 200, 'the crashed candidate batch is gone')
    assert.equal(count(db, 'watermark'), 0, 'the watermark is NOT written when its batch fails')

    // replay from the (absent) watermark: the committed 200 are recognised, the rest inserted, nothing inflated
    const r = await projectSessionAsync(db, src, 'big')
    assert.equal(r.inserted, 60)
    assert.equal(r.merged, 200)
    assert.equal(count(db, 'facts'), N)
    assert.equal(count(db, 'spans'), N, 'INSERT OR REPLACE: replay did not duplicate spans')
    const strengths = db.prepare('SELECT DISTINCT strength s FROM facts').all().map((x) => x.s)
    assert.deepEqual(strengths, [1.0], 'every card is at its first-projection strength')
    assert.equal(count(db, 'fact_evidence'), N, 'exactly one evidence row per card')
    const wm = db.prepare("SELECT projected_max_seq w FROM watermark WHERE session_id='big'").get()
    assert.equal(wm.w, N * 2 - 1, 'watermark now at the last event')
  } finally { mem.close(); rm(dir) }
})

test('every write-path statement runs inside a transaction, and the watermark is one of them', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), logger: quiet })
  try {
    const db = mem.db
    const orig = db.prepare.bind(db)
    const seen = { span: [], cand: [], wm: [] }
    db.prepare = (sql) => {
      const st = orig(sql)
      if (/INSERT OR REPLACE INTO spans/.test(sql)) return { run: (...a) => { seen.span.push(inTransaction(db)); return st.run(...a) } }
      if (/INSERT INTO facts\(/.test(sql)) return { run: (...a) => { seen.cand.push(inTransaction(db)); return st.run(...a) } }
      if (/INSERT INTO watermark/.test(sql)) return { run: (...a) => { seen.wm.push(inTransaction(db)); return st.run(...a) } }
      return st
    }
    const d = dialog(Array.from({ length: 3 }, () => POLICY))
    const src = memorySource({ a: d, b: d })
    await projectSessionAsync(db, src, 'a')
    projectSession(db, src, 'b')
    db.prepare = orig
    assert.ok(seen.span.length === 6 && seen.span.every(Boolean), 'span inserts: ' + seen.span.length + ' statements, all in txn')
    assert.deepEqual(seen.cand, [true], 'the one card insert (session b merges into a\'s card) runs in txn')
    assert.deepEqual(seen.wm, [true, true], 'the watermark UPSERT runs inside the transaction on both paths: ' + JSON.stringify(seen.wm))
    assert.equal(inTransaction(db), false)
  } finally { mem.close(); rm(dir) }
})

test('a session with nothing new still advances its watermark (write-back of a quiet session)', async () => {
  const dir = tmpdir()
  const db = openMemoryDb(path.join(dir, 'm.sqlite'))
  const r = await projectSessionAsync(db, memorySource({ quiet: [] }), 'quiet')
  assert.deepEqual([r.spans, r.candidates, r.toSeq], [0, 0, -1])
  assert.equal(count(db, 'watermark', "session_id='quiet'"), 1)
  assert.equal(Number(db.prepare("SELECT projected_max_seq FROM watermark WHERE session_id='quiet'").get().projected_max_seq), -1)
  db.close(); rm(dir)
})
