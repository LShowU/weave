// Phase 0 #6 — never poison on model failure.
//
// The engine this project descends from reacted to a missing embedding model by re-embedding every
// card with hash vectors and truncating the anchor sidecar — with the weights absent that was the
// *default* outcome of running any maintenance script against a store built with the real model.
// Here: vectors and sidecar stay byte-identical, `degraded` is set once, the vector channels
// abstain, lexical recall keeps working, and vector-writing jobs skip. Hash vectors are only
// accepted on an empty store (or a store that is already hash).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { createMemory } from '../src/engine.js'
import { jobVerbatim, jobFinalize, jobAnchors, jobTriage, ANCHOR_SCHEMA } from '../src/curator.js'
import { tmpdir, rm, buildFixtureStore, sha256, count, FIXTURES, writeJsonlSessions, collectLogger, events, quiet } from './_helpers.mjs'

const REAL = 'bge:Xenova/bge-m3'
const QUERY = '迁移脚本放在哪里'

function snapshot(dbFile, sidecar) {
  const db = new DatabaseSync(dbFile, { readOnly: true })
  const h = []
  for (const r of db.prepare('SELECT id, embedding FROM facts ORDER BY id').all()) h.push(r.id + ':' + (r.embedding ? sha256(r.embedding) : 'null'))
  const anchors = db.prepare('SELECT COUNT(*) c FROM span_anchor').get().c
  const anchorRows = db.prepare('SELECT span_key, seq, off, len FROM span_anchor ORDER BY span_key, seq').all().map((r) => `${r.span_key}|${r.seq}|${r.off}|${r.len}`).join('\n')
  const ver = { embed: db.prepare("SELECT value FROM meta WHERE key='embed_version'").get()?.value, anchor: db.prepare("SELECT value FROM meta WHERE key='anchor_version'").get()?.value }
  db.close()
  return { facts: sha256(h.join('\n')), nFacts: h.length, anchors, anchorRows: sha256(anchorRows), sidecar: fs.existsSync(sidecar) ? sha256(fs.readFileSync(sidecar)) : 'absent', ver }
}

/** A store that looks like it was built with the real model: hash vectors on disk, but versioned as bge. */
async function realModelStore(dir) {
  const db = path.join(dir, 'real.sqlite')
  const mem = await buildFixtureStore(db)
  mem.close()
  const raw = new DatabaseSync(db)
  raw.prepare("INSERT INTO meta(key,value) VALUES('embed_version',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(REAL)
  raw.prepare("INSERT INTO meta(key,value) VALUES('anchor_version',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(REAL + '|' + ANCHOR_SCHEMA)
  raw.close()
  return db
}

test('empty store: hash vectors are allowed and stamped as the store\'s embed version', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'fresh.sqlite'), sessions: FIXTURES, logger: quiet })
  try {
    assert.equal(mem.degraded, false)
    await mem.init()
    assert.equal(mem.embedMode, 'hash')
    assert.equal(mem.vectorReady, true, 'nothing to be inconsistent with')
    assert.equal((await mem.stats()).embedVersion, 'hash')
    await mem.ingest({ sinceDays: 3650, limit: 1000 })
    await mem.curate({ budgetMs: 60000 })
    assert.equal(count(mem.db, 'facts', "embedding IS NOT NULL AND predicate='said'") > 0, true)
  } finally { mem.close() }
  rm(dir)
})

test('a hash store stays usable when the model is still unavailable (same version ⇒ not degraded)', async () => {
  const dir = tmpdir()
  const db = path.join(dir, 'hash.sqlite')
  const a = await buildFixtureStore(db)
  a.close()
  const b = createMemory({}, { db, sessions: FIXTURES, logger: quiet })
  try {
    await b.init()
    assert.equal(b.degraded, false)
    assert.equal(b.vectorReady, true)
  } finally { b.close() }
  rm(dir)
})

test('model failure on a real-model store: init() keeps every vector and the sidecar, sets degraded, logs once', async () => {
  const dir = tmpdir()
  const db = await realModelStore(dir)
  const sidecar = db.replace(/\.sqlite$/, '') + '-anchors.bin'
  const before = snapshot(db, sidecar)
  assert.ok(before.nFacts > 0 && before.anchors > 0, 'precondition: the store has vectors and anchors')

  const { logs, logger } = collectLogger()
  const mem = createMemory({}, { db, sessions: FIXTURES, logger })
  try {
    await mem.init()
    assert.equal(mem.embedMode, 'hash', 'the embedder itself fell back')
    assert.equal(mem.degraded, true)
    assert.equal(mem.vectorReady, false)
    assert.match(mem.degradedReason, /embedding model unavailable/)
    assert.equal(logs.warn.filter((m) => /embedding model unavailable/.test(m)).length, 1, 'logged exactly once')
    await mem.init()
    assert.equal(logs.warn.filter((m) => /embedding model unavailable/.test(m)).length, 1, 'still once after a second init()')

    const after = snapshot(db, sidecar)
    assert.deepEqual(after.ver, before.ver, 'embed_version / anchor_version untouched')
    assert.equal(after.facts, before.facts, 'every card vector byte-identical')
    assert.equal(after.anchorRows, before.anchorRows, 'span_anchor metadata untouched')
    assert.equal(after.anchors, before.anchors)
    assert.equal(after.sidecar, before.sidecar, 'sidecar byte-identical (the old code truncated it here)')
    assert.equal((await mem.stats()).degraded, true)
  } finally { mem.close() }
  rm(dir)
})

test('degraded recall: vector channels abstain, lexical channels answer, result is flagged', async () => {
  const dir = tmpdir()
  const db = await realModelStore(dir)
  const mem = createMemory({}, { db, sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    const r = await mem.recall(QUERY)
    assert.equal(r.degraded, true)
    assert.equal(typeof r.abstain, 'boolean')
    assert.ok(r.hits.length > 0, 'lexical channel still ranks cards')
    assert.equal(r.channels.S.length, 0, 'S (card vectors) abstains')
    assert.equal(r.channels.E.length, 0, 'E (anchor vectors) abstains')
    assert.ok(r.channels.A.length > 0, 'A (lexical) works')
    assert.deepEqual(await mem.recallCold(QUERY, 5), [], 'cold-card vector scan abstains')
    await mem.precomputeQueries([QUERY])
    assert.equal(mem.vecCache.get(QUERY), null, 'no query vector is produced in degraded mode')
  } finally { mem.close() }
  rm(dir)
})

test('degraded curator: finalize / anchors / hub-detection skip, verbatim runs without embedding, nothing poisons', async () => {
  const dir = tmpdir()
  const db = await realModelStore(dir)
  const sidecar = db.replace(/\.sqlite$/, '') + '-anchors.bin'
  const before = snapshot(db, sidecar)
  // a brand-new session with a long user turn → pending candidates and an anchor-less span after ingest
  const sdir = writeJsonlSessions(path.join(dir, 'extra'), {
    'extra-1': [
      { ts: Date.UTC(2026, 2, 1), kind: 'user', text: '新的部署流程要求先在预发环境跑一遍完整的回归测试再上线，以后上线前都要先跑回归测试。' },
      { ts: Date.UTC(2026, 2, 1) + 1000, kind: 'assistant', text: '明白。' },
    ],
  })
  const mem = createMemory({}, { db, sessions: sdir, logger: quiet })
  try {
    await mem.init()
    assert.equal(mem.degraded, true)
    const ing = await mem.ingest({ sinceDays: 3650, limit: 1000 })
    assert.equal(ing.sessions >= 1, true, 'the new session was projected: ' + JSON.stringify(ing))
    assert.equal(count(mem.db, 'facts', "session_id='extra-1' AND status='pending'") > 0, true, 'write path produced candidates')

    const anchors = await jobAnchors(mem, 60000)
    assert.equal(anchors.skipped, 'embed degraded')
    assert.equal(count(mem.db, 'span_anchor', "span_key LIKE 'extra-1:%'"), 0, 'no anchor vector written')
    const fin = await jobFinalize(mem, 60000)
    assert.equal(fin.skipped, 'embed degraded')
    assert.equal(count(mem.db, 'facts', "session_id='extra-1' AND status='pending'") > 0, true, 'candidates wait for the embedder')
    const tri = await jobTriage(mem, { force: true })
    assert.equal(tri.hubSkipped, 'embed degraded')
    assert.equal(tri.processed > 0, true, 'the lexical (boilerplate) half still runs')
    const vb = await jobVerbatim(mem, {})
    assert.equal(vb.error, undefined)
    assert.equal(count(mem.db, 'facts', "predicate='said' AND session_id='extra-1'"), 0, 'no anchor ⇒ no verbatim card for the new event (the designed precondition)')
    assert.equal(count(mem.db, 'facts', "embedding IS NOT NULL AND session_id='extra-1'"), 0, 'not a single new vector was written while degraded')

    const after = snapshot(db, sidecar)
    assert.equal(after.sidecar, before.sidecar, 'sidecar still untouched')
    assert.deepEqual(after.ver, before.ver)
  } finally { mem.close() }
  rm(dir)
})

test('degraded verbatim: given an anchored event, the said card is written with a NULL embedding (filled in later by the backfill)', async () => {
  const dir = tmpdir()
  const db = await realModelStore(dir)
  // open a gap: delete one said card whose utterance is unique in the store (so write-time dedup cannot
  // attach the event to a twin card from another session) together with its evidence, keeping the anchor
  const raw = new DatabaseSync(db)
  const row = raw.prepare(`
    SELECT f.id, f.session_id, f.start_seq FROM facts f
    WHERE f.predicate='said' AND f.status='active'
      AND (SELECT COUNT(*) FROM facts g WHERE g.predicate='said' AND g.object=f.object)=1
      AND EXISTS (SELECT 1 FROM span_anchor a WHERE a.span_key = f.session_id || ':' || f.start_seq)
    ORDER BY f.id LIMIT 1`).get()
  assert.ok(row, 'precondition: a uniquely-worded anchored event exists')
  raw.prepare('DELETE FROM facts WHERE id=?').run(row.id)
  raw.prepare('DELETE FROM fact_evidence WHERE fact_id=?').run(row.id)
  raw.close()
  const mem = createMemory({}, { db, sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    assert.equal(mem.degraded, true)
    const maxId = Number(mem.db.prepare('SELECT COALESCE(MAX(id),0) m FROM facts').get().m)
    const vb = await jobVerbatim(mem, {})
    assert.ok(vb.made >= 1, 'verbatim ran: ' + JSON.stringify({ candidates: vb.candidates, made: vb.made }))
    const card = mem.db.prepare("SELECT embedding FROM facts WHERE predicate='said' AND session_id=? AND start_seq=?").get(row.session_id, row.start_seq)
    assert.ok(card, 'said card exists for the gap')
    assert.equal(card.embedding, null, '…with NO embedding: hash vectors never enter a real-model store')
    const fresh = mem.db.prepare("SELECT COUNT(*) c FROM facts WHERE id>? AND predicate='said'").get(maxId).c
    const freshNull = mem.db.prepare("SELECT COUNT(*) c FROM facts WHERE id>? AND predicate='said' AND embedding IS NULL").get(maxId).c
    assert.ok(fresh > 0)
    assert.equal(freshNull, fresh, 'every said card written while degraded carries a NULL embedding')
  } finally { mem.close() }
  rm(dir)
})

test('degraded init() does not rebuild anchors either (the old data-destruction path)', async () => {
  const dir = tmpdir()
  const db = await realModelStore(dir)
  const sidecar = db.replace(/\.sqlite$/, '') + '-anchors.bin'
  const raw = new DatabaseSync(db)
  raw.prepare("UPDATE meta SET value='out-of-date' WHERE key='anchor_version'").run()   // pretend the index must be rebuilt
  raw.close()
  const before = snapshot(db, sidecar)
  const { logs, logger } = collectLogger()
  const mem = createMemory({}, { db, sessions: FIXTURES, logger })
  try {
    await mem.init()
    assert.equal(mem.degraded, true)
    assert.ok(logs.warn.some((m) => /anchor index not rebuilt/.test(m)))
    const after = snapshot(db, sidecar)
    assert.equal(after.anchors, before.anchors, 'span_anchor rows not deleted')
    assert.equal(after.sidecar, before.sidecar, 'sidecar not truncated')
    assert.equal(after.ver.anchor, 'out-of-date', 'version left alone so a healthy embedder rebuilds later')
  } finally { mem.close() }
  rm(dir)
})
