// Phase 0 #1 #2 #3 — curator jobs and the transaction guard.
//   #2 jobVerbatim: every embedText happens outside any transaction; the apply phase is one transaction.
//   #3 jobFinalize: one transaction per card; a crash mid-card leaves the card pending, never half-promoted.
//   #1 jobTriage / jobGraph: a throw inside a batch rolls back and leaves no open transaction (the
//      old code opened BEGIN on an empty table and never committed it).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { createMemory } from '../src/engine.js'
import { jobVerbatim, jobFinalize, jobAnchors, jobTriage, jobGraph, runCurator } from '../src/curator.js'
import { inTransaction, withTxn } from '../src/txn.js'
import { pruneStaleFts } from '../src/db.js'
import { onEmbedCall } from '../src/embed.js'
import { tmpdir, rm, quiet, failOn, count, FIXTURES } from './_helpers.mjs'

/** Record, on every embed call, whether a transaction is open on this connection. The observer hook
 *  swallows exceptions by design, so violations are collected and asserted afterwards. */
function guardEmbeds(mem) {
  const db = mem.db
  const state = { calls: 0, violations: [] }
  onEmbedCall(() => {
    state.calls++
    if (inTransaction(db)) state.violations.push('embedText called with a transaction open')
    if (typeof db.isTransaction === 'boolean' && db.isTransaction) state.violations.push('node:sqlite reports a transaction open during embedText')
  })
  state.stop = () => onEmbedCall(null)
  return state
}

/** A store right after ingest (no curation yet): every span is informative=1 by default. */
async function ingestOnly(dbPath) {
  const mem = createMemory({}, { db: dbPath, sessions: FIXTURES, logger: quiet })
  await mem.init()
  await mem.ingest({ sinceDays: 3650, limit: 1000 })
  return mem
}

/** Ingest + triage + anchors: events are anchored, no said card exists yet, candidates are pending. */
async function anchoredStore(dbPath) {
  const mem = await ingestOnly(dbPath)
  await jobTriage(mem, { force: true })
  await jobAnchors(mem, 60000)
  return mem
}

const storeCounts = (db) => ({
  facts: count(db, 'facts'), fts: count(db, 'facts_fts'), ev: count(db, 'fact_evidence'),
  df: db.prepare('SELECT COALESCE(SUM(df),0) s FROM corpus_df').get().s, len: count(db, 'corpus_len'),
})

test('#2 jobVerbatim: no embedText inside a transaction; the apply phase is one transaction', async () => {
  const dir = tmpdir()
  const mem = await anchoredStore(path.join(dir, 'm.sqlite'))
  try {
    assert.equal(count(mem.db, 'facts', "predicate='said'"), 0, 'precondition')
    const g = guardEmbeds(mem)
    const events = []
    const origExec = mem.db.exec.bind(mem.db)
    mem.db.exec = (sql) => { if (/^(BEGIN|COMMIT|ROLLBACK)/.test(sql.trim())) events.push(sql.trim()); return origExec(sql) }
    try {
      const r = await jobVerbatim(mem, {})
      assert.equal(r.error, undefined)
      assert.ok(r.made > 200, 'every anchored event got its verbatim card: ' + r.made)
      assert.equal(g.calls, r.embedded, 'one embed per new card')
      assert.deepEqual(g.violations, [])
      assert.deepEqual(events, ['BEGIN IMMEDIATE', 'COMMIT'], 'the whole apply phase is exactly one transaction')
      assert.equal(inTransaction(mem.db), false, 'transaction closed on return')
    } finally { g.stop(); mem.db.exec = origExec }
    // The fixtures carry one forget request ("忘掉 git rebase 那条，…"). The inherited matcher ORs every
    // 2-char piece of the target over the cards active *at that moment*, inside the same transaction;
    // archived cards keep their FTS row until pruneStaleFts() sweeps it.
    const archivedNow = () => mem.db.prepare("SELECT content FROM facts WHERE status='archived'").all()
    const first = archivedNow()
    assert.ok(first.length >= 1 && first.every((r) => /git|rebase/i.test(r.content)), 'forget archived git-rebase cards: ' + JSON.stringify(first))
    assert.equal(count(mem.db, 'facts_fts'), count(mem.db, 'facts', "status='active'") + first.length, 'FTS rows == active cards + cards the forget request archived')
    // Inherited and order-dependent: within one apply loop the forget line only sees cards that already
    // exist, so a rebase card materialised from a later session of the same batch survives the first pass.
    // The next pass re-runs the forget against it. (Listed as a storage-worker item: forget must cover
    // the whole batch, and pending candidates.)
    const survivors = count(mem.db, 'facts', "status='active' AND content LIKE '%rebase%'")
    assert.ok(survivors <= 1, 'at most the one merged rebase card survives the first pass: ' + survivors)
    await jobVerbatim(mem, {})
    assert.equal(count(mem.db, 'facts', "status='active' AND content LIKE '%rebase%'"), 0, 'the second pass archives the survivor')
    assert.ok(archivedNow().every((r) => /git|rebase/i.test(r.content)), 'still no collateral')
    assert.equal(count(mem.db, 'facts', "predicate='said' AND status='active' AND embedding IS NULL"), 0, 'every new said card carries its vector')
  } finally { mem.close(); rm(dir) }
})

test('#2 jobVerbatim all-or-nothing: a crash deep inside the apply rolls back every card it had written', async () => {
  const dir = tmpdir()
  const mem = await anchoredStore(path.join(dir, 'm.sqlite'))
  try {
    const before = storeCounts(mem.db)
    // let ~60 cards through, then fail the corpus delta of the 61st
    const crash = failOn(mem, /INSERT INTO corpus_df/, 'simulated crash', { after: 60 })
    try {
      const r = await jobVerbatim(mem, {})
      assert.match(r.error, /simulated crash/)
      assert.equal(r.made, 0)
      assert.ok(crash.throws >= 1 && crash.hits > 60)
    } finally { crash.restore() }
    assert.equal(inTransaction(mem.db), false)
    assert.deepEqual(storeCounts(mem.db), before, 'cards, evidence, FTS rows and corpus counters all rolled back together')
    assert.equal(count(mem.db, 'facts', "predicate='said'"), 0)
    assert.equal(count(mem.db, 'facts', "status='archived'"), 0, 'the forget request of the aborted run archived nothing')
    // the job is not wedged: it completes on the next run
    const r = await jobVerbatim(mem, {})
    assert.equal(r.error, undefined)
    assert.ok(r.made > 200)
    assert.equal(count(mem.db, 'facts_fts'), count(mem.db, 'facts', "status='active'") + count(mem.db, 'facts', "status='archived'"))
  } finally { mem.close(); rm(dir) }
})

test('#2 jobVerbatim is idempotent: a second run creates nothing and embeds nothing', async () => {
  const dir = tmpdir()
  const mem = await anchoredStore(path.join(dir, 'm.sqlite'))
  try {
    await jobVerbatim(mem, {})
    const before = storeCounts(mem.db)
    const g = guardEmbeds(mem)
    try {
      const r = await jobVerbatim(mem, {})
      assert.equal(r.made, 1, 'only the forget line is re-handled (a no-op archive); no event is re-carded')
      assert.equal(g.calls, 0, 'nothing to embed: the "already has a said card" guard is evaluated before embedding')
      assert.deepEqual(g.violations, [])
    } finally { g.stop() }
    assert.deepEqual(storeCounts(mem.db), before)
    assert.equal(count(mem.db, 'facts', "status='archived'"), count(mem.db, 'facts', "status='archived'"))
  } finally { mem.close(); rm(dir) }
})

test('#3 jobFinalize: one transaction per card, every embed outside it; crash mid-card leaves it pending', async () => {
  const dir = tmpdir()
  const mem = await anchoredStore(path.join(dir, 'm.sqlite'))
  try {
    const pending = count(mem.db, 'facts', "status='pending'")
    assert.ok(pending > 0, 'precondition: candidates waiting')
    const g = guardEmbeds(mem)
    let r
    try {
      r = await jobFinalize(mem, 60000)
      assert.equal(r.processed, pending)
      const rejected = count(mem.db, 'facts', "op='REJECT'")
      assert.ok(g.calls >= r.processed - rejected, 'one embed per judged card (REJECT is decided before embedding)')
      assert.deepEqual(g.violations, [])
      assert.equal(inTransaction(mem.db), false)
    } finally { g.stop() }
    assert.equal(count(mem.db, 'facts', "status='pending'"), 0)
    // Inherited behaviour, kept byte-identical: an UPDATE leaves the superseded card's FTS row behind
    // (status says cold, FTS still lists it) until pruneStaleFts() sweeps it. Everything else is in lockstep.
    const active = count(mem.db, 'facts', "status='active'")
    const stale = count(mem.db, 'facts_fts') - active
    assert.equal(stale, r.ops.UPDATE, 'exactly one stale FTS row per superseded card')
    pruneStaleFts(mem.db)
    assert.equal(count(mem.db, 'facts_fts'), active, 'the maintenance sweep restores FTS == active cards')
    assert.equal(count(mem.db, 'facts', "status='active' AND embedding IS NULL"), 0, 'status and embedding moved together')
    assert.equal(active, count(mem.db, 'corpus_len'), 'promoted cards are exactly the corpus')
  } finally { mem.close(); rm(dir) }

  // crash injection: fail the corpus delta (the card's third write) — status, evidence and anchor must roll back with it
  const dir2 = tmpdir()
  const mem2 = await anchoredStore(path.join(dir2, 'm.sqlite'))
  try {
    const before = { ...storeCounts(mem2.db), pending: count(mem2.db, 'facts', "status='pending'"), anchors: count(mem2.db, 'span_anchor') }
    assert.ok(before.pending > 0)
    const crash = failOn(mem2, /INSERT INTO corpus_df/, 'simulated crash')
    try { await assert.rejects(jobFinalize(mem2, 60000), /simulated crash/) } finally { crash.restore() }
    assert.equal(inTransaction(mem2.db), false, 'the crashed card\'s transaction was rolled back')
    assert.deepEqual(storeCounts(mem2.db), { facts: before.facts, fts: before.fts, ev: before.ev, df: before.df, len: before.len })
    assert.equal(count(mem2.db, 'facts', "status='pending'"), before.pending, 'the card is still pending — not "active but invisible to channel A"')
    assert.equal(count(mem2.db, 'facts', "status='active'"), 0)
    assert.equal(count(mem2.db, 'facts', "embedding IS NOT NULL"), 0, 'no embedding written for a card that did not promote')
    assert.equal(count(mem2.db, 'span_anchor'), before.anchors, 'the anchor that belongs to the same unit of work was rolled back too')
    // and it completes cleanly afterwards
    const r = await jobFinalize(mem2, 60000)
    assert.equal(r.processed, before.pending)
    assert.equal(count(mem2.db, 'facts', "status='pending'"), 0)
  } finally { mem2.close(); rm(dir2) }
})

test('#3 jobAnchors: vectors computed first, metadata in one fsynced transaction, no embed inside it', async () => {
  const dir = tmpdir()
  const mem = await ingestOnly(path.join(dir, 'm.sqlite'))
  try {
    const g = guardEmbeds(mem)
    let r
    try {
      r = await jobAnchors(mem, 60000)
      assert.ok(r.processed > 0 && r.vecs >= r.processed)
      assert.equal(g.calls, r.vecs, 'every anchor vector computed outside a transaction')
      assert.deepEqual(g.violations, [])
    } finally { g.stop() }
    assert.equal(count(mem.db, 'span_anchor'), r.vecs)
    assert.equal(inTransaction(mem.db), false)
  } finally { mem.close(); rm(dir) }
})

test('#1 jobTriage / jobGraph on empty tables: no BEGIN is left open (the old orphan bug)', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    const t = await jobTriage(mem, { force: true })
    assert.equal(t.processed, 0)
    assert.equal(inTransaction(mem.db), false, 'empty spans table used to leave BEGIN IMMEDIATE open')
    const g = await jobGraph(mem)
    assert.equal(g.processed, 0)
    assert.equal(inTransaction(mem.db), false)
    withTxn(mem.db, () => mem._setMeta('probe', 'ok'))     // the connection is still fully usable
    assert.equal(mem._meta('probe'), 'ok')
  } finally { mem.close(); rm(dir) }
})

test('#1 jobTriage / jobGraph: a throw inside a batch rolls back and leaves no open transaction', async () => {
  const dir = tmpdir()
  const mem = await ingestOnly(path.join(dir, 'm.sqlite'))
  try {
    // triage on a never-triaged store: the informative UPDATE runs for every revoked span
    const spanSql = 'SELECT session_id, start_seq, COALESCE(informative,1) i FROM spans ORDER BY 1,2'
    const infBefore = JSON.stringify(mem.db.prepare(spanSql).all())
    const anchorsBefore = count(mem.db, 'span_anchor')
    const c1 = failOn(mem, /UPDATE spans SET informative/, 'simulated crash')
    try { await assert.rejects(jobTriage(mem, { force: true }), /simulated crash/) } finally { c1.restore() }
    assert.ok(c1.throws >= 1)
    assert.equal(inTransaction(mem.db), false)
    assert.equal(JSON.stringify(mem.db.prepare(spanSql).all()), infBefore, 'no partial triage')
    assert.equal(count(mem.db, 'span_anchor'), anchorsBefore, 'anchors the revoked spans would have lost are still there')
    assert.equal(mem._meta('triage_at'), undefined, 'the fingerprint of a failed round is not written')
    // graph: promote the candidates so there are active cards to link, then make the node frequency
    // UPDATE fail (it runs for every node of every fact in the batch)
    await jobTriage(mem, { force: true })
    const fin = await jobFinalize(mem, 60000)
    assert.ok(fin.processed > 0 && count(mem.db, 'facts', "status='active'") > 0, 'precondition: active cards without edges')
    const edgesBefore = count(mem.db, 'edges')
    const freqBefore = JSON.stringify(mem.db.prepare('SELECT id, freq FROM nodes ORDER BY id').all())
    const c2 = failOn(mem, /UPDATE nodes SET freq/, 'simulated crash', { after: 3 })
    try { await assert.rejects(jobGraph(mem), /simulated crash/) } finally { c2.restore() }
    assert.ok(c2.throws >= 1)
    assert.equal(inTransaction(mem.db), false)
    assert.equal(count(mem.db, 'edges'), edgesBefore, 'no partial graph')
    assert.equal(JSON.stringify(mem.db.prepare('SELECT id, freq FROM nodes ORDER BY id').all()), freqBefore, 'the 3 successful bumps (and the nodes they created) were rolled back with their batch')
    assert.equal(count(mem.db, 'nodes'), 0, 'nodes inserted in the crashed batch did not survive')
    // the rest of a curator round keeps working, and its own log row lands
    const res = await runCurator(mem, { jobs: ['decay', 'reinforce'], budgetMs: 5000 })
    assert.equal(res.decay.error, undefined)
    assert.equal(inTransaction(mem.db), false)
  } finally { mem.close(); rm(dir) }
})

test('runCurator: a failed job does not poison the jobs after it (each job starts with no transaction open)', async () => {
  const dir = tmpdir()
  const mem = await ingestOnly(path.join(dir, 'm.sqlite'))
  try {
    const crash = failOn(mem, /UPDATE spans SET informative/, 'simulated crash')
    try {
      const res = await runCurator(mem, { jobs: ['triage', 'decay', 'reinforce'], budgetMs: 5000 })
      assert.match(res.triage.error, /simulated crash/)
      assert.equal(res.decay.error, undefined, 'later jobs still run')
      assert.equal(res.reinforce.error, undefined)
    } finally { crash.restore() }
    assert.equal(inTransaction(mem.db), false)
    assert.equal(count(mem.db, 'curator_log'), 3, 'every job logged its row')
  } finally { mem.close(); rm(dir) }
})
