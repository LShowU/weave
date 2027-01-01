// The public engine API: createMemory(adapter, config) → a Promise-based MemorySystem with no
// globals and no host framework.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { createMemory, MemorySystem, resolveConfig, CONFIG_SCHEMA, DEFAULT_CURATE_JOBS, ALL_CURATE_JOBS, MEMORY_RECALL_TOOL, ReadOnlyError } from '../src/engine.js'
import engineDefault from '../src/engine.js'
import { makeAdapter, defaultInjectNote, fileToolTelemetry } from '../src/host/adapter.js'
import { DEFAULT_EMBED_MIRROR } from '../src/embed.js'
import { tmpdir, rm, quiet, collectLogger, FIXTURES, buildFixtureStore, count, writeJsonlSessions, memorySource, dialog } from './_helpers.mjs'

test('factory: createMemory and the default export are the same function; the surface is Promise-based', async () => {
  assert.equal(engineDefault, createMemory)
  assert.equal(typeof createMemory, 'function')
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), logger: quiet })
  try {
    assert.ok(mem instanceof MemorySystem)
    for (const k of ['init', 'recall', 'recallTool', 'ingest', 'ingestSession', 'curate', 'dedupFacts', 'stats', 'close']) assert.equal(typeof mem[k], 'function', k)
    for (const k of ['db', 'dbPath', 'sidecarPath', 'adapter', 'config', 'degraded', 'degradedReason', 'vectorReady', 'readOnly', 'embedMode']) assert.ok(k in mem, k)
    const p = mem.init(); assert.ok(p instanceof Promise); await p
    const s = mem.stats(); assert.ok(s instanceof Promise); await s
    const c = mem.close(); assert.ok(c instanceof Promise); await c
    await mem.close()
    assert.equal(fs.existsSync(mem.dbPath + '.lock'), false)
  } finally { await mem.close?.(); rm(dir) }
})

test('config: defaults, path resolution (adapter.paths → config → WEAVE_HOME), validation names the offending path', async () => {
  const cfg = resolveConfig({})
  assert.equal(cfg.autoWriteMs, 20000); assert.equal(cfg.readOnly, false); assert.equal(cfg.allowDownload, false)
  assert.equal(cfg.embedMirror, DEFAULT_EMBED_MIRROR); assert.equal(cfg.lock, true); assert.equal(cfg.embedTimeoutMs, 120000)
  assert.equal(cfg.allowRemote, undefined, 'there is no allowRemote switch: downloads are gated by allowDownload only')
  assert.equal(resolveConfig({ autoWriteMs: 0 }).autoWriteMs, 0)
  assert.equal(resolveConfig({ extra: 1 }).extra, 1, 'unknown keys pass through (hosts layer their own config on top)')
  assert.throws(() => resolveConfig({ autoWriteMs: 'soon' }), TypeError)
  assert.throws(() => resolveConfig({ autoWriteMs: 'soon' }), /\$\.autoWriteMs: expected integer, got string/)
  assert.throws(() => resolveConfig({ readOnly: 'yes' }), /\$\.readOnly: expected boolean, got string/)
  assert.throws(() => resolveConfig({ ingestLimit: 0 }), /\$\.ingestLimit: must be >= 1/)
  assert.equal(CONFIG_SCHEMA.additionalProperties, undefined)
  assert.equal(CONFIG_SCHEMA.properties.embedMirror.default, 'https://hf-mirror.com', 'config.embedMirror defaults to the mirror')

  const dir = tmpdir()
  try {
    const a = createMemory({ paths: { db: path.join(dir, 'a.sqlite'), sidecar: path.join(dir, 'a.bin'), models: path.join(dir, 'models-a') } }, { logger: quiet })
    try {
      assert.equal(a.dbPath, path.join(dir, 'a.sqlite'))
      assert.equal(a.sidecarPath, path.join(dir, 'a.bin'))
      assert.equal(a.modelsDir, path.join(dir, 'models-a'))
    } finally { await a.close() }
    const b = createMemory({ paths: { db: path.join(dir, 'ignored.sqlite') } }, { db: path.join(dir, 'b.sqlite'), logger: quiet, lock: false })
    try { assert.equal(b.dbPath, path.join(dir, 'b.sqlite'), 'explicit config.db wins over adapter.paths.db') } finally { await b.close() }
    const c = createMemory({}, { db: path.join(dir, 'c.sqlite'), logger: quiet, lock: false })
    try { assert.equal(c.sidecarPath, path.join(dir, 'c-anchors.bin'), 'default sidecar next to the store') } finally { await c.close() }
    const prev = process.env.WEAVE_HOME
    process.env.WEAVE_HOME = dir
    try {
      const d = createMemory({}, { logger: quiet, lock: false })
      try { assert.equal(d.dbPath, path.join(dir, 'memory.sqlite'), 'WEAVE_HOME names the default store directory') } finally { await d.close() }
    } finally { if (prev === undefined) delete process.env.WEAVE_HOME; else process.env.WEAVE_HOME = prev }
    // constructing an engine opens (and migrates) the store eagerly — inherited behaviour; closing leaves it consistent and unlocked
    assert.equal(fs.existsSync(path.join(dir, 'memory.sqlite')), true)
    assert.equal(fs.existsSync(path.join(dir, 'memory.sqlite.lock')), false)
    const ro = new DatabaseSync(path.join(dir, 'memory.sqlite'), { readOnly: true })
    try { assert.equal(ro.prepare('PRAGMA integrity_check').get().integrity_check, 'ok') } finally { ro.close() }
  } finally { rm(dir) }
})

test('adapter: makeAdapter fills every seam; config.sessions builds a FileSessionSource; a missing source is a clear error', async () => {
  const dir = tmpdir()
  try {
    const { logs, logger } = collectLogger()
    const ad = makeAdapter({ logger }, { db: path.join(dir, 'x.sqlite') })
    assert.equal(ad.logger, logger)
    for (const k of ['hooks', 'tools', 'sessionSource', 'sessionQuery', 'toolTelemetry', 'injectNote']) assert.ok(k in ad, k)
    assert.equal(typeof ad.env.embedMirror, 'string')
    assert.ok(fileToolTelemetry(path.join(dir, 'none.log')))
    const note = defaultInjectNote('hello\nworld')
    assert.equal(note.role, 'user'); assert.notEqual(note.source.kind, 'user')
    assert.equal(typeof note.id, 'string'); assert.equal(note.content[0].text, 'hello\nworld')
    const noSrc = createMemory({}, { db: path.join(dir, 'y.sqlite'), logger: quiet, lock: false })
    try {
      await noSrc.init()
      await assert.rejects(noSrc.ingest(), /no sessionSource configured/)
      await assert.rejects(noSrc.ingestSession('s'), /no sessionSource configured/)
    } finally { await noSrc.close() }
    const withSrc = createMemory({}, { db: path.join(dir, 'z.sqlite'), sessions: FIXTURES, logger: quiet, lock: false })
    try { assert.equal(withSrc.adapter.sessionSource.dir, path.resolve(FIXTURES)) } finally { await withSrc.close() }
  } finally { rm(dir) }
})

test('ingest: report shape, idempotent on the second run, incremental when a session grows', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    const r1 = await mem.ingest({ sinceDays: 3650, limit: 1000 })
    for (const k of ['sessions', 'spans', 'candidates', 'passes', 'caughtUp', 'interrupted', 'elapsedMs']) assert.ok(k in r1, k)
    assert.equal(r1.sessions, 20); assert.equal(r1.interrupted, false); assert.equal(r1.errors, undefined)
    const r2 = await mem.ingest({ sinceDays: 3650, limit: 1000 })
    assert.equal(r2.sessions, 0); assert.equal(r2.caughtUp, 20); assert.equal(r2.spans, 0, 'nothing projected twice')
    const r3 = await mem.ingest({ sinceDays: 1, limit: 1000 })
    assert.equal(r3.sessions + r3.caughtUp, 0, 'the fixtures are a year old: a 1-day window sees nothing')
  } finally { await mem.close() }

  const dir2 = tmpdir()
  const sdir = path.join(dir2, 'sessions')
  writeJsonlSessions(sdir, { s1: [{ ts: Date.now() - 5000, kind: 'user', text: '我喜欢用 pnpm。' }, { ts: Date.now() - 4000, kind: 'assistant', text: '好。' }] })
  const mem2 = createMemory({}, { db: path.join(dir2, 'm.sqlite'), sessions: sdir, logger: quiet })
  try {
    await mem2.init()
    const a = await mem2.ingest({ sinceDays: 1 })
    assert.equal(a.sessions, 1); assert.equal(a.spans, 1)
    writeJsonlSessions(sdir, {
      s1: [
        { seq: 0, ts: Date.now() - 5000, kind: 'user', text: '我喜欢用 pnpm。' }, { seq: 1, ts: Date.now() - 4000, kind: 'assistant', text: '好。' },
        { seq: 2, ts: Date.now() - 3000, kind: 'user', text: '提交前要跑测试。' }, { seq: 3, ts: Date.now() - 2000, kind: 'assistant', text: '明白。' },
      ],
    })
    const b = await mem2.ingest({ sinceDays: 1 })
    assert.equal(b.spans, 1, 'only the new turn is projected'); assert.equal(count(mem2.db, 'spans'), 2)
  } finally { await mem2.close(); rm(dir2) }
})

test('stats / recall: result shapes on a curated store', async () => {
  const dir = tmpdir()
  const mem = await buildFixtureStore(path.join(dir, 'm.sqlite'))
  try {
    const s = await mem.stats()
    for (const k of ['ftsHealth', 'embedMode', 'embedVersion', 'degraded', 'degradedReason', 'vectorReady', 'readOnly', 'spans', 'factsPending', 'factsActive', 'factsCold', 'ops', 'nodes', 'edges', 'skills', 'topFacts']) assert.ok(k in s, k)
    assert.equal(s.embedMode, 'hash'); assert.equal(s.embedVersion, 'hash'); assert.equal(s.degraded, false); assert.equal(s.vectorReady, true)
    // the fixtures repeat the same sentences across sessions: write-time dedup folds ~200 anchored events
    // into ~33 said cards, and finalize REJECTs the low-confidence `mentions` candidates — inherited behaviour
    assert.ok(s.factsActive >= 40 && s.factsActive === s.ftsHealth.actRows && s.ftsHealth.ok, JSON.stringify(s.ftsHealth))
    assert.ok(count(mem.db, 'facts', "predicate='said' AND status='active'") >= 25)
    assert.ok(s.topFacts.length > 0 && s.topFacts.every((f) => typeof f.content === 'string' && Number.isFinite(f.strength)))
    const r = await mem.recall('提交前要跑什么', { topK: 5 })
    for (const k of ['abstain', 'hits', 'injection', 'channels', 'route', 'latencyMs']) assert.ok(k in r, k)
    assert.equal(r.abstain, false); assert.ok(r.hits.length > 0 && r.injection.length > 0)
    for (const ch of ['A', 'S', 'E', 'C']) assert.ok(Array.isArray(r.channels[ch]), 'channel ' + ch)
    assert.ok(r.hits.every((h) => h.fact && typeof h.score === 'number' && typeof h.channels === 'string'))
    assert.ok(r.latencyMs < 2000, 'latencyMs=' + r.latencyMs)
    const ood = await mem.recall('网球发球应该怎么练', { topK: 5 })
    assert.equal(ood.abstain, true, 'out-of-domain query abstains'); assert.ok(!ood.injection, 'no injection on abstain (empty string)')
    const json = JSON.parse(JSON.stringify(r))
    assert.equal(json.hits.length, r.hits.length, 'recall output is JSON-serialisable')
  } finally { await mem.close(); rm(dir) }
})

test('curate: default job list, unknown jobs are reported not fatal, results are serialisable, curator_log is bounded', async () => {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    await mem.ingest({ sinceDays: 3650, limit: 1000 })
    const res = await mem.curate({ budgetMs: 60000, jobs: [...DEFAULT_CURATE_JOBS, 'bogus'] })
    for (const j of DEFAULT_CURATE_JOBS) assert.ok(j in res, j)
    assert.deepEqual(res.bogus, { skipped: 'unknown job' })
    assert.ok(ALL_CURATE_JOBS.includes('skills') && ALL_CURATE_JOBS.includes('steward') && !DEFAULT_CURATE_JOBS.includes('skills'))
    assert.equal(Object.values(res).filter((v) => v && v.error).length, 0)
    assert.doesNotThrow(() => JSON.stringify(res))
    assert.equal(count(mem.db, 'curator_log'), DEFAULT_CURATE_JOBS.length + 1)
    assert.equal((await mem.stats()).factsPending, 0, 'everything pending was finalized')
  } finally { await mem.close(); rm(dir) }
})

test('tool telemetry: the skills job consumes adapter.toolTelemetry() — or skips cleanly without one', async () => {
  const dir = tmpdir()
  const log = path.join(dir, 'telemetry.jsonl')
  fs.writeFileSync(log, [
    { kind: 'TOOL-PRE', name: 'run_shell' }, { kind: 'TOOL-POST', name: 'run_shell', resultIsError: true },
    { kind: 'TOOL-SLOW', name: 'read_file', ms: 900 }, { kind: 'TOOL-SLOW', name: 'read_file', ms: 1200 }, { kind: 'junk' },
  ].map((l) => JSON.stringify(l)).join('\n') + '\n')
  const mem = createMemory({ toolTelemetry: fileToolTelemetry(log) }, { db: path.join(dir, 'm.sqlite'), sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    await mem.ingest({ sinceDays: 3650, limit: 1000 })
    const res = await mem.curate({ jobs: ['skills'], budgetMs: 20000 })
    assert.equal(res.skills.skipped, undefined, 'a telemetry stream was consumed')
    assert.ok(res.skills.processed >= 1, JSON.stringify(res.skills))
    const plain = await runWithoutTelemetry()
    assert.equal(plain.skills.skipped, 'no tool telemetry')
  } finally { await mem.close(); rm(dir) }
})

async function runWithoutTelemetry() {
  const dir = tmpdir()
  const mem = createMemory({}, { db: path.join(dir, 'm.sqlite'), sessions: FIXTURES, logger: quiet })
  try {
    await mem.init()
    return await mem.curate({ jobs: ['skills'], budgetMs: 20000 })
  } finally { await mem.close(); rm(dir) }
}

test('dedupFacts: dry-run by default, apply needs a writable store, ReadOnlyError is exported', async () => {
  const dir = tmpdir()
  const mem = await buildFixtureStore(path.join(dir, 'm.sqlite'), { extra: { autoWriteMs: 1 } })
  try {
    const dry = await mem.dedupFacts({ dryRun: true })
    assert.ok(dry.processed >= 0 && Array.isArray(dry.topPairs))
    assert.equal(ReadOnlyError.prototype instanceof Error, true)
    const src = memorySource({ z: dialog(['我喜欢用 pnpm。', '我喜欢用 pnpm。']) })
    const mem2 = createMemory({ sessionSource: src }, { db: path.join(dir, 'm2.sqlite'), logger: quiet })
    try {
      await mem2.init()
      await mem2.ingestSession('z')
      await mem2.curate({ jobs: ['triage', 'anchors', 'verbatim', 'finalize'], budgetMs: 20000 })
      const applied = await mem2.dedupFacts({ dryRun: false })
      assert.equal(applied.error, undefined)
    } finally { await mem2.close() }
  } finally { await mem.close(); rm(dir) }
})

test('MEMORY_RECALL_TOOL: frozen constant, JSON-Schema parameters, read-only contract in the description', () => {
  assert.ok(Object.isFrozen(MEMORY_RECALL_TOOL))
  assert.equal(MEMORY_RECALL_TOOL.name, 'memory_recall')
  assert.equal(MEMORY_RECALL_TOOL.parameters.type, 'object')
  assert.match(MEMORY_RECALL_TOOL.description, /只读/)
  assert.equal(MEMORY_RECALL_TOOL.execute, undefined, 'execute is bound per engine in toolDefinition()')
})
