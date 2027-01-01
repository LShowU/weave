// Shared helpers for the test-suite. Zero dependencies beyond node: builtins.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createMemory } from '../src/engine.js'
import { DEFAULT_CURATE_JOBS } from '../src/engine.js'
import { toSessionEvent } from '../src/host/file-session-source.js'

export const PKG = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
export const FIXTURES = path.join(PKG, 'test', 'fixtures', 'sessions')

export function tmpdir(prefix = 'weave-test-') { return fs.mkdtempSync(path.join(os.tmpdir(), prefix)) }
export function rm(dir) { try { fs.rmSync(dir, { recursive: true, force: true }) } catch { /* best effort */ } }

export const quiet = { info() {}, warn() {}, error() {}, debug() {} }
export function collectLogger() {
  const logs = { info: [], warn: [], error: [] }
  return { logs, logger: { info: (m) => logs.info.push(String(m)), warn: (m) => logs.warn.push(String(m)), error: (m) => logs.error.push(String(m)), debug() {} } }
}

/** Turn plain { seq, kind, text, ... } records (the JSONL shape) into decoded SessionEvents. */
export function events(records, baseTs = Date.UTC(2026, 0, 1)) {
  return records.map((r, i) => toSessionEvent({ ts: baseTs + i * 1000, seq: i, ...r }, i))
}

/** An in-memory SessionSource: { sessionId: events[] } — no files involved. */
export function memorySource(sessions) {
  const map = new Map(Object.entries(sessions).map(([id, evs]) => [id, evs]))
  return {
    listSessions(sinceMs = 0, limit = 50) {
      const out = []
      for (const [sessionId, evs] of map) {
        if (!evs.length) continue
        const createdAt = evs[0].time
        if (createdAt < sinceMs) continue
        out.push({ sessionId, createdAt, nextSeq: evs[evs.length - 1].seq + 1, cwd: null })
      }
      out.sort((a, b) => b.createdAt - a.createdAt)
      return out.slice(0, limit)
    },
    nextSeq(sessionId) { const evs = map.get(sessionId); return evs && evs.length ? evs[evs.length - 1].seq + 1 : 0 },
    readEvents(sessionId, fromSeq, maxEvents) {
      const before = fromSeq + maxEvents
      return (map.get(sessionId) || []).filter((e) => e.seq >= fromSeq && e.seq < before)
    },
    search() { return [] },
    _map: map,
  }
}

/** A quick user/assistant session: `turns` = array of user texts. */
export function dialog(turns, { baseTs } = {}) {
  const recs = []
  let i = 0
  for (const text of turns) { recs.push({ kind: 'user', text }); recs.push({ kind: 'assistant', text: '好的。' }); i++ }
  void i
  return events(recs, baseTs)
}

export function writeJsonlSessions(dir, sessions) {
  fs.mkdirSync(dir, { recursive: true })
  for (const [id, recs] of Object.entries(sessions)) {
    const lines = recs.map((r, i) => JSON.stringify({ seq: r.seq ?? i, ts: r.ts ?? Date.UTC(2026, 0, 1) + i * 1000, ...r }))
    fs.writeFileSync(path.join(dir, id + '.jsonl'), lines.join('\n') + '\n')
  }
  return dir
}

/** A store built from the committed fixtures: ingest + every default curator job. (~0.7 s) */
export async function buildFixtureStore(db, { curate = true, sessions = FIXTURES, extra = {} } = {}) {
  const mem = createMemory({}, { db, sessions, logger: quiet, ...extra })
  await mem.init()
  await mem.ingest({ sinceDays: 3650, limit: 1000 })
  if (curate) await mem.curate({ budgetMs: 60000 })
  return mem
}

/** Wrap db.prepare on a live engine so statements matching `pattern` return a stub whose run() throws.
 *  `{ after: n }` lets the first n matching runs succeed, so a crash can be placed in the middle of an
 *  apply phase instead of on its very first write. */
export function failOn(mem, pattern, message = 'simulated crash', { after = 0 } = {}) {
  const db = mem.db
  const orig = db.prepare.bind(db)
  const hook = { hits: 0, throws: 0 }
  db.prepare = (sql) => {
    if (!pattern.test(sql)) return orig(sql)
    const real = orig(sql)
    return { run(...args) { hook.hits++; if (hook.hits > after) { hook.throws++; throw new Error(message) } return real.run(...args) } }
  }
  hook.restore = () => { db.prepare = orig }
  return hook
}

export const sha256 = (buf) => createHashish('sha256').update(buf).digest('hex')
import { createHash as createHashish } from 'node:crypto'

export const count = (db, table, where = '1=1') => Number(db.prepare(`SELECT COUNT(*) c FROM ${table} WHERE ${where}`).get().c)
export { DEFAULT_CURATE_JOBS }
