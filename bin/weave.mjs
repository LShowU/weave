#!/usr/bin/env node
// weave —— the command line over the engine. Zero dependencies, plain process.argv parsing.
//
//   weave demo     [--json] [--model <id>] [--mirror <url>] [--models <dir>]
//   weave ingest   --dir <sessions> --db <path> [--since-days N] [--limit N] [--rebuild] [--allow-live-write]
//   weave curate   --db <path> [--jobs a,b,...] [--budget-ms N] [--force] [--allow-live-write]
//   weave recall   --db <path> "<query>" [--top-k N] [--include-cold] [--json]
//   weave stats    --db <path> [--json]
//   weave dedup    --db <path> [--apply --allow-live-write]        (dry-run report by default)
//
// Safety defaults (Phase 0):
//   · recall / stats / dedup open the store READ-ONLY (no DDL, no migrations, nothing written);
//   · ingest / curate / dedup --apply refuse to write the default ("live") store path unless
//     --allow-live-write is given — point them at a scratch store with --db instead;
//   · every writer takes <db>.lock; a second writer is refused, a stale lock is taken over atomically.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createMemory, ALL_CURATE_JOBS, ReadOnlyError } from '../src/engine.js'
import { defaultDbPath } from '../src/db.js'
import { FileSessionSource, fileSessionQuery } from '../src/host/file-session-source.js'
import { LockBusyError } from '../src/lock.js'
import { DEFAULT_MODEL_ID } from '../src/embed.js'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const PKG = path.resolve(HERE, '..')
const EXIT_OK = 0, EXIT_FAIL = 1, EXIT_USAGE = 2, EXIT_REFUSED = 3

const USAGE = `weave ${JSON.parse(fs.readFileSync(path.join(PKG, 'package.json'), 'utf8')).version} — zero-LLM agent memory

  weave demo      [--json] [--model <id>] [--mirror <url>] [--models <dir>]
                  build a memory from the bundled synthetic sessions, curate, answer 5 queries
  weave ingest    --dir <sessions> --db <path> [--since-days N] [--limit N] [--rebuild] [--allow-live-write]
                  project a directory of <sessionId>.jsonl transcripts into the store
  weave curate    --db <path> [--jobs ${ALL_CURATE_JOBS.join(',')}] [--budget-ms N] [--force] [--allow-live-write]
                  run maintenance jobs (default: all but skills/steward)
  weave recall    --db <path> "<query>" [--top-k N] [--include-cold] [--json]
                  query the store (read-only)
  weave stats     --db <path> [--json]
                  counts and health (read-only)
  weave dedup     --db <path> [--apply --allow-live-write]
                  near-duplicate report; --apply merges them

  --db <path>        store path (default: $WEAVE_HOME or ~/.weave/memory.sqlite)
  --read-only        force read-only (default for recall/stats/dedup; invalid for writers)
  --allow-live-write permit ingest/curate/dedup --apply on the default store path
  --model <id>       embedding model id (default ${DEFAULT_MODEL_ID}); needs cached weights under --models
  --mirror <url>     model download mirror (default https://hf-mirror.com); --download allows fetching
  --models <dir>     model cache directory
  --json             machine-readable output
`

function parseArgs(argv) {
  const args = { _: [] }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '-h' || a === '--help') args.help = true
    else if (a.startsWith('--')) {
      const k = a.slice(2)
      const next = argv[i + 1]
      const v = next !== undefined && !next.startsWith('--') ? argv[++i] : 'true'
      args[k] = v
    } else args._.push(a)
  }
  return args
}
const num = (v, d) => { const n = Number(v); return v === undefined || !Number.isFinite(n) ? d : n }
const samePath = (a, b) => process.platform === 'win32'
  ? path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase()
  : path.resolve(a) === path.resolve(b)

function usageError(msg) { console.error('weave: ' + msg + '\n\n' + USAGE); process.exit(EXIT_USAGE) }

function resolveDb(args) {
  const db = typeof args.db === 'string' && args.db ? path.resolve(args.db) : defaultDbPath()
  return db
}

/** Writers refuse the live (default) path unless told otherwise. */
function guardLiveWrite(args, db, what) {
  if (args['allow-live-write']) return
  if (samePath(db, defaultDbPath())) {
    console.error(`weave: refusing to ${what} the live store ${db}\n` +
      '       (a long-running host owns it; a second writer is exactly what the lock and this guard exist for)\n' +
      '       pass --db <path> to work on a scratch store, or --allow-live-write to proceed.')
    process.exit(EXIT_REFUSED)
  }
}

function modelConfig(args) {
  const cfg = {}
  if (typeof args.model === 'string') cfg.model = args.model
  if (typeof args.mirror === 'string') cfg.embedMirror = args.mirror
  if (typeof args.models === 'string') cfg.models = path.resolve(args.models)
  if (args.download) cfg.allowDownload = true
  return cfg
}

const quiet = { info() {}, warn() {}, error() {}, debug() {} }

/** Open the engine for a CLI command; maps refusals to exit codes. */
function open(args, { write, db, extra = {} } = {}) {
  try {
    return createMemory({}, {
      db, readOnly: !write, logger: args.json ? quiet : { info: (m) => console.error(m), warn: (m) => console.error(m), error: (m) => console.error(m) },
      ...modelConfig(args), ...extra,
    })
  } catch (e) {
    if (e instanceof LockBusyError) { console.error('weave: ' + e.message + '\n       wait for it to finish; a stale lock is taken over automatically once its owner is gone.'); process.exit(EXIT_REFUSED) }
    if (/database not found/.test(String(e.message))) { console.error('weave: ' + e.message + ' (run `weave ingest` first)'); process.exit(EXIT_USAGE) }
    throw e
  }
}

async function guardedWrite(args, db, what, fn) {
  guardLiveWrite(args, db, what)
  if (args['read-only']) usageError(`--read-only cannot be combined with a write command (${what})`)
  try { return await fn() }
  catch (e) {
    if (e instanceof ReadOnlyError || e instanceof LockBusyError) { console.error('weave: ' + e.message); process.exit(EXIT_REFUSED) }
    throw e
  }
}

const out = (args, obj) => { if (args.json) process.stdout.write(JSON.stringify(obj, null, 2) + '\n') }
const clip = (s, n) => { s = String(s ?? ''); return s.length > n ? s.slice(0, n - 1) + '…' : s }
const pad = (s, n) => { s = String(s ?? ''); return s.length >= n ? s.slice(0, n) : s + ' '.repeat(n - s.length) }

/* ── commands ──────────────────────────────────────────────────────────────── */

async function cmdStats(args) {
  const mem = open(args, { write: false, db: resolveDb(args) })
  try {
    await mem.init()
    const s = await mem.stats()
    if (args.json) { out(args, s); return EXIT_OK }
    const h = s.embedMode === 'hash' ? 'hash (no model)' : s.embedMode
    console.log(`store      ${mem.dbPath}${s.readOnly ? '  [read-only]' : ''}`)
    console.log(`embedding  ${h}  version=${s.embedVersion ?? 'none'}  degraded=${s.degraded}${s.degradedReason ? ' (' + s.degradedReason + ')' : ''}`)
    console.log(`spans      ${s.spans}   pending=${s.factsPending}  active=${s.factsActive}  cold=${s.factsCold}`)
    console.log(`graph      nodes=${s.nodes}  edges=${s.edges}   skills=${s.skills}`)
    console.log(`fts        rows=${s.ftsHealth.ftsRows}  active=${s.ftsHealth.actRows}  ${s.ftsHealth.ok ? 'ok' : 'UNHEALTHY (run `weave curate`)'}   ops=${s.ops.map((o) => o.op + '=' + o.c).join(' ') || '-'}`)
    if (s.topFacts.length) { console.log('top facts'); for (const f of s.topFacts) console.log(`  ${f.strength.toFixed(2)}  ${pad(f.kind, 12)} ${clip(f.content, 70)}`) }
    return EXIT_OK
  } finally { mem.close() }
}

async function cmdRecall(args) {
  const query = args._[0]
  if (!query) usageError('recall needs a query: weave recall --db <path> "<query>"')
  const mem = open(args, { write: false, db: resolveDb(args) })
  try {
    await mem.init()
    const topK = Math.min(Math.max(Math.floor(num(args['top-k'], 8)), 1), 20)
    const r = await mem.recall(query, { topK })
    if (args.json) { out(args, { query, abstain: r.abstain, degraded: !!r.degraded, latencyMs: r.latencyMs, route: r.route, hits: r.hits.map((h) => ({ id: h.fact.id, score: +h.score.toFixed(4), kind: h.fact.kind, predicate: h.fact.predicate, channels: h.channels, text: h.fact.content })), injection: r.injection }); return EXIT_OK }
    console.log(`query      ${JSON.stringify(query)}   abstain=${r.abstain}  hits=${r.hits.length}  ${r.latencyMs}ms${r.degraded ? '  [vector channels degraded]' : ''}`)
    console.log(`route      level=${r.route.level}  views=${r.route.views || '-'}  rEvent=${r.route.rEvent}  rContent=${r.route.rContent}  lexDim=${r.route.lexDim}`)
    if (r.hits.length) {
      console.log(`\n  ${pad('#', 3)} ${pad('score', 7)} ${pad('kind', 12)} ${pad('ch', 6)} text`)
      r.hits.forEach((h, i) => console.log(`  ${pad(i + 1, 3)} ${pad(h.score.toFixed(4), 7)} ${pad(h.fact.kind, 12)} ${pad(h.channels, 6)} ${clip(h.fact.content, 90)}`))
    }
    if (r.injection) console.log('\n' + r.injection)
    else console.log('\n(no injection — the evidence did not clear the significance gate)')
    return EXIT_OK
  } finally { mem.close() }
}

async function cmdIngest(args) {
  if (typeof args.dir !== 'string') usageError('ingest needs --dir <sessions>')
  const db = resolveDb(args)
  const dir = path.resolve(args.dir)
  if (!fs.existsSync(dir)) usageError('sessions directory not found: ' + dir)
  return guardedWrite(args, db, 'ingest into', async () => {
    const mem = open(args, { write: true, db, extra: { sessions: dir } })
    try {
      await mem.init()
      const report = await mem.ingest({ sinceDays: num(args['since-days'], 3650), limit: num(args.limit, 1000), maxEvents: num(args['max-events'], 20000), rebuild: !!args.rebuild, budgetMs: num(args['budget-ms'], 0) })
      if (args.json) { out(args, { db, report }); return EXIT_OK }
      console.log(`ingest     sessions=${report.sessions} passes=${report.passes} spans=${report.spans} candidates=${report.candidates} caughtUp=${report.caughtUp}${report.interrupted ? ' interrupted' : ''} ${report.elapsedMs}ms`)
      for (const e of report.errors || []) console.log('  error ' + e)
      const s = await mem.stats()
      console.log(`store      spans=${s.spans} pending=${s.factsPending} active=${s.factsActive}  (run \`weave curate --db ${db}\` to finalize)`)
      return report.errors?.length ? EXIT_FAIL : EXIT_OK
    } finally { mem.close() }
  })
}

async function cmdCurate(args) {
  const db = resolveDb(args)
  if (args['read-only']) usageError('--read-only cannot be combined with curate')
  // validate before the store is opened: a usage error must never leave a lock behind
  const jobs = typeof args.jobs === 'string' ? args.jobs.split(',').map((s) => s.trim()).filter(Boolean) : undefined
  for (const j of jobs || []) if (!ALL_CURATE_JOBS.includes(j)) usageError(`unknown job "${j}" (jobs: ${ALL_CURATE_JOBS.join(', ')})`)
  return guardedWrite(args, db, 'curate', async () => {
    const mem = open(args, { write: true, db, extra: { sessions: typeof args.dir === 'string' ? path.resolve(args.dir) : undefined } })
    try {
      await mem.init()
      const res = await mem.curate({ jobs, budgetMs: num(args['budget-ms'], 600000), force: !!args.force })
      if (args.json) { out(args, { db, results: res }); return EXIT_OK }
      const bad = Object.values(res).filter((v) => v && v.error)
      for (const [job, r] of Object.entries(res)) {
        const bits = r.error ? ['ERROR ' + r.error] : r.interrupted ? ['interrupted'] : r.skipped ? ['skipped: ' + r.skipped]
          : [Object.entries(r).filter(([k, v]) => typeof v === 'number' && !['ms', 'budgetMs', 'interrupted'].includes(k)).map(([k, v]) => k + '=' + v).join(' ')]
        console.log(`${pad(job, 11)} ${bits.join(' ') || '(no change)'}${typeof r.ms === 'number' ? '  ' + r.ms + 'ms' : ''}`)
      }
      const s = await mem.stats()
      console.log(`store      active=${s.factsActive} pending=${s.factsPending} cold=${s.factsCold} nodes=${s.nodes} edges=${s.edges}  fts=${s.ftsHealth.ok ? 'ok' : 'UNHEALTHY'}`)
      return bad.length ? EXIT_FAIL : EXIT_OK
    } finally { mem.close() }
  })
}

async function cmdDedup(args) {
  const db = resolveDb(args)
  const apply = !!args.apply
  if (!apply) return runDedup(args, db, false)
  return guardedWrite(args, db, 'apply dedup to', () => runDedup(args, db, true))
}
async function runDedup(args, db, apply) {
  const mem = open(args, { write: apply, db })
  try {
    await mem.init()
    const rep = await mem.dedupFacts({ dryRun: !apply })
    if (args.json) { out(args, { db, applied: apply, ...rep }); return EXIT_OK }
    console.log(`dedup      processed=${rep.processed} groups=${rep.groups} autoPairs=${rep.autoPairs} reviewPairs=${rep.reviewPairs} crossKind=${rep.crossKindPairs} guardrail=${rep.guardrailPairs}${rep.error ? ' ERROR ' + rep.error : ''}`)
    for (const p of rep.topPairs.slice(0, 8)) console.log(`  ${p.cos.toFixed(4)}  ${clip(p.titleA, 44)}  <->  ${clip(p.titleB, 44)}`)
    console.log(apply ? `           archived=${rep.archived} evidenceMerged=${rep.evidenceMerged}` : '           (dry run; --apply merges the auto pairs)')
    return rep.error ? EXIT_FAIL : EXIT_OK
  } finally { mem.close() }
}

/* ── demo ─────────────────────────────────────────────────────────────────── */

export const DEMO_QUERIES = Object.freeze([
  { q: '我习惯用哪个包管理器？', expect: 'preference' },
  { q: '提交前要跑什么？', expect: 'policy' },
  { q: 'aurora 的迁移脚本放在哪里？', expect: 'path' },
  { q: '权限错误 EACCES 该怎么处理？', expect: 'issue' },
  { q: '网球发球应该怎么练？', expect: 'abstain' },
])

/* display width: CJK / full-width characters occupy two terminal columns */
const isWide = (ch) => { const c = ch.codePointAt(0); return c >= 0x1100 && (c <= 0x115f || c >= 0x2e80 && c <= 0xa4cf || c >= 0xac00 && c <= 0xd7a3 || c >= 0xf900 && c <= 0xfaff || c >= 0xff00 && c <= 0xff60 || c >= 0xffe0 && c <= 0xffe6) }
export const displayWidth = (s) => { let n = 0; for (const ch of String(s ?? '')) n += isWide(ch) ? 2 : 1; return n }
const padW = (s, n) => { s = String(s ?? ''); const w = displayWidth(s); return w >= n ? s : s + ' '.repeat(n - w) }
const clipW = (s, n) => { s = String(s ?? ''); if (displayWidth(s) <= n) return s; let out = '', w = 1; for (const ch of s) { const cw = isWide(ch) ? 2 : 1; if (w + cw > n) break; out += ch; w += cw } return out + '…' }
/** The first card the engine actually injected (the injection's first "- " line, channel tag stripped). */
export function firstInjected(r) {
  if (!r?.injection) return ''
  const line = r.injection.split('\n').find((l) => l.startsWith('- '))
  return line ? line.slice(2).replace(/\s+\[[A-Z+]+\]\s*$/, '') : ''
}

/** Build a memory from the bundled synthetic sessions, curate it, answer the demo queries. Returns the rows. */
export async function runDemo({ sessionsDir = path.join(PKG, 'test', 'fixtures', 'sessions'), keep = false, log = console.log } = {}) {
  if (!fs.existsSync(sessionsDir)) throw new Error('demo sessions not found: ' + sessionsDir)
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'weave-demo-'))
  const db = path.join(tmp, 'demo.sqlite')
  const t0 = Date.now()
  try {
    const mem = createMemory({}, { db, sessions: sessionsDir, logger: quiet })
    try {
      await mem.init()
      const ing = await mem.ingest({ sinceDays: 3650, limit: 1000 })
      const cur = await mem.curate({ budgetMs: 60000 })
      const errs = Object.entries(cur).filter(([, v]) => v && v.error).map(([k, v]) => k + ': ' + v.error)
      if (errs.length) throw new Error('curator jobs failed: ' + errs.join(' | '))
      const s = await mem.stats()
      const rows = []
      for (const { q, expect } of DEMO_QUERIES) {
        const r = await mem.recall(q, { topK: 5 })
        const top = r.hits[0]
        rows.push({ query: q, expect, abstain: r.abstain, hits: r.hits.length, latencyMs: r.latencyMs, injected: firstInjected(r), channels: r.abstain ? '' : String(top?.channels ?? '') })
      }
      const ms = Date.now() - t0
      log(`weave demo — ${ing.sessions} sessions → ${s.spans} spans → ${s.factsActive} active cards (hash embeddings, offline, ${ms} ms)`)
      log(`  embed=${s.embedMode} degraded=${s.degraded}  pending=${s.factsPending} cold=${s.factsCold} nodes=${s.nodes} edges=${s.edges} anchors=${cur.anchors?.vecs ?? 0}`)
      log('')
      log(`  ${padW('query', 26)} ${padW('want', 11)} ${padW('abstain', 8)} ${padW('hits', 4)} ${padW('ms', 4)} first injected card`)
      for (const r of rows) log(`  ${padW(clipW(r.query, 26), 26)} ${padW(r.expect, 11)} ${padW(r.abstain ? 'yes' : 'no', 8)} ${padW(r.hits, 4)} ${padW(r.latencyMs, 4)} ${r.injected || '(none)'}`)
      log('')
      const ok = rows.filter((r) => (r.expect === 'abstain') === r.abstain).length
      const ood = rows.filter((r) => r.expect === 'abstain')
      log(`  ${ok}/${rows.length} queries behaved as designed (${ood.filter((r) => r.abstain).length}/${ood.length} out-of-domain abstained)`)
      return { rows, stats: s, ms, ing }
    } finally { mem.close() }
  } finally { if (!keep) fs.rmSync(tmp, { recursive: true, force: true }) }
}

async function cmdDemo(args) {
  const { rows, stats, ms } = await runDemo({ log: args.json ? () => {} : console.log })
  if (args.json) out(args, { rows, stats: { ...stats, topFacts: undefined }, ms })
  if (ms > 10000) console.error(`weave: demo took ${ms} ms (budget 10000 ms)`)
  return EXIT_OK
}

/* ── main ─────────────────────────────────────────────────────────────────── */

const COMMANDS = { demo: cmdDemo, ingest: cmdIngest, curate: cmdCurate, recall: cmdRecall, stats: cmdStats, dedup: cmdDedup }

export async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv)
  const cmd = args._.shift()
  if (args.help) { process.stdout.write(USAGE); return EXIT_OK }
  if (!cmd) { process.stdout.write(USAGE); return EXIT_USAGE }
  const fn = COMMANDS[cmd]
  if (!fn) usageError(`unknown command "${cmd}"`)
  return fn(args)
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then(
    (code) => process.exit(code),
    (e) => { console.error('weave: ' + (e?.stack || e?.message || e)); process.exit(EXIT_FAIL) },
  )
}
