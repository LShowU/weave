// storage/jobs.js —— the maintenance half of the storage worker: the heavy engine work that
// the main thread must not run (a full curator round, a bulk re-embed, an anchor rebuild, a
// large ingest).
//
// Why it lives in a worker: `node:sqlite` is synchronous, so a job that walks tens of
// thousands of rows can only stop blocking the event loop by running on another thread. The
// worker thread therefore owns an engine instance of its own, built from the same modules
// the main thread uses (engine.js → curator.js → write.js), and the main thread only sees
// the job's result over the message channel.
//
// Job contract (protocol op `job`, see protocol.js):
//   init    { db, sidecar, models, model, embedMirror, allowDownload, embedTimeoutMs, sessions }
//           -> { ok, embedMode, embedVersion, anchorVersion, vectorReady, degraded,
//                degradedReason, anchors, logs }   (loads the embedder, aligns embed_version,
//                                                    rebuilds the span anchors)
//   curate  { jobs, budgetMs, force, dedup } -> { results, logs }   (runCurator result map)
//   ingest  { sinceDays, limit, budgetMs, maxEvents, maxPass, rebuild } -> { report, logs }
//   stats   {}                               -> { stats, logs }
//
// Invariants kept here, not hoped for:
//   · the job engine is opened with `lock: false` — the main engine already holds <db>.lock,
//     and the lock is per store path, not per thread;
//   · `storageWorker: false` inside the job engine, so a job can never spawn another worker;
//   · the engine instance is cached across jobs (the embedder and the vector pools are
//     expensive), and closed when the worker closes.
//
// A job engine keeps its own connection to the store. WAL + busy_timeout serialize it with
// the main thread's connection; the worker's `tx`/`query` path is untouched.

import { MemorySystem, DEFAULT_CURATE_JOBS } from '../engine.js'

/** Names accepted by the `job` op; anything else is rejected by the worker. */
export const JOB_NAMES = Object.freeze(['init', 'curate', 'ingest', 'stats'])

let engine = null
let logs = []

function collectLogger() {
  return {
    info: (m) => logs.push(String(m)),
    warn: (m) => logs.push('WARN ' + String(m)),
    error: (m) => logs.push('ERROR ' + String(m)),
    debug() {},
  }
}

/** The engine this worker runs jobs with (opened once, reused for every later job). */
function jobEngine(args) {
  if (engine) return engine
  logs = []
  const logger = collectLogger()
  const cfg = {
    db: String(args.db || ''),
    sidecar: args.sidecar || undefined,
    models: args.models || undefined,
    model: args.model || undefined,
    embedMirror: args.embedMirror,
    allowDownload: args.allowDownload === true,
    embedTimeoutMs: args.embedTimeoutMs ?? 120000,
    sessions: args.sessions || undefined,
    lock: false,           // the main engine holds <db>.lock for the whole store path
    storageWorker: false,  // never recurse into another storage worker
    autoCurate: false,
    autoRecall: false,
    logger,
  }
  engine = new MemorySystem(cfg, { logger })
  return engine
}

function takeLogs() {
  const out = logs
  logs = []
  return out
}

/**
 * Run one maintenance job in the worker thread.
 * @param {string} name  one of JOB_NAMES
 * @param {object} [args]  job-specific arguments (see the header)
 * @returns {Promise<object>} a structured-cloneable result
 */
export async function runJob(name, args = {}) {
  if (!JOB_NAMES.includes(name)) throw new Error('storage worker: unknown job "' + name + '"')
  const sys = jobEngine(args)
  try {
    if (name === 'init') {
      const embedMode = await sys.init()
      return {
        ok: true,
        embedMode,
        embedVersion: sys._meta('embed_version') ?? null,
        anchorVersion: sys._meta('anchor_version') ?? null,
        vectorReady: sys.vectorReady === true,
        degraded: sys.degraded === true,
        degradedReason: sys.degradedReason ?? null,
        anchors: Number(sys.db.prepare('SELECT COUNT(DISTINCT span_key) c FROM span_anchor').get()?.c ?? 0),
        logs: takeLogs(),
      }
    }
    if (name === 'curate') {
      const results = await sys.curate({
        jobs: args.jobs ?? DEFAULT_CURATE_JOBS,
        budgetMs: args.budgetMs ?? 15000,
        force: args.force === true,
        dedup: args.dedup || {},
      })
      return { results, logs: takeLogs() }
    }
    if (name === 'ingest') {
      const report = await sys.ingest({
        sinceDays: args.sinceDays,
        limit: args.limit,
        budgetMs: args.budgetMs ?? 0,
        maxEvents: args.maxEvents,
        maxPass: args.maxPass,
        rebuild: args.rebuild === true,
      })
      return { report, logs: takeLogs() }
    }
    // stats: the same numbers MemorySystem.stats() reports, computed on the worker's own
    // connection so the main thread never runs these scans.
    return { stats: await sys.stats(), logs: takeLogs() }
  } catch (e) {
    // The logs up to the failure still matter to whoever reads them.
    const out = { error: String(e?.message || e), logs: takeLogs() }
    if (e && typeof e === 'object') e.logs = out.logs
    throw Object.assign(new Error(out.error), { jobLogs: out.logs })
  }
}

/** Close the job engine's handles (the worker calls this before it exits). */
export function closeJobEngine() {
  if (!engine) return
  const e = engine
  engine = null
  try { e.close() } catch { /* already closed */ }
}
