// storage/client.js —— main-thread proxy for the single-owner storage worker.
//
// The client never imports node:sqlite and never holds a DatabaseSync handle: every read and
// write is a message to storage/worker.js. What it adds on top of the raw request/response
// channel:
//   · a FIFO write queue: tx() calls run in call order, so the seq numbers a caller observes
//     match the order in which it submitted its transactions;
//   · snapshots: export() pulls rows for named queries, adopts the result as an immutable
//     Snapshot at the worker's committed seq, and resolves outstanding intents;
//   · read-your-writes: atLeast(seq) returns a snapshot that includes everything up to seq;
//     IntentOverlay covers the window before the next snapshot is exported;
//   · the single-writer lock (<db>.lock, reused from lock.js) taken before the worker opens
//     the store for writing and released on close().
//
// Failure model: if the worker dies (crash, terminate, unexpected exit) every pending request
// and every later request rejects with StorageError code EUNAVAILABLE — a request can never
// hang forever waiting on a dead worker.

import { Worker } from 'node:worker_threads'
import { acquireLock, LockBusyError } from '../lock.js'
import { OPS, ERR } from './protocol.js'
import { Snapshot, IntentOverlay } from './snapshot.js'

export class StorageError extends Error {
  constructor(code, message, cause) {
    super(message || code)
    this.name = 'StorageError'
    this.code = code
    if (cause !== undefined) this.cause = cause
  }
}

function normalizeStatements(statements) {
  return statements.map((st) => {
    if (typeof st === 'string') return { sql: st }
    if (st && typeof st === 'object' && typeof st.sql === 'string') return st
    throw new StorageError(ERR.BAD_REQUEST, 'each statement must be a SQL string or { sql, params }')
  })
}

export class StorageClient {
  /**
   * Open a store in a dedicated worker thread.
   * @param {{path: string, readOnly?: boolean, lock?: boolean, lockStaleMs?: number}} opts
   * @returns {Promise<StorageClient>}
   */
  static async open({ path, readOnly = false, lock = true, lockStaleMs = 60_000 } = {}) {
    if (!path) throw new StorageError(ERR.BAD_REQUEST, 'open needs a path')
    let held = null
    if (!readOnly && lock) {
      try {
        held = acquireLock(path, { staleMs: lockStaleMs })
      } catch (e) {
        if (e instanceof LockBusyError) throw new StorageError(ERR.BUSY, e.message, e)
        throw e
      }
    }
    const client = new StorageClient(path, readOnly, held)
    try {
      const res = await client._request(OPS.OPEN, { path, readOnly })
      client.schemaVersion = res.schemaVersion
      client.seq = res.seq
      client.readOnly = res.readOnly === true
      return client
    } catch (e) {
      held?.release()
      await client._shutdown().catch(() => {})
      throw e
    }
  }

  constructor(path, readOnly, lockHandle) {
    this.path = path
    this.readOnly = readOnly
    this.schemaVersion = null
    this.seq = 0
    this.snapshot = null
    this.intent = new IntentOverlay()
    this._lock = lockHandle
    this._nextId = 1
    this._pending = new Map()
    this._writeChain = Promise.resolve()
    this._closed = false
    this._closing = false
    this._exited = false
    this._dead = null
    this._worker = new Worker(new URL('./worker.js', import.meta.url), { name: 'weave-storage' })
    this._worker.on('message', (msg) => this._onMessage(msg))
    this._worker.on('error', (e) => this._fail(ERR.UNAVAILABLE, 'storage worker error: ' + (e?.message || e), e))
    this._worker.on('exit', (code) => {
      this._exited = true
      if (!this._closing && !this._dead) this._fail(ERR.UNAVAILABLE, `storage worker exited unexpectedly (code ${code})`)
    })
  }

  /** The underlying worker (exposed for diagnostics and tests). */
  get worker() {
    return this._worker
  }

  _fail(code, message, cause) {
    if (this._dead) return
    this._dead = new StorageError(code, message, cause)
    const pending = [...this._pending.values()]
    this._pending.clear()
    for (const p of pending) p.reject(this._dead)
  }

  _onMessage(msg) {
    const p = this._pending.get(msg?.id)
    if (!p) return
    this._pending.delete(msg.id)
    if (msg.ok) p.resolve(msg.result)
    else p.reject(new StorageError(msg.error?.code || ERR.SQLITE, msg.error?.message || 'storage request failed'))
  }

  _request(op, payload = {}, transfer = []) {
    if (this._dead) return Promise.reject(this._dead)
    if (this._closed || (this._closing && op !== OPS.CLOSE)) {
      return Promise.reject(new StorageError(ERR.CLOSED, 'storage client is closed'))
    }
    const id = this._nextId++
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject })
      try {
        this._worker.postMessage({ ...payload, id, op }, transfer)
      } catch (e) {
        this._pending.delete(id)
        reject(new StorageError(ERR.BAD_REQUEST, String(e?.message || e), e))
      }
    })
  }

  /** Run one read-only statement on the worker's read-only connection. Returns rows. */
  async query(sql, params = []) {
    const r = await this._request(OPS.QUERY, { sql, params })
    return r.rows
  }

  /**
   * Apply `statements` atomically (one transaction). Statements run in call order relative to
   * other tx() calls. Resolves to { seq, changes }; rejects without changing anything on error.
   * @param {Array<string | {sql: string, params?: any[]}>} statements
   * @param {{expectSeq?: number}} [opts]
   */
  tx(statements, opts = {}) {
    let norm
    try {
      if (!Array.isArray(statements) || statements.length === 0) {
        throw new StorageError(ERR.BAD_REQUEST, 'tx needs a non-empty statement list')
      }
      norm = normalizeStatements(statements)
    } catch (e) {
      return Promise.reject(e)
    }
    const run = async () => {
      const r = await this._request(OPS.TX, { statements: norm, expectSeq: opts.expectSeq })
      this.seq = Math.max(this.seq, r.seq)
      return r
    }
    const p = this._writeChain.then(run, run)
    this._writeChain = p.then(() => {}, () => {})
    return p
  }

  _adopt(seq, tables) {
    if (!this.snapshot || seq >= this.snapshot.seq) {
      this.snapshot = new Snapshot(seq, tables)
      this.intent.resolveUpTo(seq)
    }
    this.seq = Math.max(this.seq, seq)
    return this.snapshot
  }

  /**
   * Export named queries from the worker as a Snapshot. Each query is { sql, params? };
   * BLOB columns arrive as Uint8Array (their buffers are transferred, not copied twice).
   * @param {Record<string, {sql: string, params?: any[]}>} queries
   */
  async export(queries) {
    const r = await this._request(OPS.EXPORT, { queries })
    return this._adopt(r.seq, r.tables)
  }

  /**
   * A snapshot that contains every transaction up to `seq`. Uses the current snapshot when it
   * is already new enough; otherwise exports again (the worker handles messages in order, so
   * an export requested after a tx resolved necessarily sees that tx).
   */
  async atLeast(seq, queries) {
    if (this.snapshot && this.snapshot.seq >= seq) return this.snapshot
    if (!queries) throw new StorageError(ERR.BAD_REQUEST, 'atLeast needs export queries when no newer snapshot is held')
    let snap = await this.export(queries)
    while (snap.seq < seq) snap = await this.export(queries)
    return snap
  }

  /** Run a WAL checkpoint inside the worker (never on the main thread). */
  checkpoint(mode = 'PASSIVE') {
    return this._request(OPS.CHECKPOINT, { mode })
  }

  /**
   * Run one maintenance job inside the worker thread (see storage/jobs.js): the engine's
   * heavy work — a curator round, a bulk re-embed, an anchor rebuild, a large ingest —
   * never blocks the main thread. `name` is one of JOB_NAMES; `args` must be
   * structured-cloneable (plain data only, no functions or handles).
   * @param {'init'|'curate'|'ingest'|'stats'} name
   * @param {object} [args]
   */
  job(name, args = {}) {
    return this._request(OPS.JOB, { job: name, args })
  }

  async _shutdown() {
    this._closing = true
    const w = this._worker
    if (!this._exited) {
      // Give the worker a moment to finish its close reply and exit on its own; the timeout
      // bounds the wait if it is stuck, after which terminate() ends it for good.
      await new Promise((res) => {
        const timer = setTimeout(res, 500)
        w.once('exit', () => { clearTimeout(timer); res() })
      })
    }
    if (!this._exited) {
      try { await w.terminate() } catch { /* already gone */ }
    }
  }

  /** Close the worker (flushes nothing: every tx is committed when its promise resolves). */
  async close() {
    if (this._closed) return
    let closeError = null
    try {
      if (!this._dead) await this._request(OPS.CLOSE, {})
    } catch (e) {
      closeError = e
    }
    this._closed = true
    this._closing = true
    await this._shutdown()
    try { this._lock?.release() } catch { /* ignore */ }
    this._lock = null
    if (closeError && !this._dead) throw closeError
  }
}
