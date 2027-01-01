// storage/worker.js —— the single owner of the SQLite connections (Phase 2 foundation).
//
// This file runs inside a worker thread. It imports node:sqlite (through ../db.js) and is the
// ONLY place in the storage-worker path that holds a DatabaseSync handle:
//
//   db     the rw connection (or the ro one when the store was opened read-only)
//   roDb   a second, read-only connection used by `query` and `export`
//
// Because `query` goes to the ro connection, SQLite itself refuses writes there: the only
// way data changes is `tx`, which wraps its statement list in withTxn() (BEGIN IMMEDIATE …
// COMMIT, ROLLBACK on any error) and bumps `meta.storage_seq` inside that same transaction.
// A reader therefore always observes a committed, monotonically numbered state.
//
// The message vocabulary and error codes live in protocol.js.
//
// The `job` op hands the heavy engine work (a curator round, a bulk re-embed, an anchor
// rebuild, a large ingest) to storage/jobs.js, which builds an engine instance of its own
// on this thread — see that file for the contract.

import { parentPort } from 'node:worker_threads'
import { openMemoryDb, SCHEMA_VERSION } from '../db.js'
import { withTxn } from '../txn.js'
import { OPS, ERR, CHECKPOINT_MODES, PROTOCOL_VERSION, encodeError, storageError } from './protocol.js'
import { runJob, closeJobEngine, JOB_NAMES } from './jobs.js'

let db = null        // rw (or the ro handle in read-only mode)
let roDb = null      // read-only handle for query / export (same handle as db when readOnly)
let readOnly = false
let opened = false

function requireOpen() {
  if (!opened || !db) throw storageError(ERR.BAD_REQUEST, 'storage worker is not open')
}

function readSeq() {
  const row = roDb.prepare("SELECT value FROM meta WHERE key='storage_seq'").get()
  const n = Number(row?.value ?? 0)
  return Number.isFinite(n) ? n : 0
}

function parseParams(params) {
  if (params === undefined || params === null) return []
  if (!Array.isArray(params)) throw storageError(ERR.BAD_REQUEST, 'params must be an array')
  return params
}

function handleOpen(msg) {
  if (opened) throw storageError(ERR.BAD_REQUEST, 'storage worker is already open')
  const path = String(msg.path || '')
  if (!path) throw storageError(ERR.BAD_REQUEST, 'open needs a path')
  readOnly = msg.readOnly === true
  db = openMemoryDb(path, { readOnly })
  if (!readOnly) {
    withTxn(db, () => {
      const has = db.prepare("SELECT value FROM meta WHERE key='storage_seq'").get()
      if (!has) db.prepare("INSERT INTO meta(key,value) VALUES('storage_seq','0')").run()
    })
    roDb = openMemoryDb(path, { readOnly: true })
  } else {
    roDb = db
  }
  opened = true
  return { protocol: PROTOCOL_VERSION, schemaVersion: SCHEMA_VERSION, seq: readSeq(), readOnly }
}

function handleQuery(msg) {
  requireOpen()
  if (typeof msg.sql !== 'string' || !msg.sql.trim()) throw storageError(ERR.BAD_REQUEST, 'query needs sql')
  const rows = roDb.prepare(msg.sql).all(...parseParams(msg.params))
  return { rows, seq: readSeq() }
}

function handleTx(msg) {
  requireOpen()
  if (readOnly) throw storageError(ERR.READ_ONLY, 'store is open read-only')
  const statements = msg.statements
  if (!Array.isArray(statements) || statements.length === 0) {
    throw storageError(ERR.BAD_REQUEST, 'tx needs a non-empty statements array')
  }
  for (const st of statements) {
    if (!st || typeof st.sql !== 'string' || !st.sql.trim()) throw storageError(ERR.BAD_REQUEST, 'every statement needs sql')
  }
  const expectSeq = msg.expectSeq
  const out = withTxn(db, () => {
    const cur = Number(db.prepare("SELECT value FROM meta WHERE key='storage_seq'").get()?.value ?? 0)
    if (expectSeq !== undefined && expectSeq !== null && expectSeq !== cur) {
      throw storageError(ERR.STALE, `expected seq ${expectSeq}, store is at ${cur}`)
    }
    let changes = 0
    for (const st of statements) {
      const r = db.prepare(st.sql).run(...parseParams(st.params))
      changes += Number(r?.changes ?? 0)
    }
    const next = cur + 1
    db.prepare("INSERT INTO meta(key,value) VALUES('storage_seq',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(String(next))
    return { next, changes }
  })
  return { seq: out.next, changes: out.changes }
}

/** Copy every Uint8Array value into its own ArrayBuffer so it can be transferred (zero-copy). */
function detachBlobs(rows, transfer) {
  for (const row of rows) {
    for (const k of Object.keys(row)) {
      const v = row[k]
      if (v instanceof Uint8Array) {
        const copy = new Uint8Array(v.byteLength)
        copy.set(v)
        row[k] = copy
        transfer.push(copy.buffer)
      }
    }
  }
  return rows
}

function handleExport(msg) {
  requireOpen()
  const queries = msg.queries
  if (!queries || typeof queries !== 'object' || Array.isArray(queries)) {
    throw storageError(ERR.BAD_REQUEST, 'export needs a queries object')
  }
  const tables = {}
  const transfer = []
  for (const [name, q] of Object.entries(queries)) {
    if (!q || typeof q.sql !== 'string' || !q.sql.trim()) throw storageError(ERR.BAD_REQUEST, `export query "${name}" needs sql`)
    tables[name] = detachBlobs(roDb.prepare(q.sql).all(...parseParams(q.params)), transfer)
  }
  return { result: { seq: readSeq(), tables }, transfer }
}

function handleCheckpoint(msg) {
  requireOpen()
  if (readOnly) throw storageError(ERR.READ_ONLY, 'store is open read-only')
  const mode = String(msg.mode || 'PASSIVE').toUpperCase()
  if (!CHECKPOINT_MODES.includes(mode)) throw storageError(ERR.BAD_REQUEST, `unknown checkpoint mode ${mode}`)
  const row = db.prepare(`PRAGMA wal_checkpoint(${mode})`).get() || {}
  return { busy: Number(row.busy ?? 0), log: Number(row.log ?? 0), checkpointed: Number(row.checkpointed ?? 0) }
}

function handleClose() {
  closeJobEngine()
  if (opened) {
    try { if (roDb && roDb !== db) roDb.close() } catch { /* ignore */ }
    try { db.close() } catch { /* ignore */ }
  }
  opened = false
  db = null
  roDb = null
  return {}
}

/** Run one maintenance job in this thread (see storage/jobs.js). Asynchronous by nature. */
async function handleJob(msg) {
  requireOpen()
  const name = String(msg.job || '')
  if (!JOB_NAMES.includes(name)) throw storageError(ERR.BAD_REQUEST, `unknown job ${name}`)
  const args = msg.args && typeof msg.args === 'object' && !Array.isArray(msg.args) ? msg.args : {}
  return await runJob(name, args)
}

const handlers = {
  [OPS.OPEN]: handleOpen,
  [OPS.QUERY]: handleQuery,
  [OPS.TX]: handleTx,
  [OPS.CHECKPOINT]: handleCheckpoint,
  [OPS.CLOSE]: handleClose,
}

parentPort.on('message', (msg) => {
  const id = msg?.id
  if (typeof id !== 'number' || typeof msg?.op !== 'string') {
    parentPort.postMessage({ id, ok: false, error: { code: ERR.BAD_REQUEST, message: 'malformed request' } })
    return
  }
  // OPS.JOB is the only asynchronous op: the dispatcher awaits it, so a reply always comes
  // back in request order even while a long job is running on this thread.
  void (async () => {
    try {
      let out
      if (msg.op === OPS.EXPORT) out = handleExport(msg)
      else if (msg.op === OPS.JOB) out = { result: await handleJob(msg), transfer: [] }
      else if (handlers[msg.op]) out = { result: handlers[msg.op](msg), transfer: [] }
      else throw storageError(ERR.BAD_REQUEST, `unknown op ${msg.op}`)
      const reply = { id, ok: true, result: out.result }
      if (out.transfer.length) parentPort.postMessage(reply, out.transfer)
      else parentPort.postMessage(reply)
      if (msg.op === OPS.CLOSE) parentPort.close()
    } catch (e) {
      parentPort.postMessage({ id, ok: false, error: encodeError(e) })
    }
  })()
})
