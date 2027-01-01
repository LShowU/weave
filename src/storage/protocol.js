// storage/protocol.js —— the message vocabulary between the main thread and the storage worker.
//
// Phase 2 of the storage design: the store is owned by exactly one thread. The main thread
// never holds a DatabaseSync handle; it sends requests over a MessagePort and receives
// results. Everything the main thread can ask for is listed here — the worker rejects
// anything else. Pure data, no imports: both sides share this file.
//
//   open        { path, readOnly }                         -> { schemaVersion, seq, readOnly }
//   query       { sql, params }                            -> { rows }                (read-only connection)
//   tx          { statements: [{ sql, params }], expectSeq? } -> { seq, changes }      (the only write path)
//   export      { queries: { name: { sql, params } } }     -> { seq, tables }         (buffers transferred)
//   checkpoint  { mode }                                   -> { busy, log, checkpointed }
//   job         { job, args }                              -> { ... }  (maintenance in the worker)
//   close       {}                                         -> {}
//
// Every reply is { id, ok: true, result } or { id, ok: false, error: { code, message } }.

export const PROTOCOL_VERSION = 1

export const OPS = Object.freeze({
  OPEN: 'open',
  QUERY: 'query',
  TX: 'tx',
  EXPORT: 'export',
  CHECKPOINT: 'checkpoint',
  JOB: 'job',
  CLOSE: 'close',
})

/** Error codes a client can rely on (thrown as StorageError.code). */
export const ERR = Object.freeze({
  UNAVAILABLE: 'EUNAVAILABLE',   // worker gone / exited while a request was in flight
  READ_ONLY: 'EREADONLY',        // write attempted on a read-only store
  STALE: 'ESTALE',               // expectSeq did not match the store's current seq
  BAD_REQUEST: 'EBADREQ',        // malformed request (bad sql, bad params, unknown op)
  NOT_FOUND: 'ENOENT',           // read-only open of a path that does not exist
  BUSY: 'EBUSY',                 // single-writer lock held by another live owner
  SQLITE: 'ESQLITE',             // any other SQLite error
  CLOSED: 'ECLOSED',             // the client has been closed
})

export const CHECKPOINT_MODES = Object.freeze(['PASSIVE', 'FULL', 'RESTART', 'TRUNCATE'])

export function encodeError(e) {
  if (e && typeof e === 'object' && typeof e.code === 'string' && Object.values(ERR).includes(e.code)) {
    return { code: e.code, message: String(e.message || e.code).slice(0, 500) }
  }
  const msg = String(e?.message || e || 'storage error')
  if (/not found/i.test(msg)) return { code: ERR.NOT_FOUND, message: msg.slice(0, 500) }
  if (/read-only|readonly|read only/i.test(msg)) return { code: ERR.READ_ONLY, message: msg.slice(0, 500) }
  return { code: ERR.SQLITE, message: msg.slice(0, 500) }
}

export function storageError(code, message) {
  const e = new Error(message || code)
  e.code = code
  return e
}
