// txn.js —— the only way to open a transaction on a Weave database (Phase 0, fix #1).
//
// Why this exists: in the engine this project descends from, BEGIN/COMMIT were
// sprinkled across a dozen call sites with three failure modes that all came
// from the same root — the transaction state of the shared synchronous
// connection was an unowned global:
//   · a throw between BEGIN and COMMIT left the transaction open, and later
//     jobs kept running (and writing) inside the dead job's transaction until
//     something rolled everything back;
//   · an `await` inside BEGIN…COMMIT let unrelated event-loop callbacks (a
//     recall, a trace insert, a corpus self-heal) observe or join the open
//     transaction;
//   · nothing stopped a read-only connection from trying.
// withTxn closes all three by construction:
//   · COMMIT only after fn returns a non-thenable value; ROLLBACK on any throw;
//   · a thenable return value is rolled back and rejected with a loud error —
//     the stray continuation is quarantined inside a second transaction that is
//     rolled back when it settles, so nothing it writes afterwards can commit;
//   · read-only connections refuse before touching SQLite.
//
// Rules for callers (enforced by tests, not by hope):
//   1. Every multi-statement write goes through withTxn. Single autocommit
//      statements are acceptable only when they are independent units.
//   2. fn is synchronous. Compute embeddings, read files, yield to the event
//      loop — all of it happens *before* withTxn, never inside.
//   3. Never nest: a helper called inside fn must not open its own transaction.

const READ_ONLY = new WeakSet()   // DatabaseSync → opened with { readOnly: true }
const DEPTH = new WeakMap()       // DatabaseSync → 1 while a withTxn body (or its quarantine) is active

export const READ_ONLY_MSG = 'Weave is open read-only'

export class ReadOnlyError extends Error {
  constructor() { super(READ_ONLY_MSG); this.name = 'ReadOnlyError'; this.code = 'EWEAVE_READONLY' }
}
export class AsyncInTxnError extends Error {
  constructor() { super('withTxn: async work inside a transaction'); this.name = 'AsyncInTxnError'; this.code = 'EWEAVE_ASYNC_IN_TXN' }
}

export function markReadOnly(db) { READ_ONLY.add(db); return db }
export function isReadOnly(db) { return READ_ONLY.has(db) }

/** True while a withTxn body is running. Uses node:sqlite's own flag where the
 *  runtime has it (Node ≥ 22.16 / 24), otherwise the depth counter. */
export function inTransaction(db) {
  if (typeof db.isTransaction === 'boolean') return db.isTransaction
  return (DEPTH.get(db) || 0) > 0
}

export function assertWritable(db) {
  if (isReadOnly(db)) throw new ReadOnlyError()
}

/**
 * Run `fn` inside BEGIN IMMEDIATE … COMMIT.
 * @template T
 * @param {import('node:sqlite').DatabaseSync} db
 * @param {() => T} fn                   synchronous body; may read and write
 * @returns {T}
 */
export function withTxn(db, fn) {
  if (isReadOnly(db)) throw new ReadOnlyError()
  if (inTransaction(db)) throw new Error('withTxn: transaction already open on this connection')
  DEPTH.set(db, 1)
  db.exec('BEGIN IMMEDIATE')
  let result
  try {
    result = fn()
  } catch (e) {
    DEPTH.set(db, 0)
    try { db.exec('ROLLBACK') } catch { /* already closed by the failure */ }
    throw e
  }
  if (result && typeof result.then === 'function') {
    // Async work was started inside the transaction. Undo it, then hold a
    // quarantine transaction until the stray promise settles so that whatever
    // it writes after its first await lands in a transaction that is rolled
    // back, instead of being autocommitted behind the caller's back.
    try { db.exec('ROLLBACK') } catch { /* ignore */ }
    let quarantined = false
    try { db.exec('BEGIN IMMEDIATE'); quarantined = true } catch { /* connection unusable; nothing more to protect */ }
    if (!quarantined) DEPTH.set(db, 0)
    const settle = () => {
      if (quarantined) { try { db.exec('ROLLBACK') } catch { /* ignore */ } }
      DEPTH.set(db, 0)
    }
    result.then(settle, settle)
    throw new AsyncInTxnError()
  }
  DEPTH.set(db, 0)
  try { db.exec('COMMIT') } catch (e) {
    try { db.exec('ROLLBACK') } catch { /* ignore */ }
    throw e
  }
  return result
}
