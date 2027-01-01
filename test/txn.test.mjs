// Phase 0 #1 — withTxn: the only way to open a transaction.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { DatabaseSync } from 'node:sqlite'
import { withTxn, inTransaction, isReadOnly, markReadOnly, ReadOnlyError, AsyncInTxnError } from '../src/txn.js'
import { tmpdir, rm } from './_helpers.mjs'
import path from 'node:path'

function fresh() {
  const db = new DatabaseSync(':memory:')
  db.exec('CREATE TABLE t(x INTEGER)')
  return db
}

test('withTxn commits the body\'s writes and returns its value', () => {
  const db = fresh()
  const r = withTxn(db, () => { db.exec('INSERT INTO t VALUES (1)'); db.exec('INSERT INTO t VALUES (2)'); return 'done' })
  assert.equal(r, 'done')
  assert.equal(db.prepare('SELECT COUNT(*) c FROM t').get().c, 2)
  assert.equal(inTransaction(db), false)
  db.close()
})

test('withTxn always rolls back on throw and leaves no open transaction behind', () => {
  const db = fresh()
  assert.throws(() => withTxn(db, () => { db.exec('INSERT INTO t VALUES (1)'); throw new Error('boom') }), /boom/)
  assert.equal(db.prepare('SELECT COUNT(*) c FROM t').get().c, 0, 'the insert must be rolled back')
  assert.equal(inTransaction(db), false, 'the orphan-transaction bug must not come back')
  if (typeof db.isTransaction === 'boolean') assert.equal(db.isTransaction, false)
  // the connection is still fully usable afterwards
  withTxn(db, () => db.exec('INSERT INTO t VALUES (7)'))
  assert.equal(db.prepare('SELECT SUM(x) s FROM t').get().s, 7)
  db.close()
})

test('withTxn refuses a thenable: rolls back, throws the async error, and quarantines the stray continuation', async () => {
  const db = fresh()
  const seen = []
  const asyncBody = async () => {
    db.exec('INSERT INTO t VALUES (1)')            // runs synchronously before the first await
    await new Promise((r) => setImmediate(r))
    db.exec('INSERT INTO t VALUES (2)')            // after the await: inside the quarantine, never committed
    seen.push('after-await')
    return 42
  }
  assert.throws(() => withTxn(db, asyncBody), (e) => e instanceof AsyncInTxnError && /async work inside a transaction/.test(e.message))
  assert.equal(db.prepare('SELECT COUNT(*) c FROM t').get().c, 0, 'work before the first await is rolled back')
  await new Promise((r) => setImmediate(r)); await new Promise((r) => setImmediate(r))
  assert.deepEqual(seen, ['after-await'])
  assert.equal(db.prepare('SELECT COUNT(*) c FROM t').get().c, 0, 'work after the await never commits either (quarantine rolled back)')
  assert.equal(inTransaction(db), false, 'quarantine is released once the stray promise settles')
  db.close()
})

test('withTxn rejects nesting with a clear message and keeps the outer transaction intact', () => {
  const db = fresh()
  assert.throws(() => withTxn(db, () => withTxn(db, () => {})), /transaction already open/)
  assert.equal(inTransaction(db), false)
  db.close()
})

test('read-only connections refuse before touching SQLite (Phase 0 #5)', () => {
  const db = fresh()
  markReadOnly(db)
  assert.equal(isReadOnly(db), true)
  assert.throws(() => withTxn(db, () => db.exec('INSERT INTO t VALUES (1)')), (e) => e instanceof ReadOnlyError && e.message === 'Weave is open read-only')
  assert.equal(db.prepare('SELECT COUNT(*) c FROM t').get().c, 0)
  db.close()
})

test('inTransaction reflects the depth counter even on runtimes without db.isTransaction', () => {
  const db = fresh()
  // simulate a Node that lacks the flag: a view of the connection where isTransaction is undefined
  const older = new Proxy(db, { get(t, k) { return k === 'isTransaction' ? undefined : typeof t[k] === 'function' ? t[k].bind(t) : t[k] } })
  assert.equal(inTransaction(older), false)
  let inside
  withTxn(older, () => { older.exec('INSERT INTO t VALUES (3)'); inside = inTransaction(older) })
  assert.equal(inside, true)
  assert.equal(inTransaction(older), false)
  assert.equal(db.prepare('SELECT SUM(x) s FROM t').get().s, 3)
  db.close()
})

test('a file-backed read-only open cannot write even by raw SQL (SQLite-level guarantee)', () => {
  const dir = tmpdir()
  const file = path.join(dir, 'ro.sqlite')
  const w = new DatabaseSync(file); w.exec('CREATE TABLE t(x)'); w.close()
  const ro = new DatabaseSync(file, { readOnly: true })
  markReadOnly(ro)
  assert.throws(() => ro.exec('INSERT INTO t VALUES (1)'), /readonly/)
  assert.throws(() => ro.exec('CREATE TABLE IF NOT EXISTS u(y)'), /readonly/, 'no-op DDL is refused too')
  assert.equal(ro.prepare('SELECT COUNT(*) c FROM t').get().c, 0)
  ro.close(); rm(dir)
})
