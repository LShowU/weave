// Phase 0 #8 — single-writer lock: create-or-fail acquisition, atomic stale takeover, and the
// engine refusing a second writer on the same store.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import os from 'node:os'
import { acquireLock, lockPath, LockBusyError } from '../src/lock.js'
import { createMemory } from '../src/engine.js'
import { tmpdir, rm, quiet, FIXTURES } from './_helpers.mjs'

function deadPid() { const r = spawnSync(process.execPath, ['-e', '0']); return r.pid }
const writeLock = (file, pid, ageMs, host = 'otherhost') => fs.writeFileSync(file, JSON.stringify({ pid, host, at: Date.now() - ageMs, token: 't-' + Math.random() }))

test('#8 acquire uses create-or-fail: a second writer is refused and told who holds the lock', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const a = acquireLock(db)
  try {
    assert.equal(a.file, lockPath(db))
    assert.equal(fs.existsSync(lockPath(db)), true)
    assert.throws(() => acquireLock(db), (e) => e instanceof LockBusyError && e.code === 'EWEAVE_LOCK_BUSY' && new RegExp('pid=' + process.pid).test(e.message))
    assert.throws(() => acquireLock(db), (e) => e.code === 'EWEAVE_LOCK_BUSY', 'still held, still refused')
  } finally { a.release() }
  assert.equal(fs.existsSync(lockPath(db)), false)
  const b = acquireLock(db); b.release(); rm(dir)
})

test('#8 a stale lock (dead pid, old heartbeat) is taken over through temp + rename', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const file = lockPath(db)
  writeLock(file, deadPid(), 10 * 60e3, os.hostname())
  const h = acquireLock(db, { staleMs: 60e3 })
  try {
    const info = JSON.parse(fs.readFileSync(file, 'utf8'))
    assert.equal(info.pid, process.pid, 'the lock now names us')
    assert.equal(info.token, h.token)
    assert.equal(fs.readdirSync(dir).filter((f) => f.includes('.takeover-')).length, 0, 'the takeover temp was renamed away')
  } finally { h.release() }
  rm(dir)
})

test('#8 a live owner is never preempted, however old its heartbeat', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  writeLock(lockPath(db), process.pid, 10 * 3600e3, os.hostname())
  assert.throws(() => acquireLock(db, { staleMs: 60e3 }), (e) => e instanceof LockBusyError)
  rm(dir)
})

test('#8 a recent heartbeat from a dead pid is left alone until staleMs has passed', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  writeLock(lockPath(db), deadPid(), 5e3, os.hostname())
  assert.throws(() => acquireLock(db, { staleMs: 60e3 }), LockBusyError)
  const h = acquireLock(db, { staleMs: 1000 }); h.release(); rm(dir)
})

test('#8 release only deletes a lock we still own; two racing takers end with exactly one owner', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const a = acquireLock(db)
  writeLock(lockPath(db), deadPid(), 10 * 60e3, os.hostname())   // someone replaced it underneath us (stale-looking)
  a.release()
  assert.equal(fs.existsSync(lockPath(db)), true, 'not ours any more: not deleted')
  // race: both see the stale lock, both write a temp and rename; only the surviving token may proceed
  const t1 = acquireLock(db, { staleMs: 60e3 })
  const t2 = (() => { try { return acquireLock(db, { staleMs: 60e3 }) } catch (e) { return e } })()
  const winners = [t1, t2].filter((x) => !(x instanceof Error))
  assert.equal(winners.length, 1)
  winners[0].release()
  rm(dir)
})

test('#8 the engine takes the lock before opening for write and releases it on close; read-only opens never lock', async () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const a = createMemory({}, { db, sessions: FIXTURES, logger: quiet })
  try {
    assert.equal(fs.existsSync(lockPath(db)), true)
    assert.throws(() => createMemory({}, { db, sessions: FIXTURES, logger: quiet }), (e) => e.code === 'EWEAVE_LOCK_BUSY')
    const ro = createMemory({}, { db, readOnly: true, logger: quiet })   // readers coexist with a writer
    ro.close()
  } finally { a.close() }
  assert.equal(fs.existsSync(lockPath(db)), false)
  // a crashed writer: its process is gone, its lock file remains → taken over
  const stale = lockPath(db)
  writeLock(stale, deadPid(), 10 * 60e3, os.hostname())
  const b = createMemory({}, { db, sessions: FIXTURES, logger: quiet })
  b.close()
  assert.equal(fs.existsSync(stale), false)
  rm(dir)
})

test('#8 lock can be disabled explicitly (single-process embedding, tests)', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const a = createMemory({}, { db, lock: false, logger: quiet })
  try { assert.equal(fs.existsSync(lockPath(db)), false) } finally { a.close() }
  rm(dir)
})

const lockModuleUrl = new URL('../src/lock.js', import.meta.url).href
const child = (body) => spawnSync(process.execPath, ['--input-type=module', '-e',
  `import { acquireLock } from ${JSON.stringify(lockModuleUrl)}; const h = acquireLock(${JSON.stringify('@@DB@@')}); ${body}`], { encoding: 'utf8' })

test('#8 a process that exits without close() releases its lock (exit hook)', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const r = spawnSync(process.execPath, ['--input-type=module', '-e',
    `import { acquireLock } from ${JSON.stringify(lockModuleUrl)}; acquireLock(${JSON.stringify(db)}); process.exit(7)`], { encoding: 'utf8' })
  assert.equal(r.status, 7, r.stderr)
  assert.equal(fs.existsSync(lockPath(db)), false, 'no lock left behind by process.exit()')
  const next = acquireLock(db); next.release(); rm(dir)
})

test('#8 a killed process leaves its lock: not stale at first, taken over once staleMs has passed', () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const r = spawnSync(process.execPath, ['--input-type=module', '-e',
    `import { acquireLock } from ${JSON.stringify(lockModuleUrl)}; acquireLock(${JSON.stringify(db)}); process.kill(process.pid, 'SIGKILL'); setInterval(() => {}, 1000)`], { encoding: 'utf8', timeout: 10_000 })
  assert.notEqual(r.status, 0, 'the child died')
  assert.equal(fs.existsSync(lockPath(db)), true, 'SIGKILL runs no exit hook')
  assert.throws(() => acquireLock(db, { staleMs: 60e3 }), LockBusyError, 'fresh heartbeat from a dead pid: left alone')
  const h = acquireLock(db, { staleMs: 60e3, now: Date.now() + 120e3 }); h.release()
  assert.equal(fs.existsSync(lockPath(db)), false)
  rm(dir)
})

test('#8 the engine heartbeats while it holds the lock (a long-running owner never looks stale on another host)', async () => {
  const dir = tmpdir()
  const db = path.join(dir, 'm.sqlite')
  const a = createMemory({}, { db, lockStaleMs: 1000, logger: quiet })
  try {
    const at0 = JSON.parse(fs.readFileSync(lockPath(db), 'utf8')).at
    await new Promise((r) => setTimeout(r, 1300))
    const info = JSON.parse(fs.readFileSync(lockPath(db), 'utf8'))
    assert.ok(info.at > at0, 'heartbeat refreshed')
    assert.equal(info.pid, process.pid); assert.equal(info.token, a._lock.token)
    assert.throws(() => acquireLock(db, { staleMs: 1000, now: Date.now() + 10e3 }), LockBusyError, 'still owned')
  } finally { a.close() }
  assert.equal(fs.existsSync(lockPath(db)), false)
  rm(dir)
})
