// lock.js —— advisory single-writer lock for one database path (Phase 0, fix #8).
//
// The engine this project descends from relied on a convention ("only the host
// writes") that sixteen maintenance scripts violated by default. A convention
// is not a mechanism. This lock is the mechanism: a second process that wants
// to open a store for writing must take `<db>.lock` first, and the long-running
// owner holds it for as long as it has the store open.
//
// Two invariants, both learned the hard way:
//   · acquire  = fs.openSync(path, 'wx')            — create-or-fail, atomic;
//     never "check exists, then write" (two processes both pass the check).
//   · takeover = write a temp file, then fs.renameSync over the lock file —
//     an atomic replace; never an in-place overwrite (a reader can observe a
//     half-written lock). Then re-read: the winner is whoever's token is in the
//     file after the rename; the loser backs off without touching anything.
//
// A lock is stale when its heartbeat is older than `staleMs` AND its owner is
// gone (dead pid on this host, or a different host). A live owner is never
// preempted, however old its heartbeat, so a long curation run is safe.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { randomUUID } from 'node:crypto'

const HOST = os.hostname()

export class LockBusyError extends Error {
  constructor(message, info) { super(message); this.name = 'LockBusyError'; this.code = 'EWEAVE_LOCK_BUSY'; this.info = info }
}

export function lockPath(dbPath) { return String(dbPath) + '.lock' }

function pidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false
  try { process.kill(pid, 0); return true } catch (e) { return e.code === 'EPERM' }
}

function readLock(file) {
  let raw
  try { raw = fs.readFileSync(file, 'utf8') } catch { return null }
  try {
    const o = JSON.parse(raw)
    return { pid: Number(o.pid), host: String(o.host || ''), at: Number(o.at), token: String(o.token || '') }
  } catch { return null }   // unparseable (torn write from an older non-atomic writer)
}

function isStale(file, info, now, staleMs) {
  if (!info) { try { return now - fs.statSync(file).mtimeMs > staleMs } catch { return true } }
  if (!(now - info.at > staleMs)) return false
  if (info.host === HOST) return !pidAlive(info.pid)
  return true
}

/**
 * Take the writer lock for `dbPath`. Throws LockBusyError when a live owner holds it.
 * @param {string} dbPath
 * @param {{staleMs?: number, now?: number}} [opts]
 * @returns {{ file: string, token: string, release(): void, touch(): void }}
 */
export function acquireLock(dbPath, { staleMs = 60_000, now = Date.now() } = {}) {
  const file = lockPath(dbPath)
  const token = randomUUID()
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const payload = () => JSON.stringify({ pid: process.pid, host: HOST, at: now, token })
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      const fd = fs.openSync(file, 'wx')
      try { fs.writeFileSync(fd, payload()); fs.fsyncSync(fd) } finally { fs.closeSync(fd) }
      return handle(file, token)
    } catch (e) { if (e.code !== 'EEXIST') throw e }
    const info = readLock(file)
    if (!isStale(file, info, now, staleMs)) {
      throw new LockBusyError(
        `another writer holds ${path.basename(file)} (pid=${info?.pid ?? '?'} host=${info?.host ?? '?'} since ${info ? new Date(info.at).toISOString() : 'unknown'})`,
        info)
    }
    // Stale: take over through a temp file + atomic rename, re-checking right before the swap.
    const tmp = `${file}.takeover-${process.pid}-${token}.tmp`
    fs.writeFileSync(tmp, payload(), { flag: 'wx' })
    const again = readLock(file)
    if (again && (!info || again.token !== info.token)) { fs.rmSync(tmp, { force: true }); continue }
    fs.renameSync(tmp, file)
    const mine = readLock(file)
    if (mine && mine.token === token) return handle(file, token)
  }
  throw new LockBusyError(`could not take over stale lock ${path.basename(file)}`)
}

function handle(file, token) {
  /** Release only if we still own it; never delete another process's lock. */
  const release = () => {
    ACTIVE.delete(release)
    try {
      const info = readLock(file)
      if (info && info.token === token) fs.rmSync(file, { force: true })
    } catch { /* ignore */ }
  }
  ACTIVE.add(release)
  hookExit()
  return {
    file, token,
    /** Refresh the heartbeat (for owners that expect to run longer than staleMs). */
    touch() {
      try {
        const info = readLock(file)
        if (!info || info.token !== token) return false
        const tmp = `${file}.heartbeat-${process.pid}.tmp`
        fs.writeFileSync(tmp, JSON.stringify({ ...info, at: Date.now() }))
        fs.renameSync(tmp, file)
        return true
      } catch { return false }
    },
    release,
  }
}

// Every lock still held when the process exits is released from an 'exit' hook (synchronous fs calls
// are allowed there). This covers the paths that bypass close(): process.exit() from a CLI usage
// error after the store was opened, an uncaught exception, a rejected top-level await. A process
// that cannot run the hook (SIGKILL, power loss) leaves a stale lock, which the takeover rule handles.
const ACTIVE = new Set()
function hookExit() {
  if (hookExit.done) return
  hookExit.done = true
  process.once('exit', () => { for (const release of [...ACTIVE]) { try { release() } catch { /* ignore */ } } })
}
