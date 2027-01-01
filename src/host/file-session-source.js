// host/file-session-source.js —— a SessionSource over a directory of JSONL session files.
//
//   <dir>/<sessionId>.jsonl      one event per line, ascending by seq
//   { "seq": 3, "ts": 1767225600123, "kind": "user",      "text": "以后提交前都跑 npm test" }
//   { "seq": 4, "ts": 1767225601400, "kind": "assistant", "text": "好的，记住了。" }
//   { "seq": 5, "ts": 1767225601500, "kind": "tool",      "call": "run_shell" }
//   { "seq": 6, "ts": 1767225603900, "kind": "tool",      "result": "...", "isError": false }
//
// Tolerated aliases: `role` for `kind`, `time` for `ts`, `tool` for `call`, and an explicit
// `type` ('user/message' | 'assistant/message' | 'tool/call' | 'tool/result').
// `source` on a user line marks who really spoke: "user" (default) or anything else
// ("plugin", "skill", "subagent" …) — only real user utterances split turns, so an injected
// memory note must never be stored as something the user said.
//
// This replaces the private host-store reader of the engine this project descends from
// (compressed blocks + content-addressed blobs): the write path only needs decoded events,
// and a plain directory of JSONL files is something anyone can produce.

import fs from 'node:fs'
import path from 'node:path'
import { terms } from '../db.js'

const USER = 'user/message', ASSISTANT = 'assistant/message', CALL = 'tool/call', RESULT = 'tool/result'

/** Map one decoded JSONL line to a SessionEvent (see host/adapter.js). Returns null for lines it cannot classify. */
export function toSessionEvent(raw, fallbackSeq) {
  if (!raw || typeof raw !== 'object') return null
  const kind = String(raw.kind ?? raw.role ?? '').toLowerCase()
  let type = String(raw.type || '')
  if (![USER, ASSISTANT, CALL, RESULT].includes(type)) {
    if (kind === 'user') type = USER
    else if (kind === 'assistant') type = ASSISTANT
    else if (kind === 'tool') type = (raw.call ?? raw.tool) != null ? CALL : (raw.result != null ? RESULT : '')
    if (!type) return null
  }
  const ev = { seq: Number(raw.seq ?? fallbackSeq), type, time: Number(raw.time ?? raw.ts ?? 0) }
  const src = raw.source == null ? 'user' : String(raw.source)
  switch (type) {
    case USER: ev.text = String(raw.text ?? ''); ev.isUser = src === 'user'; break
    case ASSISTANT: ev.assistantText = String(raw.text ?? ''); break
    case CALL: ev.toolName = String(raw.call ?? raw.tool ?? ''); break
    case RESULT: ev.isError = raw.isError === true; break
  }
  return ev
}

export class FileSessionSource {
  /** @param {string} dir */
  constructor(dir) {
    this.dir = path.resolve(dir)
    this._index = null        // Map<sessionId, { file, size, mtimeMs }> — refreshed when the directory changes
    this._indexStamp = null
    this._events = new Map()  // sessionId -> { stamp, events } — parsed cache keyed by file size+mtime
  }

  _scan() {
    let st
    try { st = fs.statSync(this.dir) } catch { this._index = new Map(); return this._index }
    const stamp = st.mtimeMs + ':' + st.size
    if (this._index && this._indexStamp === stamp) return this._index
    const index = new Map()
    let entries = []
    try { entries = fs.readdirSync(this.dir, { withFileTypes: true }) } catch { entries = [] }
    for (const ent of entries) {
      if (!ent.isFile() || !ent.name.endsWith('.jsonl')) continue
      const file = path.join(this.dir, ent.name)
      try { const s = fs.statSync(file); index.set(ent.name.slice(0, -'.jsonl'.length), { file, size: s.size, mtimeMs: s.mtimeMs }) } catch { /* unreadable: skip */ }
    }
    this._index = index
    this._indexStamp = stamp
    return index
  }

  _load(sessionId) {
    const ent = this._scan().get(sessionId)
    if (!ent) return []
    // Re-stat on every load: a session file grows between directory scans (the online write-back
    // path appends events to an existing file — the directory's own mtime does not change then),
    // so the index's cached size/mtime must never decide whether the parse cache is fresh.
    let st
    try { st = fs.statSync(ent.file) } catch { return [] }
    const stamp = st.size + ':' + st.mtimeMs
    ent.size = st.size
    ent.mtimeMs = st.mtimeMs
    const cached = this._events.get(sessionId)
    if (cached && cached.stamp === stamp) return cached.events
    let text = ''
    try { text = fs.readFileSync(ent.file, 'utf8') } catch { return [] }
    const events = []
    let n = 0
    for (const line of text.split('\n')) {
      const s = line.trim()
      if (!s) continue
      let raw
      try { raw = JSON.parse(s) } catch { continue }   // a torn line must not sink the session
      const ev = toSessionEvent(raw, n)
      if (ev) { events.push(ev); n++ }
    }
    events.sort((a, b) => a.seq - b.seq)
    if (this._events.size > 512) this._events.clear()
    this._events.set(sessionId, { stamp, events })
    return events
  }

  /** Newest first — the order the ingest loop expects. */
  listSessions(sinceMs = 0, limit = 50) {
    const out = []
    for (const [sessionId, ent] of this._scan()) {
      const events = this._load(sessionId)
      if (!events.length) continue
      const createdAt = events[0].time
      if (createdAt < sinceMs) continue
      out.push({ sessionId, createdAt, nextSeq: events[events.length - 1].seq + 1, cwd: null, size: ent.size })
    }
    out.sort((a, b) => b.createdAt - a.createdAt || (a.sessionId < b.sessionId ? -1 : 1))
    return limit > 0 ? out.slice(0, limit) : out
  }

  /** Host convention: the next sequence number the store would assign (lastSeq + 1). */
  nextSeq(sessionId) {
    const events = this._load(sessionId)
    return events.length ? events[events.length - 1].seq + 1 : 0
  }

  /** Events with fromSeq <= seq < fromSeq + maxEvents, ascending. Synchronous, so both write paths can use it. */
  readEvents(sessionId, fromSeq, maxEvents) {
    const events = this._load(sessionId)
    const before = fromSeq + maxEvents
    return events.filter((e) => e.seq >= fromSeq && e.seq < before)
  }

  /** Async variant for large stores: yields to the event loop between chunks of 5000 events. */
  async readEventsAsync(sessionId, fromSeq, maxEvents) {
    const events = this._load(sessionId)
    const out = []
    const before = fromSeq + maxEvents
    for (let i = 0; i < events.length; i++) {
      const e = events[i]
      if (e.seq >= fromSeq && e.seq < before) out.push(e)
      if ((i + 1) % 5000 === 0) await new Promise((r) => setImmediate(r))
    }
    return out
  }

  /** Lexical search over user and assistant text: query terms × event terms, ranked by overlap. */
  search(query, { limit = 8, sessionId = null } = {}) {
    const q = terms(query)
    if (!q.size) return []
    const hits = []
    const scan = (id) => {
      for (const e of this._load(id)) {
        const text = e.type === USER ? e.text : e.type === ASSISTANT ? e.assistantText : null
        if (!text) continue
        let score = 0
        for (const t of terms(text)) if (q.has(t)) score++
        if (score > 0) hits.push({ sessionId: id, seq: e.seq, type: e.type, time: e.time, snippet: String(text).slice(0, 200), score })
      }
    }
    if (sessionId) scan(sessionId)
    else for (const id of this._scan().keys()) scan(id)
    hits.sort((a, b) => b.score - a.score || b.time - a.time)
    return hits.slice(0, limit)
  }

  close() { this._events.clear() }
}

/**
 * The "official" session-query service shape over a FileSessionSource — what the sessions arm and
 * the direct modes of recallTool() talk to. Files carry no lineage or replacement chains, so
 * traceEvent / traceSession return empty chains; paging is a plain numeric cursor.
 */
export function fileSessionQuery(source) {
  const header = (id) => {
    const evs = source._load(id)
    return { id, createdAt: evs.length ? evs[0].time : null, cwd: null, parentSession: null }
  }
  const row = (id) => ({ header: header(id), live: false, persisted: true })
  const match = (h) => ({ sessionId: h.sessionId, seq: h.seq, type: h.type, time: h.time, surface: null, snippet: h.snippet })
  const toEvent = (e) => ({ seq: e.seq, type: e.type, time: e.time, surface: null, data: e.type === USER ? { message: { content: [{ type: 'text', text: e.text }] } } : e.type === ASSISTANT ? { message: { content: [{ type: 'text', text: e.assistantText }] } } : { tool: e.toolName, isError: e.isError } })
  const created = (f) => (f?.kind === 'created-at' ? f : null)
  const timeOf = (f) => (f?.kind === 'time' ? f : null)
  async function listSessions() { return [...source._scan().keys()].map(row) }
  async function filterSessions(filters = []) {
    let rows = [...source._scan().keys()].map(row)
    for (const f of filters || []) {
      if (f.kind === 'availability') rows = rows.filter(() => f.values.includes('persisted'))
      if (f.kind === 'cwd' || f.kind === 'parent') rows = []            // files carry neither
      const c = created(f); if (c) rows = rows.filter((r) => (c.from === undefined || r.header.createdAt >= c.from) && (c.to === undefined || r.header.createdAt <= c.to))
    }
    return rows
  }
  async function search({ query, limit = 8, sessionId = null, sessionFilters = [], eventFilters = [], cursor = undefined }) {
    const offset = Number(cursor) || 0
    const hits = source.search(query, { limit: offset + limit + 1, sessionId })
    const t = timeOf(eventFilters?.find?.(timeOf))
    let filtered = hits
    if (t) filtered = filtered.filter((h) => (t.from === undefined || h.time >= t.from) && (t.to === undefined || h.time <= t.to))
    if (eventFilters?.some?.((f) => f.kind === 'type')) { const types = eventFilters.find((f) => f.kind === 'type').values; filtered = filtered.filter((h) => types.includes(h.type)) }
    const page = filtered.slice(offset, offset + limit)
    return { items: page.map((h) => ({ header: header(h.sessionId), bestMatch: match(h) })), nextCursor: offset + limit < filtered.length ? String(offset + limit) : null }
  }
  const searchSessions = (req) => search(req)
  const searchEvents = (req) => search({ ...req, sessionId: req?.sessionId })
  async function readEvent({ sessionId, seq, before = 0, after = 0 }) {
    const evs = source._load(sessionId)
    const at = evs.findIndex((e) => e.seq === Number(seq))
    if (at < 0) return { startSeq: null, endSeq: null, target: null, events: [] }
    const win = evs.slice(Math.max(0, at - before), at + after + 1)
    return { startSeq: win[0].seq, endSeq: win[win.length - 1].seq, target: toEvent(evs[at]), events: win.map(toEvent) }
  }
  async function traceEvent() { return { target: null, replacedBy: [] } }
  async function traceSession() { return { ancestors: [], descendants: [] } }
  return { searchSessions, searchEvents, listSessions, filterSessions, readEvent, traceEvent, traceSession }
}
