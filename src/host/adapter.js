// host/adapter.js —— the seam between Weave and whatever hosts it.
//
// Everything host-specific enters the engine through a HostAdapter: time, logging,
// paths, the session store, lifecycle hooks, the tool registry and the tool-timing
// telemetry stream. The engine itself (src/engine.js + curator / recall / write)
// knows nothing about any particular host — the engine this project descends from
// read its host's private SQLite session store, env variables and log files directly,
// which is why it could not be opened anywhere else.
//
// ─── HostAdapter ────────────────────────────────────────────────────────────────
// @typedef {object} HostAdapter
// @property {{ now(): number }}                        clock        default: Date.now
// @property {{ info(msg): void, warn(msg): void, error(msg): void }} logger
// @property {{ db?: string, sidecar?: string, models?: string }} paths
//     db       – SQLite store path (config.db wins if both are given)
//     sidecar  – anchor-vector sidecar path (default: <db without .sqlite>-anchors.bin)
//     models   – embedding-model cache directory
// @property {SessionSource}                            sessionSource  the session store, decoded
// @property {object}                                   [sessionQuery] optional "official" session query service
//     ({ searchSessions, searchEvents, listSessions, filterSessions, readEvent, traceEvent, traceSession })
//     used by the sessions arm and the direct modes of recallTool(); absent → that arm degrades
// @property {{ onPreStep(fn): * , onTurnStopping(fn): *, onRequestError?(fn): * }} [hooks]
//     onPreStep       registers async (payload, next) => decision  (return what next() returned, plus changes)
//     onTurnStopping  registers (payload) => void
//     onRequestError  registers async (payload, next) => next(payload)
//     each returns an unsubscribe function
// @property {{ register(tool): * }}                   [tools]  register({ name, description, parameters, output, execute })
// @property {() => AsyncIterable<{kind:'TOOL-PRE'|'TOOL-POST'|'TOOL-SLOW', name, resultIsError?, ms?}>} [toolTelemetry]
// @property {(text: string) => object}                [injectNote] build the injected-memory note in the host's message shape
// @property {{ embedMirror: string }}                  env   model download mirror (default https://hf-mirror.com)
//
// ─── SessionSource ──────────────────────────────────────────────────────────────
// The write path consumes *decoded* events; how a host stores them is its own business.
// @typedef {object} SessionEvent
// @property {number} seq
// @property {'user/message'|'assistant/message'|'tool/call'|'tool/result'} type
// @property {number} time     epoch ms
// @property {string} [text]            user/message – the user's words
// @property {boolean} [isUser]         user/message – false for anything the system said "as" the user
// @property {string} [assistantText]   assistant/message
// @property {string} [toolName]        tool/call
// @property {boolean} [isError]        tool/result
//
// @typedef {object} SessionSource
// @property {(sinceMs: number, limit: number) => Array<{sessionId: string, createdAt: number, nextSeq: number, cwd?: string|null}>} listSessions  newest first
// @property {(sessionId: string) => number}                        nextSeq     the host's next sequence number (lastSeq + 1)
// @property {(sessionId: string, fromSeq: number, maxEvents: number) => SessionEvent[] | Promise<SessionEvent[]>} readEvents
//     events with fromSeq <= seq < fromSeq + maxEvents, ascending by seq; [] for an unknown session.
//     A synchronous return works for both the sync and the async write path; a Promise only for projectSessionAsync().
// @property {(query: string, opts?: object) => Array|Promise<Array>} [search]  optional lexical search → [{ sessionId, seq, type, time, snippet, score }]

import fs from 'node:fs'
import readline from 'node:readline'
import { randomUUID } from 'node:crypto'

/** Default logger: info → stdout, warn/error → stderr. A host replaces this with its own. */
export function consoleLogger() {
  return { info: (m) => console.log(m), warn: (m) => console.warn(m), error: (m) => console.error(m), debug: () => {} }
}

/** Fill a partial adapter with defaults. Never throws on missing pieces — everything is optional. */
export function makeAdapter(overrides = {}, config = {}) {
  const o = overrides || {}
  const paths = { ...(o.paths || {}) }
  for (const k of ['db', 'sidecar', 'models']) if (config[k] != null && paths[k] == null) paths[k] = config[k]
  const adapter = {
    clock: o.clock || { now: () => Date.now() },
    logger: o.logger || config.logger || consoleLogger(),
    paths,
    sessionSource: o.sessionSource || null,
    sessionQuery: o.sessionQuery || null,
    hooks: o.hooks || null,
    tools: o.tools || null,
    toolTelemetry: typeof o.toolTelemetry === 'function' ? o.toolTelemetry : null,
    injectNote: typeof o.injectNote === 'function' ? o.injectNote : null,
    env: { embedMirror: 'https://hf-mirror.com', ...(o.env || {}) },
  }
  return adapter
}

/** Tool-timing telemetry from a JSONL file: one {kind:'TOOL-PRE'|'TOOL-POST'|'TOOL-SLOW', name, ...} per line.
 *  Non-JSON lines are skipped. Returns an async generator, so jobSkills can stop early on budget. */
export function fileToolTelemetry(logPath) {
  return async function* telemetry() {
    if (!logPath || !fs.existsSync(logPath)) return
    const rl = readline.createInterface({ input: fs.createReadStream(logPath, { encoding: 'utf8' }), crlfDelay: Infinity })
    try {
      for await (const line of rl) {
        let j
        try { j = JSON.parse(line) } catch { continue }
        if (j && j.kind && j.name) yield j
      }
    } finally { rl.close() }
  }
}

/** The injected-memory note in a generic message shape. Hosts with a stricter shape supply adapter.injectNote. */
export function defaultInjectNote(text) {
  return {
    id: randomUUID(),
    role: 'user',
    content: [{ type: 'text', text }],
    source: { kind: 'plugin', plugin: 'weave-memory', form: 'recall' },
  }
}
