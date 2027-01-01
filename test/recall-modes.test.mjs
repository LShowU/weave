// Converted from the private verify-recall-modes script: argument routing of the direct read modes,
// against a fake sessionQuery service (no host involved).
import { test } from 'node:test'
import { strict as assert } from 'node:assert'
import path from 'node:path'
import { createMemory } from '../src/engine.js'
import { tmpdir, rm, quiet } from './_helpers.mjs'

const calls = []
const fake = {
  searchSessions: async (req) => { calls.push(['searchSessions', req]); return { items: [] } },
  searchEvents: async () => ({ items: [] }),
  listSessions: async () => [{ header: { id: 's1', createdAt: 1, cwd: 'E:/x' }, live: true, persisted: true }],
  filterSessions: async (f) => { calls.push(['filterSessions', f]); return [{ header: { id: 's2', createdAt: 2, cwd: 'E:/y' }, live: false, persisted: true }] },
  readEvent: async (req) => { calls.push(['readEvent', req]); return { startSeq: 1, endSeq: 3, target: { seq: 2 }, events: [{ seq: 1, type: 'user/message', time: 11, surface: 'current', data: { message: { content: [{ type: 'text', text: 'hello' }] } } }] } },
  traceEvent: async (req) => { calls.push(['traceEvent', req]); return { target: { seq: 2 }, replacedBy: [9] } },
  traceSession: async (id) => { calls.push(['traceSession', id]); return { ancestors: ['p1'], descendants: [] } },
}

const dirs = []
function system(extraAdapter = {}, extraConfig = {}) {
  const dir = tmpdir('weave-modes-')
  dirs.push(dir)
  return createMemory({ sessionQuery: fake, logger: quiet, ...extraAdapter }, { db: path.join(dir, 'm.sqlite'), lock: false, ...extraConfig })
}
test.after(() => { for (const d of dirs) rm(d) })

test('mode=recent lists sessions and truncates to topK', async () => {
  const sys = system()
  try {
    const r = await sys.recallTool({ mode: 'recent', topK: 1 })
    assert.equal(r.mode, 'recent'); assert.equal(r.sessions.length, 1); assert.equal(r.sessions[0].id, 's1')
    assert.equal(r.sessions[0].cwd, 'E:/x'); assert.equal(r.sessions[0].live, true)
  } finally { sys.close() }
})

test('mode=recent + cwd goes through filterSessions', async () => {
  const sys = system()
  try {
    calls.length = 0
    const r = await sys.recallTool({ mode: 'recent', cwd: 'E:/y' })
    assert.deepEqual(calls[0][1], [{ kind: 'cwd', values: ['E:/y'] }]); assert.equal(r.sessions[0].id, 's2')
  } finally { sys.close() }
})

test('mode=event needs seq and returns the window with text', async () => {
  const sys = system()
  try {
    const r = await sys.recallTool({ mode: 'event', session_id: 's1', seq: 2, before: 3, after: 4 })
    assert.equal(r.events[0].text, 'hello'); assert.equal(r.startSeq, 1)
  } finally { sys.close() }
})

test('mode=event without seq is an error', async () => {
  const sys = system()
  try {
    const r = await sys.recallTool({ mode: 'event', session_id: 's1' })
    assert.match(r.error, /seq/)
  } finally { sys.close() }
})

test('direct modes without session_id are an error', async () => {
  const sys = system()
  try {
    for (const mode of ['event', 'trace', 'lineage']) assert.match((await sys.recallTool({ mode })).error, /session_id/)
  } finally { sys.close() }
})

test('mode=trace routes to traceEvent', async () => {
  const sys = system()
  try {
    const r = await sys.recallTool({ mode: 'trace', session_id: 's1', seq: 2 })
    assert.deepEqual(r.replacedBy, [9])
  } finally { sys.close() }
})

test('mode=lineage routes to traceSession', async () => {
  const sys = system()
  try {
    const r = await sys.recallTool({ mode: 'lineage', session_id: 's1' })
    assert.deepEqual(r.ancestors, ['p1'])
  } finally { sys.close() }
})

test('before/after are clamped to [0, 50]', async () => {
  const sys = system()
  try {
    calls.length = 0
    await sys.recallTool({ mode: 'event', session_id: 's1', seq: 2, before: 999, after: -5 })
    const req = calls.find((c) => c[0] === 'readEvent')[1]
    assert.equal(req.before, 50); assert.equal(req.after, 0)
  } finally { sys.close() }
})

test('scope=auto always runs the session arm, even when memory already fills topK', async () => {
  const sys = system()
  try {
    let memCalls = 0, sesCalls = 0
    sys._memoryHits = async () => { memCalls++; return { hits: Array.from({ length: 5 }, (_, i) => ({ score: 1 - i / 10, kind: 'episode', text: 'm' + i, id: i + 1, cold: false, confidence: 'high', evidence: null, source: { sessionId: null, seq: null, endSeq: null }, via: ['memory'] })), abstain: false } }
    sys._sessionHits = async () => { sesCalls++; return { hits: [], nextCursor: null } }
    const r = await sys.recallTool({ query: 'q', scope: 'auto', topK: 5 })
    assert.equal(memCalls, 1); assert.equal(sesCalls, 1)
    assert.deepEqual(r.degraded, [])
    assert.equal(r.hits.length, 5)
  } finally { sys.close() }
})

test('a failing session arm is reported in degraded with its reason', async () => {
  const sys = system()
  try {
    sys._memoryHits = async () => ({ hits: [], abstain: true })
    sys._queryService = () => { throw new Error('no service') }
    const r = await sys.recallTool({ query: 'q', scope: 'sessions' })
    assert.ok(r.degraded.some((x) => x.startsWith('sessions:')), JSON.stringify(r.degraded))
    assert.match(r.degraded[0], /no service/)
    assert.equal(r.abstain, true)
  } finally { sys.close() }
})

test('a cursor runs only the session arm and does not replay the memory page', async () => {
  const sys = system()
  try {
    let memCalls = 0, sesCalls = 0, cursorSeen = null
    sys._memoryHits = async () => { memCalls++; return { hits: [], abstain: true } }
    sys._sessionHits = async (q, k, sid, opts) => { sesCalls++; cursorSeen = opts.session.cursor; return { hits: [], nextCursor: null } }
    await sys.recallTool({ query: 'q', scope: 'auto', cursor: 'sessions:abc' })
    assert.equal(memCalls, 0); assert.equal(sesCalls, 1); assert.equal(cursorSeen, 'abc')
  } finally { sys.close() }
})

test('search: empty query and unknown mode are handled without touching any service', async () => {
  const sys = system()
  try {
    calls.length = 0
    assert.equal((await sys.recallTool({ query: '   ' })).error, 'query 必填')
    const r = await sys.recallTool({ query: 'q', mode: 'bogus', scope: 'memory' })
    assert.equal(r.scope, 'memory'); assert.equal(calls.length, 0, 'scope=memory never asks the session service')
  } finally { sys.close() }
})
