// Converted from the private verify-hooks script, on a fake host event surface over a store built
// from the committed fixtures. It proves the hook logic is self-consistent, not that any particular
// host dispatches these shapes.
//   ① the injected note is **appended** — the original messages stay byte-identical (prefix caches survive)
//   ② within a session, each turn injects at most once and a card is never injected twice
//   ③ turn end triggers write-back: the session's content reaches the store (spans + watermark)
import { test } from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { createMemory } from '../src/engine.js'
import { tmpdir, rm, buildFixtureStore, collectLogger, memorySource, dialog, count } from './_helpers.mjs'

function fakeHost(logger) {
  const handlers = new Map()
  const registered = []
  const disposed = []
  const on = (name, fn) => { if (!handlers.has(name)) handlers.set(name, []); handlers.get(name).push(fn); return () => { disposed.push(name) } }
  const hooks = {
    onPreStep: (fn) => on('agent/pre-step', fn),
    onTurnStopping: (fn) => on('agent/turn-stopping', fn),
    onRequestError: (fn) => on('agent/request-error', fn),
  }
  const tools = { register: (t) => { registered.push(t); return () => { disposed.push('tool:' + t.name) } } }
  return { hooks, tools, handlers, registered, disposed, adapter: { hooks, tools, logger } }
}

let dir, mem, host, online, Q, SESSION, SESSION2, spansBefore, warns
const trace = (outcome) => mem.db.prepare('SELECT COUNT(*) c FROM recall_trace WHERE outcome=?').get(outcome).c

test.before(async () => {
  dir = tmpdir('weave-hooks-')
  const db = path.join(dir, 'hooks.sqlite')
  // 1. build the store offline, 2. attach to it online with a fake host (the original took a snapshot of a live store)
  const base = await buildFixtureStore(db)
  // the question is taken from a verbatim card already in the store (Chinese, 14..90 chars): this tests wiring, not retrieval quality
  const pick = base.db.prepare(
    "SELECT content FROM facts WHERE predicate='said' AND status='active' AND superseded_by IS NULL " +
    "AND length(content) BETWEEN 14 AND 90 AND content GLOB '*[一-龥]*' ORDER BY strength DESC LIMIT 1").get()
  Q = String(pick?.content || '').replace(/^原话：「/, '').replace(/」$/, '').slice(0, 120)
  spansBefore = count(base.db, 'spans')
  base.close()

  SESSION = 'session-online-' + Date.now()
  SESSION2 = 'session-online-err'
  const { logs, logger } = collectLogger()
  warns = logs.warn
  host = fakeHost(logger)
  const source = memorySource({
    // first turn is a sentence the writer-precision test proves yields a preference + a policy card
    [SESSION]: dialog(['我喜欢 TypeScript，并且以后都使用 pnpm。', '提交前要先跑回归测试。'], { baseTs: Date.UTC(2026, 3, 1) }),
    [SESSION2]: dialog(['lighthouse 项目的构建命令是 pnpm build:lighthouse。'], { baseTs: Date.UTC(2026, 3, 2) }),
  })
  mem = createMemory({ ...host.adapter, sessionSource: source }, { db, autoWriteMs: 40, sessionBudget: 2500, lock: false })
  await mem.init()
  online = mem.start()
})

test.after(() => { try { online?.stop() } catch {} mem?.close(); rm(dir) })

test('hooks: all three hook points and the tool are wired by start()', () => {
  assert.deepEqual([...host.handlers.keys()].sort(), ['agent/pre-step', 'agent/request-error', 'agent/turn-stopping'])
  assert.deepEqual(host.registered.map((t) => t.name), ['memory_recall'])
  assert.ok(Q.length >= 10, 'precondition: a question was picked: ' + JSON.stringify(Q))
  assert.equal(mem.db.prepare("SELECT value FROM meta WHERE key='loaded_code_md5'").get().value.length, 32, 'evidence row written')
})

test('hooks: precondition — the question recalls with an injection through the direct path', async () => {
  const direct = await mem.recall(Q, { sessionInjected: 0 })
  assert.ok(direct.hits.length > 0, 'hits=' + direct.hits.length)
  assert.ok(typeof direct.injection === 'string' && direct.injection.length > 0, 'direct recall yields an injection')
})

const base = () => [{ role: 'user', content: [{ type: 'text', text: Q }] }]
async function runStep(turn, step, session = SESSION) {
  const payload = { agent: { id: session }, turn, step, messages: base() }
  const prefixSnapshot = JSON.stringify(payload.messages)
  const decision = { kind: 'enter', messages: payload.messages }
  const out = await host.handlers.get('agent/pre-step')[0](payload, async () => decision)
  const appended = out.messages.slice(payload.messages.length)
  return {
    injected: appended.length > 0, appended,
    prefixIntact: JSON.stringify(out.messages.slice(0, payload.messages.length)) === prefixSnapshot,
    prefixFirst: out.messages[0],
    originalUntouched: JSON.stringify(decision.messages) === prefixSnapshot && out.messages !== decision.messages,
  }
}

test('hooks ①: turn 1 step 1 injects, appended at the end, prefix byte-identical', async () => {
  const r1 = await runStep(1, 1)
  assert.equal(r1.injected, true, 'first step of the first turn must inject')
  assert.equal(r1.prefixIntact, true, 'injection rewrote the original messages (would break prefix caches)')
  assert.equal(r1.prefixFirst.role, 'user')
  assert.equal(r1.originalUntouched, true, 'the decision object handed over by the host is not mutated; a new messages array is returned')
  assert.equal(r1.appended.length, 1, 'exactly one note')
  const n = r1.appended[0]
  assert.equal(n.role, 'user')
  assert.equal(typeof n.source?.kind, 'string')
  assert.notEqual(n.source?.kind, 'user', 'the note must not look like something the user said (the write path would re-split it)')
  assert.match(n.content[0].text, /\n/)
  assert.equal(trace('injected'), 1)
})

test('hooks ②: step 2 is gated, a replayed step is once-per-turn, and cards are never pushed twice', async () => {
  const r2 = await runStep(1, 2)
  assert.equal(r2.injected, false, 'step=2 injected (maxRecallStep=1 should gate it)')
  assert.equal(trace('skip-gate'), 1)
  const r2b = await runStep(1, 1)
  assert.equal(r2b.injected, false, 'same turn replayed injected again')
  assert.equal(trace('once-per-turn'), 1)
  const r3 = await runStep(2, 1)
  assert.equal(r3.prefixIntact, true)
  assert.equal(r3.injected, false, 'turn 2: every hit was already pushed in turn 1')
  assert.equal(trace('all-seen'), 1)
})

test('hooks ②: a different session starts with a clean slate', async () => {
  const r = await runStep(1, 1, SESSION2)
  assert.equal(r.injected, true)
  assert.equal(r.prefixIntact, true)
})

test('hooks ②: non-enter decisions and empty sessions are left untouched', async () => {
  const payload = { agent: { id: 'session-x' }, turn: 1, step: 1, messages: base() }
  const out = await host.handlers.get('agent/pre-step')[0](payload, async () => ({ kind: 'skip', messages: payload.messages }))
  assert.equal(out.kind, 'skip'); assert.equal(out.messages.length, 1)
  assert.equal(trace('not-enter'), 1)
  const out2 = await host.handlers.get('agent/pre-step')[0]({ agent: {}, turn: 1, step: 1, messages: base() }, async () => ({ kind: 'enter', messages: base() }))
  assert.equal(out2.messages.length, 1, 'no session id ⇒ no injection')
})

test('hooks ③: turn-stopping and request-error schedule write-back that lands spans and a watermark', async () => {
  host.handlers.get('agent/turn-stopping')[0]({ agent: { id: SESSION } })
  const nextResult = await host.handlers.get('agent/request-error')[0]({ agent: { id: SESSION2 } }, async () => ({ kind: 'enter' }))
  assert.deepEqual(nextResult, { kind: 'enter' }, 'request-error passes the rest of the chain\'s result through untouched')
  await new Promise((r) => setTimeout(r, 400))
  assert.ok(warns.every((w) => !/写回失败/.test(w)), 'no write-back warning: ' + warns.join(' | '))
})

test('hooks ③: the write-back really projected the new sessions', async () => {
  assert.equal(mem.db.prepare('SELECT COUNT(*) c FROM watermark WHERE session_id=?').get(SESSION).c, 1, 'watermark row for the session')
  assert.equal(mem.db.prepare('SELECT COUNT(*) c FROM watermark WHERE session_id=?').get(SESSION2).c, 1, 'watermark row for the error-path session')
  const spansAfter = count(mem.db, 'spans')
  assert.equal(spansAfter, spansBefore + 3, 'two user turns + one turn of the error-path session became spans: ' + spansBefore + ' → ' + spansAfter)
  assert.equal(count(mem.db, 'spans', "session_id='" + SESSION + "'"), 2, 'both user turns of the session became spans')
  assert.equal(count(mem.db, 'spans', "session_id='" + SESSION2 + "'"), 1)
  assert.ok(count(mem.db, 'facts', "session_id IN ('" + SESSION + "','" + SESSION2 + "')") >= 1, 'the projected turns produced candidate cards')
  assert.ok(mem.db.prepare('SELECT projected_max_seq FROM watermark WHERE session_id=?').get(SESSION).projected_max_seq >= 3)
  // a second write-back for the same session is a no-op (watermark honoured)
  await mem.ingestSession(SESSION)
  assert.equal(count(mem.db, 'spans', "session_id='" + SESSION + "'"), 2, 'no duplicate spans')
})

test('hooks: no warning was logged, no error row in the decision trace', () => {
  assert.deepEqual(warns, [])
  assert.equal(trace('error'), 0)
})

test('hooks: stop() disposes every hook and the tool; a second start() is a no-op before and works after', () => {
  const n = host.disposed.length
  online.stop()
  assert.equal(host.disposed.length, n + 4, 'three hooks + one tool disposed')
  online.stop()
  assert.equal(host.disposed.length, n + 4, 'idempotent')
  const again = mem.start()
  assert.equal(host.registered.length, 2, 're-registers the tool on a fresh start()')
  again.stop()
})
