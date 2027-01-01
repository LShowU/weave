// The host-neutral session source: a directory of <sessionId>.jsonl files, and the query service
// the read path talks to. Replaces the private host-store reader of the engine this project
// descends from.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { FileSessionSource, fileSessionQuery, toSessionEvent } from '../src/host/file-session-source.js'
import { createMemory } from '../src/engine.js'
import { tmpdir, rm, quiet, writeJsonlSessions, FIXTURES, count } from './_helpers.mjs'

const T = Date.UTC(2026, 0, 10)
const LINES = [
  { seq: 0, ts: T, kind: 'user', text: '我习惯用 pnpm 管理依赖。' },
  { seq: 1, ts: T + 1000, role: 'assistant', time: T + 1000, text: '好的。' },
  { seq: 2, ts: T + 2000, type: 'user/message', time: T + 2000, data: { message: { content: [{ type: 'text', text: 'typed line' }] } } },
  { seq: 3, ts: T + 3000, kind: 'user', text: '之前说过 pnpm 的缓存目录要定期清理。', source: 'plugin' },
  { seq: 4, ts: T + 4000, tool: 'read_file' },
  { seq: 5, ts: T + 5000, kind: 'tool', result: 'ok', isError: false },
  { seq: 6, ts: T + 6000, kind: 'user', text: '这句话是坏的 json' },
]

test('toSessionEvent: aliases, explicit types, tool lines, non-user sources, unclassifiable lines', () => {
  const u = toSessionEvent({ seq: 3, ts: 5, kind: 'user', text: 'hi' })
  assert.deepEqual(u, { seq: 3, type: 'user/message', time: 5, text: 'hi', isUser: true })
  assert.equal(toSessionEvent({ role: 'assistant', time: 7, text: 'ok' }, 1).type, 'assistant/message')
  assert.equal(toSessionEvent({ role: 'assistant', time: 7, text: 'ok' }, 1).seq, 1, 'fallback seq')
  assert.equal(toSessionEvent({ kind: 'tool', tool: 'run_shell' }, 0).toolName, 'run_shell', '`tool` is an alias for `call` (kind is still required)')
  assert.equal(toSessionEvent({ kind: 'tool', call: 'run_shell' }, 0).type, 'tool/call')
  const res = toSessionEvent({ kind: 'tool', result: 'x', isError: true }, 0)
  assert.equal(res.type, 'tool/result'); assert.equal(res.isError, true)
  assert.equal(toSessionEvent({ kind: 'tool' }, 0), null, 'tool line without call or result')
  assert.equal(toSessionEvent({ kind: 'system', text: 'x' }, 0), null, 'unknown kind')
  assert.equal(toSessionEvent({ type: 'user/message' }, 0).text, '', 'explicit type without data still classifies')
  assert.equal(toSessionEvent({ kind: 'user', text: 'note', source: 'plugin' }, 0).isUser, false, 'an injected note is not something the user said')
  assert.equal(toSessionEvent({ kind: 'user', text: 'note', source: 'subagent' }, 0).isUser, false)
  assert.equal(toSessionEvent(null, 0), null)
  assert.equal(toSessionEvent('x', 0), null)
  assert.ok(Number.isNaN(toSessionEvent({ seq: 'x', time: 'y', kind: 'user', text: 't' }).time), 'non-numeric time is NaN, not a throw')
  assert.ok(Number.isNaN(toSessionEvent({ seq: 'x', time: 'y', kind: 'user', text: 't' }).seq))
})

test('FileSessionSource: listing newest-first, since/limit filters, only *.jsonl, empty and unknown sessions', () => {
  const dir = tmpdir('weave-src-')
  try {
    writeJsonlSessions(dir, {
      a: [{ ts: T, kind: 'user', text: 'aaa' }, { ts: T + 1, kind: 'assistant', text: 'x' }],
      b: [{ ts: T + 10e3, kind: 'user', text: 'bbb' }],
      empty: [],
    })
    fs.writeFileSync(path.join(dir, 'notes.txt'), 'ignored')
    const src = new FileSessionSource(dir)
    const all = src.listSessions()
    assert.deepEqual(all.map((s) => s.sessionId), ['b', 'a'], 'newest first')
    assert.deepEqual(all[1], { sessionId: 'a', createdAt: T, nextSeq: 2, cwd: null, size: all[1].size })
    assert.deepEqual(src.listSessions(T + 5).map((s) => s.sessionId), ['b'], 'sinceMs')
    assert.deepEqual(src.listSessions(0, 1).map((s) => s.sessionId), ['b'], 'limit')
    assert.equal(src.nextSeq('a'), 2)
    assert.equal(src.nextSeq('empty'), 0)
    assert.equal(src.nextSeq('nope'), 0, 'unknown session')
    assert.deepEqual(src.readEvents('nope', -1, 100), [])
    src.close()
  } finally { rm(dir) }
})

test('FileSessionSource: torn lines are skipped, seq order is enforced, the cache follows file growth and new files', async () => {
  const dir = tmpdir('weave-src-')
  try {
    const file = path.join(dir, 's.jsonl')
    fs.writeFileSync(file, [
      JSON.stringify({ seq: 1, ts: T + 1, kind: 'user', text: 'second' }),
      '{ this line is torn',
      '',
      JSON.stringify({ seq: 0, ts: T, kind: 'user', text: 'first' }),
    ].join('\n') + '\n')
    const src = new FileSessionSource(dir)
    let evs = src.readEvents('s', -1, 100)
    assert.deepEqual(evs.map((e) => e.seq), [0, 1], 'sorted by seq, torn line dropped')
    assert.equal(src.nextSeq('s'), 2)
    // the file grows: the parser cache is keyed on size+mtime, so the new event shows up
    fs.appendFileSync(file, JSON.stringify({ seq: 2, ts: T + 2, kind: 'user', text: 'third' }) + '\n')
    evs = src.readEvents('s', -1, 100)
    assert.deepEqual(evs.map((e) => e.seq), [0, 1, 2])
    // window contract inherited from the original host reader: fromSeq <= seq < fromSeq + maxEvents
    assert.deepEqual(src.readEvents('s', 1, 2).map((e) => e.seq), [1, 2], 'fromSeq window')
    assert.deepEqual(src.readEvents('s', 0, 2).map((e) => e.seq), [0, 1], 'maxEvents window')
    assert.deepEqual(src.readEvents('s', -1, 2).map((e) => e.seq), [0], 'width is counted from fromSeq')
    assert.deepEqual(src.readEvents('s', 0, 0), [])
    assert.deepEqual(await src.readEventsAsync('s', 1, 10), src.readEvents('s', 1, 10), 'async variant agrees')
    // a new file appears: the directory index is refreshed on the directory's mtime
    fs.writeFileSync(path.join(dir, 't.jsonl'), JSON.stringify({ seq: 0, ts: T + 99, kind: 'user', text: 'later' }) + '\n')
    assert.equal(src.listSessions()[0].sessionId, 't')
    src.close()
  } finally { rm(dir) }
})

test('FileSessionSource.search: lexical over user/assistant text, per session or all, ranked and limited', () => {
  const dir = tmpdir('weave-src-')
  try {
    writeJsonlSessions(dir, {
      a: [{ ts: T, kind: 'user', text: 'pnpm cache cleanup steps' }, { ts: T + 1, kind: 'assistant', text: 'run pnpm store prune' }, { ts: T + 2, kind: 'tool', call: 'x' }],
      b: [{ ts: T + 10, kind: 'user', text: 'pnpm workspace file' }],
    })
    const src = new FileSessionSource(dir)
    const hits = src.search('pnpm prune')
    assert.equal(hits.length, 3)
    assert.equal(hits[0].snippet, 'run pnpm store prune', 'two overlapping terms outrank one')
    assert.equal(hits[0].type, 'assistant/message')
    assert.deepEqual(src.search('pnpm', { sessionId: 'b' }).map((h) => h.sessionId), ['b'])
    assert.equal(src.search('pnpm', { limit: 1 }).length, 1)
    assert.deepEqual(src.search('zzzz'), [])
    assert.deepEqual(src.search(''), [])
    src.close()
  } finally { rm(dir) }
})

test('fileSessionQuery: the service shape the sessions arm and the direct modes use', async () => {
  const dir = tmpdir('weave-src-')
  try {
    writeJsonlSessions(dir, {
      a: [{ ts: T, kind: 'user', text: 'pnpm cache cleanup' }, { ts: T + 1, kind: 'assistant', text: 'ok' }, { ts: T + 2, kind: 'user', text: 'more about pnpm cache' }],
      b: [{ ts: T + 10e3, kind: 'user', text: 'nothing relevant' }],
    })
    const sq = fileSessionQuery(new FileSessionSource(dir))
    for (const k of ['searchSessions', 'searchEvents', 'listSessions', 'filterSessions', 'readEvent', 'traceEvent', 'traceSession']) assert.equal(typeof sq[k], 'function', k)

    const s1 = await sq.searchSessions({ query: 'pnpm cache', limit: 1 })
    assert.equal(s1.items.length, 1)
    assert.equal(s1.items[0].header.id, 'a')
    assert.equal(s1.items[0].bestMatch.snippet, 'more about pnpm cache')
    assert.equal(s1.nextCursor, '1', 'more pages follow')
    const s2 = await sq.searchSessions({ query: 'pnpm cache', limit: 1, cursor: '1' })
    assert.equal(s2.items[0].bestMatch.snippet, 'pnpm cache cleanup')
    assert.equal(s2.nextCursor, null, 'last page')
    const filt = await sq.searchSessions({ query: 'pnpm', eventFilters: [{ kind: 'type', values: ['assistant/message'] }] })
    assert.deepEqual(filt.items, [], 'type filter applied')
    const timeF = await sq.searchSessions({ query: 'pnpm', eventFilters: [{ kind: 'time', from: T + 1, to: T + 3 }] })
    assert.deepEqual(timeF.items.map((i) => i.bestMatch.snippet), ['more about pnpm cache'])
    assert.equal((await sq.searchEvents({ query: 'pnpm', sessionId: 'b' })).items.length, 0)

    const rows = await sq.listSessions()
    assert.deepEqual(rows.map((r) => r.header.id).sort(), ['a', 'b'])
    assert.equal(rows[0].persisted, true)
    assert.deepEqual((await sq.filterSessions([{ kind: 'created-at', from: T + 5 }])).map((r) => r.header.id), ['b'])
    assert.deepEqual((await sq.filterSessions([{ kind: 'availability', values: ['live'] }])), [], 'files are never live')
    assert.deepEqual((await sq.filterSessions([{ kind: 'cwd', values: ['x'] }])), [], 'files carry no cwd')

    const w = await sq.readEvent({ sessionId: 'a', seq: 1, before: 1, after: 1 })
    assert.deepEqual([w.startSeq, w.endSeq], [0, 2])
    assert.equal(w.target.type, 'assistant/message')
    assert.equal(w.events[0].data.message.content[0].text, 'pnpm cache cleanup')
    assert.deepEqual(await sq.readEvent({ sessionId: 'a', seq: 9 }), { startSeq: null, endSeq: null, target: null, events: [] })
    assert.deepEqual(await sq.traceEvent({ sessionId: 'a', seq: 1 }), { target: null, replacedBy: [] })
    assert.deepEqual(await sq.traceSession('a'), { ancestors: [], descendants: [] })
  } finally { rm(dir) }
})

test('engine over a JSONL directory: config.sessions creates the source, the tool\'s session arm answers from the files', async () => {
  const dir = tmpdir('weave-src-')
  try {
    const db = path.join(dir, 'm.sqlite')
    const mem = createMemory({}, { db, sessions: FIXTURES, logger: quiet })
    try {
      assert.ok(mem.adapter.sessionSource instanceof FileSessionSource)
      assert.equal(mem.adapter.sessionQuery, null, 'a plain directory offers no lineage service unless the host wires one')
      await mem.init()
      const ing = await mem.ingest({ sinceDays: 3650, limit: 1000 })
      assert.equal(ing.sessions, 20)
      assert.ok(ing.spans > 250 && ing.candidates > 100, JSON.stringify(ing))
      await mem.curate({ budgetMs: 60000 })
      // a host that does want the sessions arm passes the service through the adapter
      const mem2 = createMemory({ sessionSource: new FileSessionSource(FIXTURES), sessionQuery: fileSessionQuery(new FileSessionSource(FIXTURES)) }, { db, readOnly: true, logger: quiet })
      try {
        await mem2.init()
        const r = await mem2.recallTool({ query: '迁移脚本', scope: 'sessions' })
        assert.deepEqual(r.degraded, [])
        assert.ok(r.hits.length > 0 && r.hits.every((h) => h.kind === 'session'), 'file-backed session hits')
        const ctx = await mem2.recallTool({ query: '迁移脚本', scope: 'memory', context: 1 })
        assert.ok(ctx.hits.length > 0)
        assert.deepEqual(ctx.degraded, [])
        assert.ok(ctx.hits.slice(0, 3).some((h) => Array.isArray(h.context)), 'context windows are attached from the files')
      } finally { mem2.close() }
      // plugin-sourced notes never become spans (the write path only splits real user turns)
      assert.equal(count(mem.db, 'spans', "user_head LIKE '%[memory]%' OR user_head LIKE '%相关记忆%'"), 0)
    } finally { mem.close() }
  } finally { rm(dir) }
})
