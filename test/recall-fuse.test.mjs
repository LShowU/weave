// Converted from the private verify-recall-fuse script: pure-function checks of the fused read path —
// reciprocal-rank fusion, provenance merge, dedup boundaries, filter mapping, lossless JSON.
import { test } from 'node:test'
import { strict as assert } from 'node:assert'
import { fuseRecall, buildSessionQuery, encodeCursor, decodeCursor } from '../src/recall-fuse.js'

const mem = (over = {}) => ({ score: 0.9, kind: 'episode', text: 'm', id: 1, cold: false, source: { sessionId: null, seq: null, endSeq: null }, via: ['memory'], ...over })
const ses = (over = {}) => ({ score: 0, kind: 'session', text: 's', id: null, cold: false, source: { sessionId: null, seq: null, endSeq: null }, via: ['sessions'], ...over })

test('fuse: the two arms interleave by RRF and scores never increase', () => {
  const out = fuseRecall(
    [mem({ id: 1, text: 'm1' }), mem({ id: 2, text: 'm2' })],
    [ses({ text: 's1', source: { sessionId: 's2', seq: 5, endSeq: 5 } })],
    8,
  )
  assert.equal(out.length, 3)
  for (let i = 1; i < out.length; i++) assert.ok(out[i - 1].score >= out[i].score)
  assert.deepEqual(out.slice(0, 2).map((h) => h.via[0]).sort(), ['memory', 'sessions'])
  assert.equal(out[0].score, out[1].score, 'the top of each arm gets the same RRF score')
})

test('fuse: a memory card whose provenance covers a session hit merges with it and sums the RRF', () => {
  const out = fuseRecall(
    [mem({ id: 2, text: 'memory text', source: { sessionId: 's1', seq: 10, endSeq: 20 } })],
    [ses({ text: 'snippet', source: { sessionId: 's1', seq: 15, endSeq: 15 } })],
    8,
  )
  assert.equal(out.length, 1)
  assert.deepEqual(out[0].via.sort(), ['memory', 'sessions'])
  const solo = fuseRecall([mem({ id: 2, text: 'memory text', source: { sessionId: 's1', seq: 10, endSeq: 20 } })], [], 8)
  assert.ok(out[0].score > solo[0].score, 'merged score exceeds the single-arm RRF')
})

test('fuse: merging is order-independent (session hit ahead of the memory card)', () => {
  const out = fuseRecall(
    [mem({ id: 2, text: 'memory text', source: { sessionId: 's1', seq: 10, endSeq: 20 } })],
    [ses({ text: 'snippet', source: { sessionId: 's1', seq: 15, endSeq: 15 } }), ses({ text: 'other', source: { sessionId: 's9', seq: 1, endSeq: 1 } })],
    8,
  )
  assert.equal(out.filter((h) => h.via.length > 1).length, 1)
})

test('fuse: no overlap, no merge', () => {
  const out = fuseRecall(
    [mem({ source: { sessionId: 's1', seq: 10, endSeq: 20 } })],
    [ses({ text: 'b', source: { sessionId: 's1', seq: 21, endSeq: 21 } })],
    8,
  )
  assert.equal(out.length, 2)
})

test('fuse: same prefix but different text is different evidence — both kept', () => {
  const out = fuseRecall([mem({ id: 1, text: '用户排斥：A 方案' }), mem({ id: 2, text: '用户排斥：B 方案' })], [], 8)
  assert.equal(out.length, 2)
})

test('fuse: same text but different provenance is different evidence — both kept', () => {
  const out = fuseRecall([
    mem({ id: 1, text: 'same', source: { sessionId: 's1', seq: 1, endSeq: 1 } }),
    mem({ id: 2, text: 'same', source: { sessionId: 's2', seq: 1, endSeq: 1 } }),
  ], [], 8)
  assert.equal(out.length, 2)
})

test('fuse: dedup only when text and provenance are both identical', () => {
  const out = fuseRecall([
    mem({ id: 1, text: 'same', source: { sessionId: 's1', seq: 1, endSeq: 1 } }),
    mem({ id: 1, text: 'same', source: { sessionId: 's1', seq: 1, endSeq: 1 } }),
  ], [], 8)
  assert.equal(out.length, 1)
})

test('fuse: merging honours the exact fact_evidence spans, not the whole card range', () => {
  const card = mem({ id: 7, text: 'memory', evidence: [[10, 12]], source: { sessionId: 's1', seq: 10, endSeq: 999 } })
  const outside = ses({ text: 'unrelated', source: { sessionId: 's1', seq: 500, endSeq: 500 } })
  const inside = ses({ text: 'same turn', source: { sessionId: 's1', seq: 11, endSeq: 11 } })
  assert.equal(fuseRecall([card], [outside], 8).filter((h) => h.via.length > 1).length, 0)
  assert.equal(fuseRecall([card], [inside], 8).filter((h) => h.via.length > 1).length, 1)
})

test('cursor: arm-qualified and round-trippable', () => {
  assert.equal(encodeCursor('sessions', 'abc'), 'sessions:abc')
  assert.deepEqual(decodeCursor('sessions:abc'), { arm: 'sessions', inner: 'abc' })
  assert.deepEqual(decodeCursor('sessions:'), { arm: 'sessions', inner: undefined })
  assert.equal(decodeCursor('abc'), null)
  assert.equal(encodeCursor('memory', 'x'), null)
})

test('fuse: output is lossless JSON (non-finite scores are sanitised)', () => {
  const out = fuseRecall([mem({ score: NaN, id: 3 })], [ses({ text: 'x' })], 8)
  const round = JSON.parse(JSON.stringify(out))
  assert.deepEqual(round, out)
  for (const h of out) assert.ok(h.rawScore === null || Number.isFinite(h.rawScore))
  assert.ok(Number.isFinite(out[0].score))
})

test('fuse: topK truncation', () => {
  const m = Array.from({ length: 10 }, (_, i) => mem({ id: i, text: 't' + i, score: 1 - i / 20 }))
  assert.equal(fuseRecall(m, [], 3).length, 3)
})

test('buildSessionQuery maps session and event filters / cursor', () => {
  const q = buildSessionQuery({ cwd: 'E:/x', parent_session_id: 'p1', created_after: 100, availability: ['live', 'bogus'], since: 200, until: 300, types: ['user/message'], cursor: 'c1' })
  assert.deepEqual(q.session.sessionFilters[0], { kind: 'cwd', values: ['E:/x'] })
  assert.deepEqual(q.session.sessionFilters[1], { kind: 'parent', values: ['p1'] })
  assert.deepEqual(q.session.sessionFilters[2], { kind: 'created-at', from: 100 })
  assert.deepEqual(q.session.sessionFilters[3], { kind: 'availability', values: ['live'] })
  assert.deepEqual(q.session.eventFilters[0], { kind: 'time', from: 200, to: 300 })
  assert.deepEqual(q.session.eventFilters[1], { kind: 'type', values: ['user/message'] })
  assert.equal(q.session.cursor, 'c1')
  assert.deepEqual(q.event.filters, q.session.eventFilters)
  assert.equal(q.event.cursor, 'c1')
})

test('buildSessionQuery: empty arguments produce no empty filters', () => {
  assert.deepEqual(buildSessionQuery({}), { event: {}, session: {} })
})
