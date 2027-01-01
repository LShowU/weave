// Converted from the private verify-writer-precision script: the zero-LLM fact extractor must write
// real preferences and policies, and must not turn orchestration templates or quoted references
// into facts about the user.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { heuristicFacts } from '../src/write.js'

const at = Date.UTC(2026, 0, 1)
const facts = (text) => heuristicFacts(text, at, 'writer-precision-fixture', 1, 2)
const objects = (rows, predicate) => rows.filter((row) => row.predicate === predicate).map((row) => row.object)

test('writer precision: positive preference and long-term policy are written', () => {
  const positive = facts('我喜欢 TypeScript，并且以后都使用 pnpm。')
  assert.ok(objects(positive, 'prefers').includes('TypeScript'), 'positive preference must be written')
  assert.ok(objects(positive, 'policy').includes('使用 pnpm'), 'positive long-term policy must be written')
  assert.ok(positive.every((row) => row.event_time === at && row.session_id === 'writer-precision-fixture'))
})

test('writer precision: an orchestration template never becomes a user fact', () => {
  const template = facts('你在执行任务图中的一个节点。只做这一件事，做完就停。')
  assert.equal(template.length, 0, 'orchestration template must not become a user fact')
})

test('writer precision: quoted reference text never becomes a fact', () => {
  const reference = facts('参考文档：请阅读 verify-writer-precision.mjs；这只是引用，不是我的偏好。')
  assert.equal(reference.length, 0, 'quoted reference text must not become a fact')
})

test('writer precision: same-name objects from different projects stay distinct', () => {
  const sameNameA = facts('项目甲位于 E:\\projA\\src\\index.js。')
  const sameNameB = facts('项目乙位于 E:\\projB\\src\\index.js。')
  const paths = [...objects(sameNameA, 'mentions'), ...objects(sameNameB, 'mentions')]
  assert.deepEqual(paths, ['E:\\projA\\src\\index.js', 'E:\\projB\\src\\index.js'], 'same-name objects from different projects must remain distinct')
})
