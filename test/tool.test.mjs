// Converted from the private verify-tool script, over a store built from the committed fixtures.
// ① a host with a tools surface gets memory_recall registered by start()
// ② execute really queries: legal result shape (embedMode / abstain / hits), hits carry score/kind/text/id
// ③ read-only: executing never writes facts or spans
// ④ control: an empty query is rejected (the argument gate has teeth)
import { test } from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { createMemory } from '../src/engine.js'
import { validate } from '../src/json-schema.js'
import { tmpdir, rm, buildFixtureStore, collectLogger } from './_helpers.mjs'

const QUERY = '迁移脚本放在哪里'
const dirs = []
const store = () => path.join(dirs[0], 'tool.sqlite')
const rows = (table) => Number(new DatabaseSync(store(), { readOnly: true }).prepare(`SELECT COUNT(*) n FROM "${table}"`).get().n)

function hostTools() {
  const registered = []
  const disposed = []
  const tools = { register: (t) => { registered.push(t); return () => { disposed.push(t.name) } } }
  return { tools, registered, disposed }
}

test.before(async () => { dirs.push(tmpdir('weave-tool-')); const m = await buildFixtureStore(store()); m.close() })
test.after(() => { for (const d of dirs) rm(d) })

test('tool ① ② ④: registered, executable, legal shape, and the argument gate bites', async () => {
  const h = hostTools()
  const { logs, logger } = collectLogger()
  const mem = createMemory({ tools: h.tools, logger }, { db: store(), lock: false })
  try {
    await mem.init()
    const online = mem.start()
    assert.deepEqual(h.registered.map((t) => t.name), ['memory_recall'])
    const tool = h.registered[0]
    assert.equal(typeof tool.description, 'string')
    assert.equal(tool.parameters.type, 'object')
    assert.ok(tool.parameters.properties.query, 'query is declared')
    assert.deepEqual(tool.parameters.properties.mode.enum, ['search', 'recent', 'event', 'trace', 'lineage'])
    assert.deepEqual(Object.keys(tool).sort(), ['description', 'execute', 'name', 'parameters'], 'host-neutral shape: no host-specific render/schema fields')
    // the schema is valid for the bundled JSON-Schema validator and accepts a typical call
    assert.deepEqual(validate(tool.parameters, { query: 'q', topK: 5, scope: 'memory', types: ['user/message'] }), { query: 'q', topK: 5, scope: 'memory', types: ['user/message'] })
    assert.throws(() => validate(tool.parameters, { query: 5 }), /query/, 'the validator sees the schema')

    const before = { facts: rows('facts'), spans: rows('spans'), fts: rows('facts_fts') }
    const exec = await tool.execute({ query: QUERY, scope: 'memory' })
    assert.equal(typeof exec.embedMode, 'string')
    assert.equal(typeof exec.abstain, 'boolean')
    assert.ok(Array.isArray(exec.hits) && exec.hits.length > 0, 'hits=' + (exec.hits?.length))
    for (const hit of exec.hits) {
      assert.equal(typeof hit.score, 'number'); assert.equal(typeof hit.text, 'string'); assert.equal(typeof hit.kind, 'string')
      assert.ok(hit.id != null)
    }
    assert.deepEqual(exec.degraded, [], 'scope=memory never touches the session service')
    const after = { facts: rows('facts'), spans: rows('spans'), fts: rows('facts_fts') }
    assert.deepEqual(after, before, 'the tool must not write')
    assert.deepEqual(logs.warn, [])

    const empty = await tool.execute({ query: '' })
    assert.match(empty.error, /query/)
    const blank = await tool.execute({ query: '   ' })
    assert.match(blank.error, /query/)
    assert.equal((await tool.execute({})).error, 'query 必填')

    // default scope (auto) without a session service: memory answers, the session arm is reported as degraded
    const auto = await tool.execute({ query: QUERY })
    assert.ok(auto.hits.length > 0)
    assert.equal(auto.degraded.length, 1)
    assert.match(auto.degraded[0], /^sessions:sessionQuery service unavailable/)

    online.stop()
    assert.deepEqual(h.disposed, ['memory_recall'], 'stop() unregisters the tool')
  } finally { mem.close() }
})

test('tool ③: on a read-only engine the tool is still registered and executable, and still writes nothing', async () => {
  const h = hostTools()
  const mem = createMemory({ tools: h.tools, logger: collectLogger().logger }, { db: store(), readOnly: true })
  try {
    await mem.init()
    assert.equal(mem.readOnly, true)
    const online = mem.start()
    assert.equal(h.registered.length, 1, 'read-only: tool registered')
    const before = { facts: rows('facts'), spans: rows('spans'), trace: rows('recall_trace') }
    const exec = await h.registered[0].execute({ query: QUERY, scope: 'memory' })
    assert.ok(exec.hits.length > 0 && exec.embedMode === 'hash')
    const direct = await h.registered[0].execute({ query: QUERY, mode: 'recent' })
    assert.match(direct.error, /sessionQuery service unavailable/)
    await mem.ingestSession?.('nope').catch(() => {})
    assert.deepEqual({ facts: rows('facts'), spans: rows('spans'), trace: rows('recall_trace') }, before, 'no writes through the tool on a read-only store')
    online.stop()
  } finally { mem.close() }
})
