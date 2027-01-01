// The command line, driven through the real binary (exit codes and stderr are what a user sees).
// Safety defaults under test: readers open read-only, writers refuse the live store unless told
// otherwise, every writer takes <db>.lock.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { runDemo, DEMO_QUERIES, displayWidth, firstInjected } from '../bin/weave.mjs'
import { acquireLock, lockPath } from '../src/lock.js'
import { tmpdir, rm, FIXTURES, sha256, PKG } from './_helpers.mjs'

const BIN = path.join(PKG, 'bin', 'weave.mjs')
const home = tmpdir('weave-home-')          // stands in for WEAVE_HOME so "live store" is a scratch path
const work = tmpdir('weave-cli-')
const DB = path.join(work, 'scratch.sqlite')
const LIVE = path.join(home, 'memory.sqlite')

function weave(args, extraEnv = {}) {
  const r = spawnSync(process.execPath, [BIN, ...args], { encoding: 'utf8', timeout: 90_000, env: { ...process.env, WEAVE_HOME: home, ...extraEnv } })
  return { code: r.status, out: r.stdout, err: r.stderr, json: (() => { try { return JSON.parse(r.stdout) } catch { return null } })() }
}
test.after(() => { rm(home); rm(work) })

test('usage: --help lists every command and the safety defaults; no command / unknown command exit 2', () => {
  const h = weave(['--help'])
  assert.equal(h.code, 0)
  for (const c of ['demo', 'ingest', 'curate', 'recall', 'stats', 'dedup']) assert.match(h.out, new RegExp('\\bweave ' + c + '\\b'), c)
  assert.match(h.out, /--allow-live-write/); assert.match(h.out, /--read-only/); assert.match(h.out, /zero-LLM agent memory/)
  assert.equal(weave([]).code, 2, 'no command')
  const u = weave(['frobnicate'])
  assert.equal(u.code, 2); assert.match(u.err, /unknown command "frobnicate"/)
})

test('ingest / curate / recall / stats on a scratch store (--json)', () => {
  const ing = weave(['ingest', '--dir', FIXTURES, '--db', DB, '--json'])
  assert.equal(ing.code, 0, ing.err)
  assert.equal(ing.json.report.sessions, 20); assert.equal(ing.json.report.errors, undefined)
  assert.equal(fs.existsSync(lockPath(DB)), false, 'lock released after the command')

  const cur = weave(['curate', '--db', DB, '--json'])
  assert.equal(cur.code, 0, cur.err)
  assert.equal(Object.values(cur.json.results).filter((v) => v && v.error).length, 0)
  assert.ok(cur.json.results.anchors.vecs > 200 && cur.json.results.verbatim.made > 200)

  const before = sha256(fs.readFileSync(DB))
  const sidecarBefore = sha256(fs.readFileSync(DB.replace(/\.sqlite$/, '') + '-anchors.bin'))
  const rec = weave(['recall', '--db', DB, '提交前要跑什么', '--json'])
  assert.equal(rec.code, 0, rec.err)
  assert.equal(rec.json.abstain, false); assert.ok(rec.json.hits.length > 0 && rec.json.injection.length > 0)
  assert.ok(rec.json.hits.every((h) => typeof h.score === 'number' && typeof h.text === 'string'))
  const ood = weave(['recall', '--db', DB, '网球发球应该怎么练', '--top-k', '3'])
  assert.equal(ood.code, 0); assert.match(ood.out, /abstain=true/)
  const st = weave(['stats', '--db', DB, '--json'])
  assert.equal(st.code, 0, st.err)
  assert.equal(st.json.readOnly, true, 'stats opens the store read-only')
  assert.equal(st.json.embedMode, 'hash'); assert.equal(st.json.degraded, false)
  assert.ok(st.json.factsActive >= 40)
  assert.equal(sha256(fs.readFileSync(DB)), before, 'recall/stats did not modify the store')
  assert.equal(sha256(fs.readFileSync(DB.replace(/\.sqlite$/, '') + '-anchors.bin')), sidecarBefore, '…nor the sidecar')
  assert.match(weave(['stats', '--db', DB]).out, /\[read-only\]/)

  const again = weave(['curate', '--db', DB, '--jobs', 'triage,decay', '--budget-ms', '5000'])
  assert.equal(again.code, 0, again.err)
  assert.match(again.out, /triage\s+skipped: throttled/)
})

test('safety: writers refuse the live (default) store unless --allow-live-write; nothing is created by the refusal', () => {
  const r = weave(['ingest', '--dir', FIXTURES, '--json'])
  assert.equal(r.code, 3, 'exit 3 = refused\n' + r.out + r.err)
  assert.match(r.err, /refusing to ingest into the live store/)
  assert.match(r.err, /--allow-live-write/)
  assert.equal(fs.existsSync(LIVE), false, 'the refused command created no store')
  const c = weave(['curate', '--json'])
  assert.equal(c.code, 3); assert.match(c.err, /refusing to curate the live store/)
  const d = weave(['dedup', '--apply', '--json'])
  assert.equal(d.code, 3); assert.match(d.err, /refusing to apply dedup to the live store/)
  const ok = weave(['ingest', '--dir', FIXTURES, '--allow-live-write', '--json'])
  assert.equal(ok.code, 0, ok.err)
  assert.equal(ok.json.db, LIVE)
  assert.equal(fs.existsSync(LIVE), true)
  assert.equal(fs.existsSync(lockPath(LIVE)), false)
})

test('safety: --read-only is invalid for writers; unknown jobs and missing arguments are usage errors', () => {
  const a = weave(['curate', '--db', DB, '--read-only'])
  assert.equal(a.code, 2); assert.match(a.err, /--read-only cannot be combined with curate/)
  const b = weave(['ingest', '--dir', FIXTURES, '--db', DB, '--read-only'])
  assert.equal(b.code, 2)
  const j = weave(['curate', '--db', DB, '--jobs', 'triage,wibble'])
  assert.equal(j.code, 2); assert.match(j.err, /unknown job "wibble"/)
  assert.equal(fs.existsSync(lockPath(DB)), false, 'a usage error never leaves a lock behind')
  const n = weave(['ingest', '--db', DB])
  assert.equal(n.code, 2); assert.match(n.err, /ingest needs --dir/)
  const nf = weave(['ingest', '--dir', path.join(work, 'nope'), '--db', DB])
  assert.equal(nf.code, 2); assert.match(nf.err, /sessions directory not found/)
  const rq = weave(['recall', '--db', DB])
  assert.equal(rq.code, 2); assert.match(rq.err, /recall needs a query/)
})

test('safety: a second writer on a locked store is refused with exit 3; readers still work', () => {
  const lock = acquireLock(DB)
  try {
    const r = weave(['curate', '--db', DB, '--json'])
  assert.equal(r.code, 3, r.out + r.err)
  assert.match(r.err, /^weave: another writer holds scratch\.sqlite\.lock \(pid=\d+/)
  assert.match(r.err, /stale lock is taken over automatically/)
    const st = weave(['stats', '--db', DB, '--json'])
    assert.equal(st.code, 0, 'readers coexist with a writer')
  } finally { lock.release() }
  assert.equal(weave(['curate', '--db', DB, '--jobs', 'decay', '--json']).code, 0)
})

test('a missing store is a usage error that tells the user what to run', () => {
  const r = weave(['stats', '--db', path.join(work, 'missing.sqlite')])
  assert.equal(r.code, 2); assert.match(r.err, /database not found.*run `weave ingest` first/)
})

test('dedup: dry run by default (read-only), --apply writes', () => {
  const before = sha256(fs.readFileSync(DB))
  const dry = weave(['dedup', '--db', DB, '--json'])
  assert.equal(dry.code, 0, dry.err)
  assert.equal(dry.json.applied, false)
  assert.equal(sha256(fs.readFileSync(DB)), before, 'dry run does not write')
  const apply = weave(['dedup', '--db', DB, '--apply', '--json'])
  assert.equal(apply.code, 0, apply.err)
  assert.equal(apply.json.applied, true)
})

test('demo --json: five queries, designed outcomes, well under 10 s, offline', () => {
  const r = weave(['demo', '--json'])
  assert.equal(r.code, 0, r.err)
  assert.equal(r.json.rows.length, 5)
  for (const row of r.json.rows) assert.equal(row.abstain, row.expect === 'abstain', JSON.stringify(row))
  assert.ok(r.json.ms < 10_000, 'ms=' + r.json.ms)
  assert.equal(r.json.stats.embedMode, 'hash'); assert.equal(r.json.stats.degraded, false)
  assert.equal(r.json.stats.topFacts, undefined, 'topFacts are stripped from the JSON output')
})

test('runDemo(): the human table has one aligned row per query and the designed outcomes', async () => {
  const lines = []
  const { rows, ms } = await runDemo({ log: (l) => lines.push(l) })
  assert.equal(rows.length, DEMO_QUERIES.length)
  assert.ok(ms < 10_000)
  assert.match(lines[0], /^weave demo — 20 sessions → \d+ spans → \d+ active cards \(hash embeddings, offline, \d+ ms\)/)
  for (const row of rows) {
    assert.equal(row.abstain, row.expect === 'abstain', JSON.stringify(row))
    assert.ok(row.abstain || row.injected.length > 0, 'an answered query names the card it injected: ' + JSON.stringify(row))
  }
  const hi = lines.findIndex((l) => l.includes('first injected card'))
  assert.ok(hi > 0, lines.join('\n'))
  const table = lines.slice(hi, hi + 1 + rows.length)
  assert.equal(table.length, 6, 'header + 5 rows')
  table.slice(1).forEach((l, i) => assert.ok(l.includes(rows[i].query.slice(0, 8)), 'row ' + i + ': ' + l))
  // alignment: the "want" column starts at the same display column in every data row
  const col = (l) => displayWidth(l.slice(0, l.search(/\s(preference|policy|path|issue|abstain)\s/)))
  const wants = table.slice(1).map(col)
  assert.ok(wants.every((w) => w === wants[0]), 'want column aligned: ' + wants.join(','))
  assert.match(lines[hi + 6], /^\s*$/)
  assert.equal(firstInjected({ injection: '相关记忆：\n- 以后提交前都跑 npm test [A+S]\n- 其他' }), '以后提交前都跑 npm test')
  assert.equal(firstInjected({ injection: '' }), '')
  assert.equal(firstInjected(null), '')
  assert.equal(displayWidth('提交前要跑什么？'), 16, 'CJK counts two columns')
  assert.equal(displayWidth('abc'), 3)
})
