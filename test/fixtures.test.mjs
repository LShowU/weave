// The synthetic session fixtures: deterministic, bounded, free of real personal data, and the
// committed files are exactly what the generator produces.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { generateSessions, totalBytes, checkSessions, DEFAULT_OUT, FIXTURE_SEED, FIXTURE_COUNT, mulberry32 } from './fixtures/gen-sessions.mjs'
import { toSessionEvent } from '../src/host/file-session-source.js'

const sessions = generateSessions()
const parse = (text) => text.split('\n').filter(Boolean).map((l) => JSON.parse(l))

test('fixtures: deterministic — same seed, same bytes; a different seed changes them', () => {
  const again = generateSessions()
  assert.deepEqual([...again.keys()], [...sessions.keys()])
  for (const [id, text] of sessions) assert.equal(again.get(id), text)
  const other = generateSessions({ seed: FIXTURE_SEED + 1 })
  assert.notEqual(other.get([...other.keys()][0]), sessions.get([...sessions.keys()][0]))
  assert.equal(mulberry32(1)(), mulberry32(1)(), 'the PRNG is seed-stable')
})

test('fixtures: the committed files are byte-identical to what the generator produces', () => {
  const problems = checkSessions(DEFAULT_OUT, sessions)
  assert.deepEqual(problems, [], 'fixtures are stale — run: node test/fixtures/gen-sessions.mjs --write')
  const onDisk = fs.readdirSync(DEFAULT_OUT).filter((f) => f.endsWith('.jsonl'))
  assert.equal(onDisk.length, FIXTURE_COUNT)
})

test('fixtures: 20 sessions, well under 300 KB, every line is a classified event with ascending seq', () => {
  assert.equal(sessions.size, FIXTURE_COUNT)
  assert.ok(totalBytes(sessions) < 300 * 1024, 'bytes=' + totalBytes(sessions))
  assert.ok(totalBytes(sessions) > 20 * 1024, 'not trivially small')
  let events = 0
  for (const [id, text] of sessions) {
    assert.match(id, /^fixture-\d{2}-(aurora|lighthouse|quill)$/)
    const rows = parse(text)
    assert.ok(rows.length >= 20, id + ' has ' + rows.length + ' events')
    rows.forEach((r, i) => {
      assert.equal(r.seq, i, id + ' seq ' + i)
      assert.ok(Number.isInteger(r.ts) && r.ts > 0)
      assert.ok(toSessionEvent(r, i), id + ' line ' + i + ' is not a classifiable event')
      assert.ok(r.ts >= rows[Math.max(0, i - 1)].ts, 'time never goes backwards')
    })
    events += rows.length
  }
  assert.ok(events > 600, 'events=' + events)
})

test('fixtures: repeated facts across sessions in both languages, plugin-sourced notes, one forget request', () => {
  const all = [...sessions.values()].join('\n')
  const sessionsWith = (s) => [...sessions.values()].filter((t) => t.includes(s)).length
  assert.ok(sessionsWith('pnpm') >= 8, 'the preference recurs in many sessions: ' + sessionsWith('pnpm'))
  assert.ok(sessionsWith('EACCES') >= 6)
  for (const p of ['migrate.sql', 'build.mjs', 'notes.db']) assert.ok(sessionsWith(p) >= 3, 'path fact recurs: ' + p)
  assert.ok(sessionsWith('npm test') >= 5, 'a policy recurs')
  assert.match(all, /Please summarize/, 'English turns present')
  assert.match(all, /[\u4e00-\u9fa5]{4,}/, 'Chinese turns present')
  const plugin = parse(all).filter((r) => r.source === 'plugin')
  assert.ok(plugin.length >= 20, 'plugin-sourced notes: ' + plugin.length)
  for (const p of plugin) assert.equal(p.kind, 'user', 'an injected note looks like a user line but is marked source=plugin')
  const FORGET = '忘掉 git rebase 那条，这条作废了，从今起按新规范来。'
  assert.equal([...sessions.values()].filter((t) => t.includes(FORGET)).length, 1, 'exactly one forget request')
  assert.ok(sessions.get('fixture-08-lighthouse').includes(FORGET), '…in session index 7, deterministically')
  assert.ok(FORGET.length >= 24, 'short utterances never reach the verbatim/forget branch (VERBATIM_MIN)')
  // the inherited forget matcher ORs every 2-char piece of the target: each piece must occur in exactly
  // one distinct utterance (the git-rebase preference), so the demo forget is a precise retraction
  const userTexts = parse(all).filter((r) => r.kind === 'user').map((r) => r.text)
  for (const piece of FORGET.replace('忘掉', '').match(/[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}/gi)) {
    const hits = new Set(userTexts.filter((t) => t.includes(piece)))
    assert.ok(hits.size <= 2, `piece "${piece}" appears in ${hits.size} distinct utterances`)
  }
})

test('fixtures: no personal data — no real home directories, drives outside the fictional workspace, emails, keys or host names', () => {
  const all = [...sessions.values()].join('\n')
  for (const bad of [/C:\\Users/i, /\/home\//, /\/Users\//, /@[\w-]+\.(com|cn|org|net)/, /\b22331\b/, /\bDSH\b/, /hf-mirror|github\.com|huggingface/, /\bsk-[A-Za-z0-9]{10,}/, /ghp_[A-Za-z0-9]{10,}/, /\bEACCES_[A-Z0-9]{8,}\b/]) {
    assert.doesNotMatch(all, bad, String(bad))
  }
  const drives = new Set([...all.matchAll(/\b([A-Z]):\\/g)].map((m) => m[1]))
  assert.deepEqual([...drives], ['D'], 'only the fictional D:\\work\\… paths appear')
})

test('fixtures: generator CLI — --check passes, default run is a no-op', () => {
  const r = (args) => spawnSync(process.execPath, [path.join(PKG, 'test', 'fixtures', 'gen-sessions.mjs'), ...args], { encoding: 'utf8' })
  const ok = r(['--check'])
  assert.equal(ok.status, 0, ok.stderr)
  assert.match(ok.stdout, /fixtures up to date: 20 sessions/)
  const none = r([])
  assert.equal(none.status, 0, none.stderr)
  assert.match(none.stdout, /no flags: nothing written/, 'no flags ⇒ usage line only, nothing written')
  assert.deepEqual(checkSessions(DEFAULT_OUT, sessions), [])
  const stale = r(['--check', '--out', path.join(os.tmpdir(), 'weave-fixtures-missing-' + process.pid)])
  assert.equal(stale.status, 1)
  assert.match(stale.stderr, /fixtures out of date/)
  assert.match(stale.stderr, /directory not found/, 'a missing directory is reported, not a crash')
})

import { spawnSync } from 'node:child_process'
import os from 'node:os'
const PKG = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..')
