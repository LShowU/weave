#!/usr/bin/env node
// test/fixtures/gen-sessions.mjs —— deterministic synthetic session fixtures.
//
//   node test/fixtures/gen-sessions.mjs --write [--out <dir>] [--seed N]
//   node test/fixtures/gen-sessions.mjs --check            (regenerate in memory, compare with the committed files)
//
// 20 sessions × ~30 turns of plausible (entirely fake, non-personal) conversation between a
// developer and an assistant, mixed Chinese / English, with facts that repeat across sessions so
// recall has something to find: preferences, standing policies, tool choices, recurring issues,
// project paths. Everything is derived from a seeded PRNG — no clock, no randomness, no network —
// so the committed JSONL is byte-for-byte reproducible (fixtures.test.mjs proves it).
//
// Event shape (see src/host/file-session-source.js): { seq, ts, kind, text | call | result, source?, isError? }
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const FIXTURE_SEED = 20260101
export const FIXTURE_COUNT = 20
export const BASE_TS = Date.UTC(2026, 0, 5, 9, 0, 0)   // fixed epoch; the generator never reads the clock

/** mulberry32 — tiny seeded PRNG, same construction recall.js uses for its probes. */
export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/* ── the fictional world: a small studio, three projects, one developer "Lin" ── */
const PROJECTS = [
  { name: 'aurora', desc: '数据管道', path: 'D:\\work\\aurora', entry: 'migrate.sql', stack: ['Python', 'SQLite', 'pnpm'] },
  { name: 'lighthouse', desc: '文档站点', path: 'D:\\work\\lighthouse', entry: 'build.mjs', stack: ['TypeScript', 'vite', 'node'] },
  { name: 'quill', desc: '笔记应用', path: 'D:\\work\\quill', entry: 'notes.db', stack: ['TypeScript', 'electron', 'sqlite'] },
]
/** Facts that recur across sessions. Each entry: [utterance template, kind it should become, weight]. */
const RECURRING = [
  ['我习惯用 pnpm 管理依赖，别再用 npm 了。', 'preference', 5],
  ['我喜欢 TypeScript 的严格模式，以后新项目都打开它。', 'preference', 3],
  ['我偏好简洁的答复，别贴整段代码，先给结论。', 'preference', 2],
  ['以后提交前都跑 npm test，别跳过，哪怕只是改了文档。', 'policy', 5],
  ['以后写用户文档一律用中文，代码注释保持英文。', 'policy', 3],
  ['不要在周五下午部署，以前这样搞坏过两次线上配置。', 'policy', 3],
  ['我们把 lighthouse 的构建工具换成 vite 之后构建快了三倍。', 'uses', 2],
  ['aurora 的数据校验改用 schema 文件来做，不再手写校验函数。', 'uses', 2],
  ['部署脚本报权限错误 EACCES，检查一下 CI 的 umask 设置。', 'issue', 3],
  ['lighthouse 的构建在低内存机器上超时，把 sourcemap 关掉试试。', 'issue', 2],
  ['quill 的本地数据库在并发写入时会损坏，需要加一个写锁。', 'issue', 2],
  ['max_tokens 上限是 4096，超过这个值请求会被直接拒绝。', 'constraint', 2],
  ['我是负责数据平台的后端工程师，主要维护 aurora。', 'identity', 2],
]
const PATH_LINES = [
  'aurora 的迁移脚本放在 D:\\work\\aurora\\migrate.sql，每次改表结构都要更新它。',
  'lighthouse 的构建入口是 D:\\work\\lighthouse\\build.mjs，改配置前先读一遍。',
  'quill 的数据库文件在 D:\\work\\quill\\notes.db，备份的时候记得先停掉应用。',
]
const FILLERS = ['继续', '好的', '试试', '为什么这么慢', '做', '嗯', '再试试', '结束了吗']
const EN_ASK = [
  'Please summarize the migration plan for aurora in three bullets.',
  'Add a short changelog entry for the pnpm switch.',
  'Why does the lighthouse build emit a warning about sourcemaps?',
  'Draft a checklist for the Friday release freeze.',
  'Explain how the quill write lock should behave during sync.',
]
const EN_REPLY = [
  'Here is a three-bullet summary: schema validation, backfill, and a rollback step.',
  'Added: "Switched the package manager to pnpm; lockfile regenerated."',
  'The warning comes from disabled sourcemaps; it is safe to ignore in CI.',
  'Checklist: freeze commits, run tests, tag, then deploy on Monday.',
  'The write lock should be advisory and time-boxed to five seconds.',
]
const PLUGINS = [
  '【跨会话记忆（自动召回，可能不完整）】\n◆ 稳定画像\n- 长期约定：以后提交前都跑 npm test  [P]',
  '【跨会话记忆（自动召回，可能不完整）】\n◆ 环境与项目\n- 使用/切换到：vite  [S]',
]
const CN_ASK = [
  '帮我把 {project} 的 {desc}配置梳理一遍，列出需要改的文件。',
  '{project} 这周的任务图里下一步是什么？',
  '看看 {project} 的测试覆盖率报告，指出最薄弱的模块。',
  '给 {project} 写一段发布说明，重点讲稳定性改进。',
  '{project} 的日志里出现重复的错误行，帮我分析原因。',
]
const CN_REPLY = [
  '梳理结果：需要调整构建配置、环境变量示例和一份部署文档，共三个文件。',
  '下一步是补齐集成测试，然后再动数据模型。',
  '覆盖率最低的是错误处理分支，建议先给重试逻辑补测试。',
  '发布说明：本次聚焦稳定性，修复了并发写入时的锁竞争问题。',
  '重复的错误行来自重试逻辑没有退避，建议加上指数退避。',
]

/** Build one session as an array of event objects. */
function buildSession(rng, index) {
  const events = []
  let seq = 0
  const project = PROJECTS[index % PROJECTS.length]
  const day = BASE_TS + index * 86400e3 + Math.floor(rng() * 3600e3)
  let ts = day
  const push = (ev) => { events.push({ seq: seq++, ts, ...ev }); ts += 15e3 + Math.floor(rng() * 90e3) }
  push({ kind: 'user', text: '你好，今天处理 ' + project.name + ' 的事情。' })
  push({ kind: 'assistant', text: '好的，我已了解上下文，先从最紧急的一项开始。' })
  // a recurring fact near the start of every session
  const pick = () => { let r = rng(); for (const [line, , w] of RECURRING) { r -= w / 30; if (r <= 0) return line } return RECURRING[0][0] }
  push({ kind: 'user', text: pick() })
  push({ kind: 'assistant', text: '记下了，这条我会作为长期约定遵守。' })
  const turns = 13 + Math.floor(rng() * 3)   // ~28-32 events per session
  for (let t = 0; t < turns; t++) {
    // deterministic: exactly one forget request, in session index 7 (the random branches below must not
    // be able to swallow it — a 6 % roll that never comes up is a fixture that exercises nothing).
    // It has to be >= VERBATIM_MIN (24) chars to reach the forget branch at all, and the inherited
    // matcher ORs every 2-char piece of the rest of the line — so every piece here ("这条", "作废",
    // "从今", "新规"…) occurs in no other fixture utterance: the demo forget is a precise retraction
    // of the one git-rebase preference, with no collateral.
    if (index === 7 && t === 5) {
      push({ kind: 'user', text: '忘掉 git rebase 那条，这条作废了，从今起按新规范来。' })
      push({ kind: 'assistant', text: '好的，相关的记忆已经归档。' })
      continue
    }
    const roll = rng()
    if (roll < 0.12) {
      push({ kind: 'user', text: FILLERS[Math.floor(rng() * FILLERS.length)] })
      push({ kind: 'assistant', text: '收到。' })
    } else if (roll < 0.22) {
      push({ kind: 'user', text: PLUGINS[Math.floor(rng() * PLUGINS.length)], source: 'plugin' })   // injected memory: must not split a turn
    } else if (roll < 0.36) {
      const i = Math.floor(rng() * EN_ASK.length)
      push({ kind: 'user', text: EN_ASK[i] })
      push({ kind: 'assistant', text: EN_REPLY[i] })
    } else if (roll < 0.46 && t % 3 === 0) {
      push({ kind: 'user', text: PATH_LINES[(index + t) % PATH_LINES.length] })
      push({ kind: 'assistant', text: '路径已记录，后续涉及该目录的操作我会先提示备份。' })
    } else if (roll < 0.58) {
      push({ kind: 'user', text: CN_ASK[t % CN_ASK.length].replaceAll('{project}', project.name).replaceAll('{desc}', project.desc) })
      push({ kind: 'tool', call: 'read_file' })
      push({ kind: 'tool', result: 'ok: ' + Math.floor(rng() * 400) + ' lines', isError: rng() < 0.15 })
      push({ kind: 'assistant', text: CN_REPLY[t % CN_REPLY.length] })
    } else if (roll < 0.66) {
      push({ kind: 'user', text: '我' + ['喜欢', '偏好', '习惯'][t % 3] + ['用 git 的 rebase 工作流而不是 merge。', '在晚上十点前结束工作。', '用 markdown 写设计文档。'][t % 3] })
      push({ kind: 'assistant', text: '明白，这条偏好会保持到你说改为止。' })
    } else {
      push({ kind: 'user', text: pick() })
      push({ kind: 'assistant', text: '这条我记住了，会按它执行。' })
    }
  }
  push({ kind: 'user', text: '今天就到这里，谢谢。' })
  push({ kind: 'assistant', text: '不客气，总结已经写进会话记录。' })
  return events
}

/** @returns {Map<string, string>} sessionId → JSONL text (sorted by sessionId) */
export function generateSessions({ seed = FIXTURE_SEED, count = FIXTURE_COUNT } = {}) {
  const out = new Map()
  for (let i = 0; i < count; i++) {
    // each session draws from its own stream so adding sessions never reshuffles earlier ones
    const rng = mulberry32((seed + i * 7919) >>> 0)
    const id = 'fixture-' + String(i + 1).padStart(2, '0') + '-' + PROJECTS[i % PROJECTS.length].name
    out.set(id, buildSession(rng, i).map((e) => JSON.stringify(e)).join('\n') + '\n')
  }
  return out
}

export function totalBytes(sessions) { let n = 0; for (const v of sessions.values()) n += Buffer.byteLength(v, 'utf8'); return n }

export const DEFAULT_OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'sessions')

export function writeSessions(dir, sessions) {
  fs.mkdirSync(dir, { recursive: true })
  for (const f of fs.readdirSync(dir)) if (f.endsWith('.jsonl') && !sessions.has(f.slice(0, -6))) fs.rmSync(path.join(dir, f))
  for (const [id, text] of sessions) fs.writeFileSync(path.join(dir, id + '.jsonl'), text)
}

export function checkSessions(dir, sessions) {
  const problems = []
  for (const [id, text] of sessions) {
    const file = path.join(dir, id + '.jsonl')
    if (!fs.existsSync(file)) { problems.push('missing ' + id); continue }
    if (fs.readFileSync(file, 'utf8') !== text) problems.push('stale ' + id)
  }
  let present = []
  try { present = fs.readdirSync(dir) } catch { problems.push('directory not found: ' + dir) }   // --check on a missing dir reports, does not crash
  for (const f of present) if (f.endsWith('.jsonl') && !sessions.has(f.slice(0, -6))) problems.push('extra ' + f)
  return problems
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const argv = process.argv.slice(2)
  const out = argv.includes('--out') ? path.resolve(argv[argv.indexOf('--out') + 1]) : DEFAULT_OUT
  const sessions = generateSessions()
  if (argv.includes('--check')) {
    const problems = checkSessions(out, sessions)
    if (problems.length) { console.error('fixtures out of date: ' + problems.join(', ') + '\nrun: node test/fixtures/gen-sessions.mjs --write'); process.exit(1) }
    console.log(`fixtures up to date: ${sessions.size} sessions, ${(totalBytes(sessions) / 1024).toFixed(1)} KB`)
  } else if (argv.includes('--write')) {
    writeSessions(out, sessions)
    console.log(`wrote ${sessions.size} sessions, ${(totalBytes(sessions) / 1024).toFixed(1)} KB -> ${out}`)
  } else {
    console.log('usage: node test/fixtures/gen-sessions.mjs --write [--out <dir>] | --check\n(no flags: nothing written — this module is also executed by test runners scanning test/)')
  }
}
