// 唯一的语法检查入口：文件表**问目录**，不手抄。
// 理由（2026-09-28 当天买到）：另一条线加了 src/bias-fast.js 并被 curator.js import，
// 而 package.json 的 typecheck 与 verify-all 的语法步里各抄了一份"七支"清单 ⇒ 新那支从来没被 --check 过。
// 三处手抄（package.json / verify-all / 本器）从此只剩这一处。
// 独立版：递归扫 src/（含 src/host/），再扫 bin/ 与 test/ 下的 .mjs；package.json 必须可解析。
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

const ROOT = path.join(import.meta.dirname, '..')
function walk(dir, out) {
  let entries = []
  try { entries = fs.readdirSync(dir, { withFileTypes: true }) } catch { return out }
  for (const ent of entries) {
    const p = path.join(dir, ent.name)
    if (ent.isDirectory()) { if (ent.name !== 'node_modules') walk(p, out) }
    else if (ent.isFile() && (p.endsWith('.js') || p.endsWith('.mjs'))) out.push(p)
  }
  return out
}
const files = [...walk(path.join(ROOT, 'src'), []), ...walk(path.join(ROOT, 'bin'), []), ...walk(path.join(ROOT, 'test'), [])]
  .map((p) => path.relative(ROOT, p)).sort()
const bad = []
for (const f of files) {
  const r = spawnSync(process.execPath, ['--check', path.join(ROOT, f)], { encoding: 'utf8' })
  if (r.status !== 0) bad.push(f + ' :: ' + (r.stderr || '').split(/\r?\n/).find((l) => /Error|error/.test(l) || '').slice(0, 90))
}
let pkgErr = ''
try { JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8')) } catch (e) { pkgErr = 'package.json 解析失败：' + e.message.slice(0, 60) }
if (bad.length) console.log(`node --check FAILED ${bad.length}/${files.length}: ${bad.join(' | ')}`)
else if (pkgErr) console.log(`FAILED ${pkgErr}`)
else console.log(`node --check OK: ${files.length} files (src ${(files.filter((f) => f.startsWith('src')).length)}, bin ${files.filter((f) => f.startsWith('bin')).length}, test ${files.filter((f) => f.startsWith('test')).length}) + package.json parses`)
process.exit(bad.length || pkgErr ? 1 : 0)
