// steward.js —— 记忆大管家（v2.0）：冲突检测 / 遗忘入口 / 整理 / 自省
// steward.js —— "大管家"：冲突检测、遗忘入口、维护（active→cold→archived）与 token 索引同步；不改变在线召回路径。
// 铁律：本模块全部 0 token（本地规则）；只软归档不物理删除（黑盒不删）；失败降级不阻塞写卡。
import { nowMs, terms } from './db.js'
import { withTxn } from './txn.js'
// LOCAL PATCH (2026-11-23, bigram): 分词器统一 —— fact_tokens 写入侧原先用本文件私有 _terms()
// （整段+双字），与查询侧 db.js terms()（整段+双字+单字+snake_case 分段）不一致，
// 查询侧发出的 snake_case 分段 token（如 dev_mode_subagent → dev/mode/subagent）在
// fact_tokens 里永远查不到。现改为两侧共用 db.js 的同一个 terms()（中文相邻双字切分，
// 英文/数字按词）。单字仍由下方 length<2 守卫跳过，不改变现有行数口径。

const ACTION = [
  { words: ['审查', '审阅', '复核', '检查', '验证'], act: 'review' },
  { words: ['修改', '编辑', '更改', '删除', '移除', '写入', '保存', '复制', '移动'], act: 'modify' },
  { words: ['读取', '查看', '看看'], act: 'read' },
  { words: ['使用', '切换到', '启用', '开启'], act: 'use' },
  { words: ['禁用', '停用', '关闭', '禁止'], act: 'disable' },
  { words: ['记住', '遵循', '保持', '优先'], act: 'keep' },
]
const NEG = ['不要', '不能', '禁止', '别', '不再', '不许', '排斥', '勿', '千万别', '绝对不要']
const FORGET = ['忘掉', '忘记', '别再记', '不要记', '删掉这条', '忘了']
// 明确允许"改变性动作"的措辞（"请只读检查"不含这些 → 不算 allow）
const ALLOW_MODIFY = ['请修改', '可以修改', '允许修改', '直接修改', '请编辑', '请删除', '请写入', '请保存', '请启用', '请开启', '请更改', '请移动', '请复制', '请禁用', '请停用', '请关闭']

function direction(text) {
  const s = String(text || '')
  if (NEG.some((w) => s.includes(w))) return 'forbid'
  if (ALLOW_MODIFY.some((w) => s.includes(w))) return 'allow'
  return null
}

// 文件级路径正则：C:\...\file.ext（含扩展名），用于"收紧到文件级"的冲突检测
// v8.2：支持中文路径（修复 E:\新建文件夹\... 匹配不到的问题）
const FILE_PATH_RE = /[A-Za-z]:\\[A-Za-z0-9_\u4e00-\u9fff\-\\:.~()@[\]%#]*\.[A-Za-z0-9]{1,5}\b/i
// 目录/文件路径正则（可能只到目录，兼容旧行为；支持中文）
const PATH_RE = /[A-Za-z]:\\[A-Za-z0-9_\u4e00-\u9fff\-\\:.~()@[\]%#]*/i

export function extractSubject(text, { fileOnly = false } = {}) {
  const s = String(text || '')
  const f = s.match(FILE_PATH_RE)
  if (f) return f[0].toLowerCase().replace(/[」』】\]）"'，。;：]$/, '')
  if (fileOnly) return null // 必须到文件级（含扩展名）
  const m = s.match(PATH_RE)
  if (m) return m[0].toLowerCase().replace(/[」』】\]）"'，。;：]$/, '')
  const w = s.match(/[A-Za-z0-9_\-]{4,}(?:\.[a-z]{1,5})?/i)
  return w ? w[0].toLowerCase() : null
}

/** 项目级 subject（叶子目录）：提取 content 中的目录路径（不含文件扩展名）。若路径是文件则返回其父目录。 */
export function extractProjectSubject(text) {
  const s = String(text || '')
  const m = s.match(/[A-Za-z]:\\[A-Za-z0-9_\u4e00-\u9fff\-\\:.~()@[\]%#]+/i)
  if (!m) return null
  let p = m[0].toLowerCase().replace(/[」』】\]）"'，。;：]+$/, '')
  // 若是文件（含扩展名）→ 返回父目录（项目级）
  if (/\.[a-z0-9]{1,5}$/i.test(p)) p = p.replace(/\\[^\\]+$/, '')
  // 必须是一个目录路径（含至少一级分隔）
  if (!p.includes('\\') || p.endsWith('\\')) return null
  return p
}

export function extractAction(text) {
  for (const { words, act } of ACTION) if (words.some((w) => String(text).includes(w))) return act
  return null
}

export function extractObject(text, act) {
  const lower = String(text || '').toLowerCase()
  const hit = ACTION.find(({ act: a }) => a === act)
  if (!hit) return null
  for (const w of hit.words) {
    const idx = lower.indexOf(w)
    if (idx >= 0) {
      const after = lower.slice(idx + w.length).replace(/[^\u4e00-\u9fffA-Za-z0-9_\-\\:.]/g, '').slice(0, 10)
      if (after.length >= 1) return after.slice(0, 6)
    }
  }
  return null
}

/**
 * 四元组冲突检测：同 subject + 同 action + 同 object + direction 相反 → 记入 conflicts 表。
 * 供 curator 写入钩子调用；失败降级（catch 静默，不阻塞写卡）。
 */
export function detectAndRecordConflicts(db, newFactId, content, minIdf = 3) {
  try {
    // v8.1：冲突收紧到文件级 —— 只有含扩展名的完整文件路径才参与（同文件+同动作+方向对立才算）
    const subj = extractSubject(content, { fileOnly: true })
    const act = extractAction(content)
    if (!subj || !act) return 0
    const obj = extractObject(content, act)
    const dir = direction(content)
    // v8.2：候选生成用 fact_tokens 高 idf token（避免 O(N) 全表扫）——token 原生
    const trows = db.prepare('SELECT token FROM fact_tokens WHERE fact_id=? AND idf>?').all(newFactId, minIdf)
    if (!trows.length) return 0
    const tlist = trows.slice(0, 20).map((r) => r.token)
    const ph = tlist.map(() => '?').join(',')
    const rows = db.prepare(`
      SELECT DISTINCT ft.fact_id AS id
      FROM fact_tokens ft JOIN facts f ON f.id = ft.fact_id
      WHERE ft.token IN (${ph}) AND ft.fact_id != ? AND f.status='active' AND f.superseded_by IS NULL
    `).all(...tlist, newFactId)
    const stmt = db.prepare('INSERT OR IGNORE INTO conflicts(fact_id_a, fact_id_b, subject, action, object, direction_a, direction_b, time, level) VALUES(?,?,?,?,?,?,?,?,?)')
    let n = 0
    for (const r of rows) {
      const c = r.id
      const cContent = db.prepare('SELECT content FROM facts WHERE id=?').get(c)?.content || ''
      const cSubj = extractSubject(cContent, { fileOnly: true })
      const cAct = extractAction(cContent)
      if (cSubj !== subj || cAct !== act) continue
      const cObj = extractObject(cContent, cAct)
      if (cObj !== obj) continue
      const cDir = direction(cContent)
      if (!dir || !cDir || cDir === dir) continue
      stmt.run(newFactId, c, subj, act, obj, dir, cDir, nowMs())
      n++
    }
    return n
  } catch {
    return 0
  }
}

/** 遗忘入口的纯判定（不碰库）：这句话是不是一条可匹配的"忘掉 X"指令。返回目标串；不是则 null。
 *  供调用方在**事务之外**先判断（jobVerbatim 要据此决定要不要嵌入），真正的归档动作仍由 forgetMatch 在事务里做。 */
export function forgetTarget(head) {
  const h = String(head || '')
  const hit = FORGET.find((w) => h.includes(w))
  if (!hit) return null
  const target = h.replace(hit, '').trim().slice(0, 40)
  if (target.length < 2) return null
  const pieces = target.match(/[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}/gi) || []
  if (!pieces.length) return null
  return target
}

/**
 * 遗忘入口：消息含"忘掉/忘记 X"→ 将匹配 said/avoids 卡软归档（status='archived'，不物理删）。
 * 返回归档数量；失败降级。
 */
export function forgetMatch(db, head) {
  try {
    const target = forgetTarget(head)
    if (!target) return 0
    // token 片段 OR 匹配（如"忘掉 proj 的代码"→ 命中含 proj 或 代码 的卡）
    const pieces = target.match(/[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}/gi) || []
    if (!pieces.length) return 0
    const likes = pieces.map((p) => '%' + p + '%')
    const where = likes.map(() => 'lower(content) LIKE lower(?)').join(' OR ')
    const rows = db.prepare(`
      SELECT id FROM facts
      WHERE status='active' AND superseded_by IS NULL AND (${where})
      LIMIT 20
    `).all(...likes)
    const upd = db.prepare("UPDATE facts SET status='archived', last_touch=? WHERE id=?")
    for (const r of rows) upd.run(nowMs(), r.id)
    return rows.length
  } catch {
    return 0
  }
}

/**
 * 整理 job（离线调用）：状态流转 active→cold→archived（按 last_touch 时间衰减）+
 * 反馈强化（引用→strength+）、冲突统计。
 */
export function maintain(db, { activeDays = 30, coldDays = 90 } = {}) {
  const now = nowMs()
  const DAY = 86400000
  const upd = db.prepare("UPDATE facts SET status='cold' WHERE status='active' AND superseded_by IS NULL AND last_touch < ? AND last_touch > 0")
  const upd2 = db.prepare("UPDATE facts SET status='archived' WHERE status='cold' AND superseded_by IS NULL AND last_touch < ? AND last_touch > 0")
  const a1 = upd.run(now - activeDays * DAY).changes
  const a2 = upd2.run(now - coldDays * DAY).changes
  let conflictCount = 0
  try { conflictCount = db.prepare('SELECT COUNT(*) c FROM conflicts WHERE status IS NULL OR status="open"').get()?.c || 0 } catch {}
  return { toCold: a1, toArchived: a2, conflictCount }
}

/** 自省报告：健康度统计。 */
export function healthReport(db) {
  const stat = (sql) => db.prepare(sql).get()?.c || 0
  const total = stat("SELECT COUNT(*) c FROM facts WHERE superseded_by IS NULL")
  const active = stat("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL")
  const cold = stat("SELECT COUNT(*) c FROM facts WHERE status='cold' AND superseded_by IS NULL")
  const archived = stat("SELECT COUNT(*) c FROM facts WHERE status='archived' AND superseded_by IS NULL")
  const said = stat("SELECT COUNT(*) c FROM facts WHERE predicate='said' AND status='active'")
  let conflicts = 0
  try { conflicts = stat("SELECT COUNT(*) c FROM conflicts WHERE status IS NULL OR status='open'") } catch {}
  const pending = stat("SELECT COUNT(*) c FROM facts WHERE status='pending' AND superseded_by IS NULL")
  return { total, active, cold, archived, said, conflicts, pending }
}

// ============ v8.0 token 化机制（fact_tokens 驱动，全部 0 token）============

// LOCAL PATCH (2026-11-23, bigram): 原私有 _terms() 已删除，统一改用 db.js 导出的 terms()。
// 保留函数名别名以减少 diff 噪音：
const _terms = terms

/** 同步 fact_tokens（从 facts.content 提取 token + idf + tf）。
 *  - factId 提供：单卡模式，不自己开事务（供 curator 写卡在同一事务内原子化调用，失败降级）；
 *  - 否则：全量回填模式（bin job），批量事务，错误可见。 */
export function syncFactTokens(db, { factId = null } = {}) {
  let n = 0
  try {
    const N = db.prepare("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL").get().c || 1
    const dfCache = new Map()
    const dfStmt = db.prepare('SELECT df FROM corpus_df WHERE term=?')
    const idfOf = (t) => {
      if (dfCache.has(t)) return dfCache.get(t)
      const d = dfStmt.get(t)?.df || 0
      const v = d ? Math.log(1 + (N - d + 0.5) / (d + 0.5)) : 0
      dfCache.set(t, v)
      return v
    }
    const del = db.prepare('DELETE FROM fact_tokens WHERE fact_id=?')
    const ins = db.prepare('INSERT OR REPLACE INTO fact_tokens(fact_id, token, weight, idf, tf) VALUES(?,?,?,?,?)')
    if (factId) {
      // 单卡模式：外层事务已由调用方（curator）管理，这里不 BEGIN/COMMIT
      const r = db.prepare('SELECT id, content FROM facts WHERE id=?').get(factId)
      if (!r) return 0
      const tf = new Map()
      for (const t of _terms(r.content)) { if (t.length < 2) continue; tf.set(t, (tf.get(t) || 0) + 1) }
      del.run(factId)
      for (const [t, c] of tf) {
        const idf = idfOf(t)
        if (idf <= 0) continue
        ins.run(factId, t, 1 + Math.log(c + 1), idf, c)
        n++
      }
      return n
    }
    const rows = db.prepare("SELECT id, content FROM facts WHERE status='active' AND superseded_by IS NULL AND content IS NOT NULL AND content != ''").all()
    let committed = 0
    // Phase 0 #1：每 500 卡一批，每批一个 withTxn（原先手写 BEGIN/COMMIT/ROLLBACK）
    const BATCH = 500
    try {
      for (let i = 0; i < rows.length; i += BATCH) {
        const batch = rows.slice(i, i + BATCH)
        withTxn(db, () => {
          for (const r of batch) {
            const tf = new Map()
            for (const t of _terms(r.content)) { if (t.length < 2) continue; tf.set(t, (tf.get(t) || 0) + 1) }
            del.run(r.id)
            for (const [t, c] of tf) {
              const idf = idfOf(t)
              if (idf <= 0) continue
              ins.run(r.id, t, 1 + Math.log(c + 1), idf, c)
              n++
            }
            committed++
          }
        })
      }
    } catch (e) {
      console.warn(`[steward] syncFactTokens 中断于第 ${committed} 卡：${e?.message || e}`)
    }
    return n
  } catch (e) {
    console.warn(`[steward] syncFactTokens 失败：${e?.message || e}`)
    return 0
  }
}

/** 引用检测（token 活跃度）：最近回合原话与卡共享 ≥2 个高 idf token → strength+、last_touch 刷新、ACTIVE。 */
export function tokenReferenceBoost(db, { recentRounds = 200, minIdf = 3 } = {}) {
  try {
    const spans = db.prepare(`
      SELECT DISTINCT user_head FROM spans
      WHERE user_head IS NOT NULL AND length(user_head) > 10
      ORDER BY session_id DESC, start_seq DESC LIMIT ?
    `).all(recentRounds)
    const upd = db.prepare("UPDATE facts SET strength=strength+0.1, last_touch=?, status='active' WHERE id=?")
    const tokStmt = db.prepare('SELECT fact_id FROM fact_tokens WHERE token=? AND idf>?')
    let n = 0
    const boosted = new Set()
    for (const s of spans) {
      const qt = [..._terms(s.user_head)]
      const hits = new Map() // fact_id -> count
      for (const t of qt) {
        for (const r of tokStmt.all(t, minIdf)) {
          hits.set(r.fact_id, (hits.get(r.fact_id) || 0) + 1)
        }
      }
      for (const [fid, c] of hits) {
        if (c >= 2 && !boosted.has(fid)) {
          boosted.add(fid)
          upd.run(nowMs(), fid)
          n++
        }
      }
    }
    return n
  } catch {
    return 0
  }
}

/** token 化冲突检测（严格版）：共享 ≥2 实体专名 token + 明确方向对立 + 动作词相同 → conflicts。 */
export function tokenConflictDetect(db, { minIdf = 3 } = {}) {
  try {
    const ACTION_WORDS = ['审查', '审阅', '复核', '检查', '验证', '修改', '编辑', '更改', '删除', '移除', '写入', '保存', '复制', '移动', '读取', '查看', '使用', '切换到', '启用', '开启', '禁用', '停用', '关闭']
    const rows = db.prepare("SELECT id AS fact_id, content FROM facts WHERE status='active' AND superseded_by IS NULL AND content IS NOT NULL").all()
    const dirStrict = (c) => direction(c)
    const shareAction = (c1, c2) => ACTION_WORDS.some((w) => String(c1).includes(w) && String(c2).includes(w))
    // 实体专名 token：含符号/数字的英文词（路径/版本/标识）或 idf 极高（df 极小）的词
    const isEntityToken = (t, idf) => (/^[a-z0-9_\-.]{5,}$/i.test(t) && /[0-9_\-.]/.test(t)) || idf > 4.5
    const tokRows = db.prepare("SELECT fact_id, token, idf FROM fact_tokens WHERE idf>?").all(minIdf)
    const inv = new Map()
    for (const r of tokRows) {
      if (!isEntityToken(r.token, r.idf)) continue
      if (!inv.has(r.token)) inv.set(r.token, [])
      inv.get(r.token).push(r.fact_id)
    }
    const shared = new Map() // "a|b" -> count
    for (const list of inv.values()) {
      if (list.length < 2) continue
      for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
        const a = list[i], b = list[j]
        if (a === b) continue
        const key = a < b ? `${a}|${b}` : `${b}|${a}`
        shared.set(key, (shared.get(key) || 0) + 1)
      }
    }
    const contentOf = new Map(rows.map((r) => [r.fact_id, r.content]))
    // 确保 conflicts 表有 level 列（幂等迁移）
    const cols = db.prepare("PRAGMA table_info(conflicts)").all().map((c) => c.name)
    if (!cols.includes('level')) db.exec("ALTER TABLE conflicts ADD COLUMN level TEXT DEFAULT 'file'")
    const ins = db.prepare('INSERT OR IGNORE INTO conflicts(fact_id_a, fact_id_b, subject, action, object, direction_a, direction_b, time, level) VALUES(?,?,?,?,?,?,?,?,?)')
    let n = 0
    // —— 文件级层：同文件 + 同 action + 同 object + 方向对立（token 候选精排）——
    for (const [key, c] of shared) {
      if (c < 2) continue
      const [a, b] = key.split('|').map(Number)
      const ca = contentOf.get(a) || ''
      const cb = contentOf.get(b) || ''
      const da = dirStrict(ca)
      const db_ = dirStrict(cb)
      if (!da || !db_ || da === db_) continue
      if (!shareAction(ca, cb)) continue
      const sa = extractSubject(ca, { fileOnly: true })
      const sb = extractSubject(cb, { fileOnly: true })
      if (!sa || sa !== sb) continue
      const aa = extractAction(ca)
      const ab = extractAction(cb)
      if (!aa || aa !== ab) continue
      const oa = extractObject(ca, aa)
      const ob = extractObject(cb, ab)
      if (!oa || oa !== ob) continue
      ins.run(a, b, sa, aa, oa, da, db_, nowMs(), 'file')
      n++
    }
    // —— 项目级层：同叶子目录（至少一条是目录级指令）+ 同 action + 方向对立 ——
    const projRows = rows
      .map((r) => {
        const fileSubj = extractSubject(r.content, { fileOnly: true })
        return { id: r.fact_id, proj: extractProjectSubject(r.content), hasFile: !!fileSubj }
      })
      .filter((x) => x.proj)
    const projGroups = new Map()
    for (const x of projRows) {
      if (!projGroups.has(x.proj)) projGroups.set(x.proj, [])
      projGroups.get(x.proj).push(x)
    }
    for (const [proj, items] of projGroups) {
      if (items.length < 2) continue
      for (let i = 0; i < items.length; i++) for (let j = i + 1; j < items.length; j++) {
        const aInfo = items[i], bInfo = items[j]
        // 两个都是文件级指令 → 不同文件的 allow/forbid 不是项目级矛盾（文件级层各自处理）
        if (aInfo.hasFile && bInfo.hasFile) continue
        const a = aInfo.id, b = bInfo.id
        const ca = contentOf.get(a) || ''
        const cb = contentOf.get(b) || ''
        const da = dirStrict(ca)
        const db_ = dirStrict(cb)
        if (!da || !db_ || da === db_) continue
        if (!shareAction(ca, cb)) continue
        const aa = extractAction(ca)
        const ab = extractAction(cb)
        if (!aa || aa !== ab) continue
        ins.run(a, b, proj, aa, '', da, db_, nowMs(), 'project')
        n++
      }
    }
    return n
  } catch {
    return 0
  }
}

/** token 空间自省：token 健康报告。 */
export function tokenHealth(db) {
  try {
    const vocab = db.prepare('SELECT COUNT(DISTINCT token) c FROM fact_tokens').get()?.c || 0
    const total = db.prepare('SELECT COUNT(*) c FROM fact_tokens').get()?.c || 0
    const highIdf = db.prepare('SELECT COUNT(*) c FROM fact_tokens WHERE idf>3').get()?.c || 0
    const avgPerCard = db.prepare('SELECT AVG(cnt) c FROM (SELECT COUNT(*) cnt FROM fact_tokens GROUP BY fact_id)').get()?.c || 0
    const cards = db.prepare('SELECT COUNT(DISTINCT fact_id) c FROM fact_tokens').get()?.c || 0
    return { vocab, total, highIdf, avgPerCard: Number(avgPerCard).toFixed(1), cards }
  } catch {
    return { vocab: 0, total: 0, highIdf: 0, avgPerCard: '0', cards: 0 }
  }
}