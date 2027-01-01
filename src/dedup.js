// dedup.js —— 跨 kind 余弦去重，驱动现成的 superseded_by（默认 dry-run，--apply 才合并）
//
// 为什么要有这个文件：active 池里 3,959 条有嵌入的卡存在"同一件事被记 N 遍"（同一段任务书
// 在几十个会话里逐字重复、同一事实的多个版本）。它们在检索里是同一份证据的 N 张彩票，
// 也是 hubness 的来源之一。现有的 jobDedup（curator.js）按 predicate 分趟、阈值 0.9，
// 服务写路径整理；本文件是**读侧全库**版：所有 kind、两档阈值、可 dryRun 出报告。
//
// 与现有 schema 的对齐（先读过表结构/现有代码确认）：
//   · facts.superseded_by = 保留者 id（版本链，不物理删，可回放）
//   · 退役写法与 jobDedup.archive 完全一致：status='cold', op='UPDATE', superseded_by=保留者
//   · 证据链 fact_evidence 整批迁到保留者名下（OR IGNORE，一条不丢）
//   · FTS 行删除 + corpusDelta(-1) + refreshCorpusSig + markCardsDirty()
//
// 阈值：> 0.95 直接判重（自动合并）；0.85–0.95 单独列出，**不自动合并**，留给人判。
// LOCAL PATCH (2026-11-23)：自动合并护栏 —— 「涉及路径」模板卡、以及路径串不一致的短卡，
// 满足任一条件即拒绝自动合并（该对降级进 review 档，不参与并查集合并），见 ④ 内 R1/R2。
// 保留规则：evidence 最多 → event_time 最新 → content（标题）最长 → id 最小。
import { decodeBlob, DIM } from './embed.js'
import { corpusDelta, refreshCorpusSig } from './db.js'
import { dotEngine, jsDots } from './bias-fast.js'
import { assertWritable, withTxn } from './txn.js'

export const DEDUP_AUTO = 0.95    // > 0.95 直接判重
export const DEDUP_REVIEW = 0.85  // 0.85–0.95 只报告，不合并

const yieldLoop = () => new Promise((r) => setImmediate(r))

/**
 * 全库余弦去重。dryRun=true（默认）只算不写，返回完整报告。
 * @returns {Promise<object>} 报告：processed / pairsScanned / autoPairs / reviewPairs /
 *   crossKindPairs / groups / keepPlan / topPairs / reviewTop / archived / ms / dryRun
 */
export async function dedupFacts(sys, {
  dryRun = true,
  thAuto = DEDUP_AUTO,
  thReview = DEDUP_REVIEW,
  crossKindMerge = false,   // 跨 kind 的 >0.95 对默认只报告不合并（kind 语义不同，留给人判）
  onProgress = null,
} = {}) {
  const db = sys.db || sys
  const t0 = Date.now()
  const report = {
    dryRun: !!dryRun, thAuto, thReview, crossKindMerge,
    processed: 0, pairsScanned: 0, autoPairs: 0, reviewPairs: 0, crossKindPairs: 0,
    groups: 0, archived: 0, evidenceMerged: 0, badDim: 0, noEmb: 0,
    guardrailPairs: 0, guardrailPathTemplate: 0, guardrailShortPath: 0, // LOCAL PATCH (2026-11-23): 护栏拦截统计
    keepPlan: [], topPairs: [], reviewTop: [], ms: 0,
  }

  /* ① 装载：所有 active 且未被取代、有嵌入的卡（快照库实测 3,959 条）
   * LOCAL PATCH (2026-11-23)：补取 keywords —— ⑥ corpusDelta(-1) 的文本口径必须是
   * content + ' ' + keywords（与 corpus_df/corpus_len 建库口径一致），否则带 keywords 的
   * 退役卡会在 corpus_df 里留下漂移的 df。 */
  const rows = db.prepare(`
    SELECT id, content, keywords, kind, event_time, embedding
    FROM facts WHERE status='active' AND superseded_by IS NULL AND embedding IS NOT NULL
    ORDER BY id ASC
  `).all()
  report.processed = rows.length
  if (rows.length < 2) { report.ms = Date.now() - t0; return report }

  /* ② 向量进一块 Float32Array 矩阵（N×512 float32 ≈ 8MB），点积走 wasm 快路径（退化 JS） */
  const N = rows.length
  const mat = new Float32Array(N * DIM)
  for (let i = 0; i < N; i++) {
    const v = decodeBlob(rows[i].embedding)
    if (!v || v.length !== DIM) { report.badDim++; rows[i] = null; continue }
    mat.set(v, i * DIM)
  }
  const idx = []
  for (let i = 0; i < N; i++) if (rows[i]) idx.push(i)
  const M = idx.length
  if (M < 2) { report.ms = Date.now() - t0; return report }

  /* ③ 证据条数（保留规则的第一个判据） */
  const evCount = new Map()
  const EV_BATCH = 500
  for (let b = 0; b < M; b += EV_BATCH) {
    const chunk = idx.slice(b, b + EV_BATCH).map((i) => rows[i].id)
    for (const r of db.prepare(`
      SELECT fact_id, COUNT(*) c FROM fact_evidence
      WHERE fact_id IN (SELECT value FROM json_each(?)) GROUP BY fact_id
    `).all(JSON.stringify(chunk))) evCount.set(Number(r.fact_id), Number(r.c))
    if (b + EV_BATCH < M) await yieldLoop()
  }

  /* ④ 两两余弦（分块点积；wasm 不可用时逐行 jsDots）。
   *    M≈3959 ⇒ M²/2 ≈ 780 万对；每对 512 维乘加，wasm f32x4 秒级。
   *    ⚠ 输出按**矩阵行号**对齐（out 长度 = N）：坏维行保留在矩阵里（全 0 行，点积恒 0，
   *      不会成对），但跳过不参与聚类 —— 这样 out[j] 与行号 j 恒一致，不会错位。 */
  let eng = null, ptr = 0, out = null
  try {
    eng = dotEngine(DIM, { fresh: true })
    if (eng.mode === 'wasm') {
      ptr = eng.upload(mat)
      eng.scratch(DIM, N)
      out = new Float64Array(N)
    } else eng = null
  } catch { eng = null }
  const rowI = new Float32Array(DIM)

  const parent = new Int32Array(M).map((_, k) => k)
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x] } return x }
  const uni = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[b] = a }
  const slotOf = new Map()   // 矩阵行号 → idx 下标（并查集用）
  for (let k = 0; k < M; k++) slotOf.set(idx[k], k)

  /* ── LOCAL PATCH (2026-11-23): 自动合并护栏 —— 预计算每张卡的模板/路径特征 ──
   * 风险实测：125 组判重组里有 24 组含「涉及路径：<路径>」模板短卡。模板句式支配嵌入向量，
   * 不同文件路径的两张卡余弦也能 >0.95（例：两份不同编号的评审笔记互并），
   * 直接合并会丢路径信息。护栏规则（对 > thAuto 的同 kind 判重对，满足任一即拒绝自动合并，
   * 该对降级进 review 档、不参与并查集 union）：
   *   R1) 任一卡 content 以「涉及路径」开头；
   *   R2) 任一卡 content 长度 < 30，且两卡抽取出的文件路径串不完全一致
   *       （抽取正则：[A-Za-z]:\\[^\s"']+ 或 /[^\s"']+；两卡都没有路径视为一致，不拦）。
   * 护栏只拦"自动合并"，不影响 0.85–0.95 观察档与跨 kind 报告。 */
  const PATH_RE = /[A-Za-z]:\\[^\s"']+|\/[^\s"']+/g
  const guardInfo = rows.map((r) => {
    if (!r) return null   // 坏维行已被置 null，不参与配对
    const c = String(r.content || '')
    return {
      isPath: c.startsWith('涉及路径'),            // R1：模板短卡
      short: c.length < 30,                        // R2：短卡
      paths: (c.match(PATH_RE) || []).join('\n'),  // R2：路径串（按出现序拼接，全等比对）
    }
  })

  const autoPairs = []    // {a, b, cos} 同 kind 且 > thAuto
  const reviewPairs = []  // {a, b, cos} thReview < cos <= thAuto（任何 kind）
  const crossKind = []    // {a, b, cos} > thAuto 但 kind 不同（只报告）
  for (let ii = 0; ii < M; ii++) {
    const i = idx[ii]
    rowI.set(mat.subarray(i * DIM, (i + 1) * DIM))
    if (eng) eng.setQ(rowI).dots(ptr, N, DIM, out)
    else jsDots(rowI, mat, N, DIM, out)
    for (let j = i + 1; j < N; j++) {
      if (!rows[j]) continue
      const cos = out[j]
      if (!(cos > thReview)) continue
      const ki = rows[i].kind, kj = rows[j].kind
      const rec = { a: rows[i].id, b: rows[j].id, cos: +cos.toFixed(4), kindA: ki, kindB: kj }
      if (cos > thAuto) {
        if (ki === kj || crossKindMerge) {
          /* LOCAL PATCH (2026-11-23): 自动合并护栏 R1/R2 —— 满足任一条件不判重，降级 review 档：
           *   R1) 任一卡 content 以「涉及路径」开头（模板句式支配嵌入，不同路径也会 >0.95）；
           *   R2) 任一卡 content 长度 < 30 且两卡文件路径串不完全一致（短卡路径信息量不足）。 */
          const gi = guardInfo[i], gj = guardInfo[j]
          const reason = (gi.isPath || gj.isPath) ? 'path-template'
            : ((gi.short || gj.short) && gi.paths !== gj.paths) ? 'short-path-diff' : null
          if (reason) {
            rec.guard = reason
            reviewPairs.push(rec)   // 归入 review 档：只报告，不 union、不合并
            report.guardrailPairs++
            if (reason === 'path-template') report.guardrailPathTemplate++
            else report.guardrailShortPath++
          } else {
            autoPairs.push(rec); uni(slotOf.get(i), slotOf.get(j))
          }
        } else crossKind.push(rec)
      } else {
        reviewPairs.push(rec)
      }
    }
    if (onProgress && (ii % 250 === 0)) onProgress(ii, M)
    if (ii % 64 === 0) await yieldLoop()   // 让出事件循环：整库扫描不冻结主线程
  }
  report.pairsScanned = (M * (M - 1)) / 2
  report.autoPairs = autoPairs.length
  report.reviewPairs = reviewPairs.length
  report.crossKindPairs = crossKind.length

  const title = (r) => String(r.content || '').replace(/\s+/g, '').slice(0, 60)
  const topBy = (arr, k) => [...arr].sort((x, y) => y.cos - x.cos).slice(0, k).map((p) => ({
    ...p, titleA: title(rows[idx.find((i) => rows[i].id === p.a)] || {}), titleB: title(rows[idx.find((i) => rows[i].id === p.b)] || {}),
  }))
  report.topPairs = topBy(autoPairs, 10)
  report.reviewTop = topBy(reviewPairs, 10)
  report.crossKindTop = topBy(crossKind, 10)

  /* ⑤ 连通分量 → 保留者裁决（evidence 多 → 时间新 → 内容长 → id 小） */
  const comp = new Map()
  for (let k = 0; k < M; k++) { const r = find(k); if (!comp.has(r)) comp.set(r, []); comp.get(r).push(idx[k]) }
  const groups = [...comp.values()].filter((g) => g.length > 1)
  report.groups = groups.length

  const byKeep = (a, b) => ((evCount.get(rows[b].id) || 0) - (evCount.get(rows[a].id) || 0))
    || ((rows[b].event_time ?? -1) - (rows[a].event_time ?? -1))
    || (String(rows[b].content || '').length - String(rows[a].content || '').length)
    || (rows[a].id - rows[b].id)

  for (const g of groups) {
    const sorted = [...g].sort(byKeep)
    const keep = rows[sorted[0]]
    report.keepPlan.push({
      keep: keep.id, keepTitle: title(keep), keepEvidence: evCount.get(keep.id) || 0,
      drop: sorted.slice(1).map((i) => ({ id: rows[i].id, title: title(rows[i]), evidence: evCount.get(rows[i].id) || 0 })),
    })
  }

  if (dryRun || !groups.length) { report.ms = Date.now() - t0; return report }

  /* ⑥ 应用（非 dryRun）：与 jobDedup 同一套写语义 */
  const archive = db.prepare("UPDATE facts SET status='cold', op='UPDATE', superseded_by=? WHERE id=? AND status='active' AND superseded_by IS NULL")
  const moveEv = db.prepare(`
    INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time)
    SELECT ?, session_id, start_seq, end_seq, time FROM fact_evidence WHERE fact_id=?`)
  const dropFts = db.prepare('DELETE FROM facts_fts WHERE rowid=?')
  assertWritable(db)   // Phase 0 #5：只读库上"应用"要抛清楚的错误，而不是塞进 report.error
  try {
    withTxn(db, () => {
      for (const plan of report.keepPlan) {
        for (const d of plan.drop) {
          const row = rows[idx.find((i) => rows[i].id === d.id)]
          const ch = archive.run(plan.keep, d.id)
          if (!ch.changes) continue
          report.archived++
          report.evidenceMerged += Number(db.prepare('SELECT COUNT(*) c FROM fact_evidence WHERE fact_id=?').get(d.id).c)
          moveEv.run(plan.keep, d.id)
          dropFts.run(d.id)
          corpusDelta(db, d.id, (row?.content || '') + ' ' + (row?.keywords || ''), -1)
        }
      }
    })
  } catch (e) {
    report.error = String(e?.message || e)
    report.ms = Date.now() - t0
    return report
  }
  refreshCorpusSig(db)
  sys.markCardsDirty?.()
  report.after = Number(db.prepare("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL").get().c)
  report.ms = Date.now() - t0
  return report
}
