// curator.js —— M 管路径：记忆管家（Curator）。睡眠期批处理，全部规则与统计集中在这里。
// 职责：① finalize 事实卡（阈值裁决 + 证据链 + 嵌入补齐） ② 逐字原话卡物化（verbatim）
// ③ 事件锚点（多尺度） ④ 资格门（triage） ⑤ 身份解析与图合并 ⑥ 技能蒸馏（工具计时遥测流，规则版文案）
// ⑦ 遗忘报告（惰性衰减，不重写行） ⑧ 去重合并 ⑨ 偏置与漂移标定
// 约束：作业包制（预算上限、可中断、幂等可重入）；anytime 语义 —— 读路径永不等待本模块。
// **架构边界（v7.0）：本模块不调用任何生成式模型** —— 既不连云端 API，也不起本地 GGUF。
// 所有"智能"是三种可检查的东西：正则/模板（字符串规则）、嵌入相似度（bge-small-zh-v1.5，本地、只推理 95MB）、
// 统计标定（零分布、偏置、 conformal 漂移因子）。删掉的原因见 README v7.0：配对两臂量到 LLM 生的那 1688 张卡
// 是净负担（拔掉之后 丁 2.5%→0.5%、精确率 99.3→99.8、G1/G2 各 +0.5…+1.5，没有一根轴变差）。
// Phase 0（#1 #2 #3 #6）：多步写入一律 withTxn；需要嵌入的作业先把**全部**向量算完（事务外，随便让出），
// 再用纯同步的事务落库 —— 事务里不再有任何 await。嵌入器降级（sys.vectorReady===false）时，
// 会写向量或拿新向量比对存量向量的作业整体跳过，绝不把另一种语义空间的向量写进库。
import { terms, estTokens, clip, nowMs, syncFactFts, corpusDelta, refreshCorpusSig, pruneStaleFts } from './db.js'
import { embedText, cosine, encodeBlob, decodeBlob, DIM } from './embed.js'
import { biasReductions, stageBiasRows } from './bias-fast.js'
// LOCAL PATCH (2026-11-25, u5): 锚点 BLOB 写入 sidecar（主库只留 off/len 元数据）
import { anchorStorePath, appendAnchorBlob, flushAnchorStore } from './anchor-store.js'
// LOCAL PATCH (2026-10-11, steward): 记忆大管家 —— 冲突检测 + 遗忘入口（0 token，失败降级）
import { detectAndRecordConflicts, forgetMatch, forgetTarget, syncFactTokens, maintain, tokenConflictDetect, tokenReferenceBoost } from './steward.js'
import { assertWritable, withTxn } from './txn.js'

/** v8.1：让出事件循环的微助手。Curator 长循环每批处理完让出一次宏任务，
 *  避免主线程被同步 SQL/计算连续占用 >50ms（记忆项目卡顿根治的一部分）。 */
const yieldEventLoop = () => new Promise((resolve) => setImmediate(resolve))

export const SIM_NOOP = 0.93   // 与旧卡几乎相同 → NOOP（强化旧卡）
export const SIM_UPDATE = 0.78 // 同谓词高相似 → UPDATE（版本链取代）

/** 睡眠期衰减（惰性）：有效期强度 = strength * exp(-Δt/τ)。τ 按 kind 分层（天）。
 *  ★ 'episode'（原话卡，v5.8 新增）给 540 天：原话是**经历层的底账**，不是从原话里
 *    推出来的断言。断言会过时（换了个项目、换了个模型），"我当时就是这么说的"不会 ——
 *    让它按 90 天的项目级 τ 衰减，会在 jobDecay 的 es<0.12 归档线上被扫掉（实测语料
 *    跨度已超一年），底账一没，甲类（逐字原话）召回立刻塌回 88%。 */
const TAU_DAYS = { preference: 180, policy: 120, environment: 60, project: 90, tool: 45, episode: 540 }
export function effectiveStrength(fact, now = nowMs()) {
  const tau = (TAU_DAYS[fact.kind] || 90) * 86400e3
  const dt = Math.max(0, now - (fact.event_time || fact.ingest_time || now))
  return (fact.strength || 1) * Math.exp(-dt / tau)
}

/** 作业包调度器：budgetMs 内能跑几个跑几个，超时存断点、幂等可重入。
 * v7.0：作业表里不再有"要钱/要模型"的作业 —— 全部是本地规则、嵌入与统计。
 * 顺序有硬约束：anchors 在 verbatim 之前（原话卡要有锚点）、dedup 在 bias 之前、bias 在 probe 之前。 */
/**
 * ⓪ triage：事件资格门（2026-09-27）。
 *
 * 真实语料把这个问题顶到了台面上：6195 个 span 里，user_head="继续" 一个字符串占 455 条
 * （7.3%），再加上"试试/你好/再试试/做/结束了吗/结束没/为什么这么慢/做完"……
 * 长度≤3 且全库出现≥3 次的填充轮合计 783 条（12.6%）。
 *
 * 为什么不能"删掉它们"：这些轮后面跟的助手工作各不相同，它们是**真实发生过的事件**，
 * 删掉等于篡改经历层（铁律#1：span 是可重建的物化视图，但它的内容是真源的投影）。
 * 为什么不能"留着不管"：检索的原子单元是事件，事件靠原话向量被命中，而"继续"这种
 * 零信息量原话**永远不会被当成查询**——它只会在锚点池里制造 hubness、把零分布的
 * 尺度估计抬偏。这正是 v5.2 用 b_j 做双向中心化想治的病，但治标不如治本：
 * **没有资格的东西就不该进池子**。
 *
 * 判据（不是调参，是可测的两个条件的合取）：
 *   长度 ≤ 3 字  且  在全语料出现 ≥ 3 次
 * 两个条件缺一不可：只看长度会砍掉一次性但有意义的短句（"停"）；只看频次会放过
 * 罕见但同样零信息的长废话。合取后本机命中 783 条，误伤面仅限"≤3 字且反复出现"。
 *
 * 幂等：按 (session_id, start_seq) 重算，可反复跑。撤资格时同步删掉已建的锚点向量。
 *
 * ⓪⓪ hub 事件（同属"没有指向性就不进池子"，2026-09-27 真实规模逼出来的第二类）：
 *   实测（bin/rho-rootcause.mjs）：域外查询的 top1 只落在 5395 个事件中的 51 个头上，
 *   而 b_j 通用度偏置**没抓住它们**（最凶的 hub#8 的 b_j 处在全库第 1% 分位）。
 *   根因：b_j 只用真实用户原话估通用度，而 hub 是在**无关主题**上冒头的 ——
 *   "红烧肉怎么做"和"距离能使用还差多远"在真实原话分布里不共现，真实分布测不出"对谁都像"。
 *   正解：hubness = "对**一切**都相似 ⇒ 不携带信息"。故用一组**对抗主题**（红烧肉/网球/
 *   护照…）的查询向量去量每个事件的最高相似度，取全库高分位以上者撤其资格。
 *   正常事件匹配相关提问、匹配不了"网球发球教学"，只会命中真实域；hub 两边都命中。
 *   代价：只撤 51/5395 ≈ 0.9% 的事件，换回可观的召回空间。
 *   （先于 b_j 跑：hub 一旦被撤出锚点池，b_j 只需在干净池上估。）
 */
const ADVERSARIAL_TOPICS = [
  '红烧肉怎么做', '网球发球教学', '护照办理流程', '婴儿辅食做法', '汽车保养周期',
  '考研英语作文模板', '钢琴指法入门', '租房合同注意事项', '母乳保存时间', '跑步配速训练',
  '日语五十音图', '家常凉拌菜', '羽毛球握拍', '公积金提取条件', '新生儿黄疸护理',
  '吉他换弦教程', '宽带办理比价', '孕妇饮食禁忌', '滑雪装备清单', '养鱼水质控制',
  '推荐一部好看的电影', '双子座今天运势', '地球到月球多远', '世界杯冠军是谁',
  '怎么养多肉植物', '猫一天睡几个小时', '珍珠奶茶热量高吗', '单词 abandon 什么意思',
]

/** 给事件算"对无关主题的敏感度"，返回超过 cutoff 的事件键集合（异步：要嵌入对抗查询）。 */
async function findHubEvents(sys, { pct = 0.99, topics = ADVERSARIAL_TOPICS } = {}) {
  const ap = sys._anchorPool
  if (!ap || ap.n === 0 || ap.spans === 0) return { keys: new Set(), cutoff: null }
  // Phase 0 #6：hub 判定要拿**当前嵌入器**的查询向量去比存量锚点向量 —— 嵌入器降级时两者不在同一语义空间，
  // 比出来的高分是噪声，撤错的资格还会顺手删锚点。降级 ⇒ 跳过 hub 判定（控制语判定不受影响，它是纯词面的）。
  if (sys.vectorReady === false) return { keys: new Set(), cutoff: null, skipped: 'embed degraded' }
  const qvs = []
  for (const t of topics) qvs.push(await embedText(t, { isQuery: true }))
  const DIM = ap.vecs.length / ap.n
  const usable = qvs.filter((v) => v && v.length === DIM)
  if (!usable.length) return { keys: new Set(), cutoff: null }
  const per = new Float64Array(ap.spans)
  for (let j = 0; j < ap.spans; j++) {
    let sum = 0
    for (let x = ap.off[j]; x < ap.off[j + 1]; x++) {
      const base = x * DIM
      let best = -Infinity
      for (const q of usable) { const s = cosine(ap.vecs.subarray(base, base + DIM), q); if (s > best) best = s }
      sum += best
    }
    per[j] = sum / Math.max(1, ap.off[j + 1] - ap.off[j])
  }
  const sorted = Float64Array.from(per).sort()
  const cutoff = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * pct))]
  const keys = new Set()
  for (let j = 0; j < ap.spans; j++) if (per[j] > cutoff) keys.add(ap.keys[j])
  return { keys, cutoff }
}

/* triage 节流（2026-11-14，性能）。
 *
 * 实测事故：curator_log 里 triage 每 90 秒一轮、每轮 processed=10897（**一条都没变**）、
 * 耗时 822–1620ms，同时工具计时日志的 EVENTLOOP-LAG 也是每 90 秒一次 500–800ms，
 * 时间戳逐条对得上（07:21:00 / 07:22:30 / 07:24:00…）。也就是人不动电脑时，
 * 这个作业整天在原地重算同一批结果，白烧主线程。
 *
 * 为什么不能简单"只处理新 span"：triage 的判据是**全局**的 —— ① 控制语频次
 * （同一条短原话出现 ≥minFreq 次）② hub 阈值（锚点相似度的 p99 分位）。
 * 新数据一进来，两把尺子的刻度都会动，所以它天生是"全量重算"语义；
 * 增量水位会让旧 span 停在旧刻度上，那才是真的算错。
 *
 * 于是改成**按输入指纹节流**：span 条数与上次相同、且距上次不足 MIN_INTERVAL，
 * 就跳过（同样的输入重算出同样的结果，跳过不改变任何一条 span 的 informative）。
 * 一旦有新会话写入新 span（条数变化），立刻算一轮 —— 新鲜度只落后"没有新数据"的时间。
 * 代价明确：`informative` 被外部直接改动而条数不变时，最多延迟 MIN_INTERVAL 生效；
 * 目前改这一列的只有 triage 自己（grep `SET informative` 仅此一处）。
 * force=true 给 bin/*.mjs 手动脚本用，行为与改造前一字不差。 */
const TRIAGE_MIN_INTERVAL_MS = 10 * 60 * 1000

export async function jobTriage(sys, { minLen = 3, minFreq = 3, hubPct = 0.99, force = false } = {}) {
  const db = sys.db
  const spanCount = Number(db.prepare('SELECT COUNT(*) c FROM spans').get()?.c ?? 0)
  if (!force) {
    const lastAt = Number(db.prepare("SELECT value FROM meta WHERE key='triage_at'").get()?.value ?? 0)
    const lastCount = Number(db.prepare("SELECT value FROM meta WHERE key='triage_span_count'").get()?.value ?? -1)
    const ageMs = nowMs() - lastAt
    if (spanCount === lastCount && lastAt > 0 && ageMs < TRIAGE_MIN_INTERVAL_MS) {
      return { skipped: 'throttled', processed: 0, spanCount, ageMs, minIntervalMs: TRIAGE_MIN_INTERVAL_MS }
    }
  }
  const freq = new Map()
  for (const r of db.prepare("SELECT user_head, COUNT(*) c FROM spans WHERE user_head<>'' GROUP BY user_head").all())
    freq.set(String(r.user_head), Number(r.c))
  const MIN_LEN = minLen, MIN_FREQ = minFreq
  const isBoiler = (h) => {
    if (!h) return false
    const s = String(h).trim()
    if (s.length === 0) return true          // 空原话无检索价值
    if (s.length > MIN_LEN) return false     // 长句不做"控制语"判定
    return (freq.get(s) || 0) >= MIN_FREQ
  }
  // hub 判定需要**当前**的事件锚点池（懒建），否则会拿到上一次 curate 留下的旧池
  sys._ensurePool?.()
  const { keys: hubKeys, cutoff, skipped: hubSkipped } = await findHubEvents(sys, { pct: hubPct })

  const rows = db.prepare('SELECT session_id, start_seq, user_head, COALESCE(informative,1) inf FROM spans').all()
  const upd = db.prepare('UPDATE spans SET informative=? WHERE session_id=? AND start_seq=?')
  const delAnchor = db.prepare('DELETE FROM span_anchor WHERE span_key=?')
  let revokedLow = 0, revokedHub = 0, granted = 0, processed = 0
  // v8.1：每 300 条一个事务 + 批间让出（消除隐式事务的逐条 fsync 尖峰与 ~800ms 长冻结）
  // Phase 0 #1：批次边界由切片给出，每批经 withTxn —— 抛错必 ROLLBACK，不再留下孤儿事务
  //（原实现按 processed%300 开/关事务：空表也会 BEGIN 一次却永不 COMMIT）。
  for (let i = 0; i < rows.length; i += 300) {
    const batch = rows.slice(i, i + 300)
    withTxn(db, () => {
      for (const r of batch) {
        processed++
        const key = r.session_id + ':' + r.start_seq
        const isHub = hubKeys.has(key)
        const want = isBoiler(r.user_head) || isHub ? 0 : 1
        if (want !== Number(r.inf)) {
          upd.run(want, r.session_id, r.start_seq)
          if (want === 0) { delAnchor.run(key); if (isHub) revokedHub++; else revokedLow++ } else granted++
        }
      }
    })
    await yieldEventLoop()
  }
  // 记下本轮输入指纹：只有"span 条数变了"或"距本轮超过 MIN_INTERVAL"才会再算
  try {
    withTxn(db, () => {
      db.prepare("INSERT INTO meta(key,value) VALUES('triage_at',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(String(nowMs()))
      db.prepare("INSERT INTO meta(key,value) VALUES('triage_span_count',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(String(spanCount))
    })
  } catch {}
  return {
    processed,
    revoked: revokedLow + revokedHub, revokedLowInfo: revokedLow, revokedHub, granted,
    hubCutoff: cutoff == null ? null : +cutoff.toFixed(4),
    hubPct,
    hubSkipped: hubSkipped || null,
    boilerplateHeads: [...freq.entries()].filter(([h, c]) => c >= MIN_FREQ && h.trim().length <= MIN_LEN).length,
  }
}

export async function runCurator(sys, { budgetMs = 15000, jobs = ['triage', 'anchors', 'verbatim', 'finalize', 'skills', 'graph', 'decay', 'dedup', 'bias', 'probe'], dedup = {}, force = false } = {}) {
  assertWritable(sys.db)   // Phase 0 #5：只读打开的库上，维护作业一句话拒绝
  const results = {}
  const t0 = nowMs()
  for (const job of jobs) {
    const left = budgetMs - (nowMs() - t0)
    if (left <= 500) { results[job] = { interrupted: true, reason: 'budget exhausted' }; continue }
    const started = nowMs()
    let r
    try {
      if (job === 'triage') r = await jobTriage(sys, { force })
      // anchors 必须在 verbatim 之前：原话卡的入场前提是"这条事件有锚点"
      else if (job === 'anchors') r = await jobAnchors(sys, left)
      // verbatim 纯物化，直接 active（不走 finalize —— 理由见 jobVerbatim 注释），
      // 所以位置在 finalize 之前即可，不受 finalize 的算子裁决影响
      else if (job === 'verbatim') r = await jobVerbatim(sys, {})
      else if (job === 'finalize') r = await jobFinalize(sys, left)
      else if (job === 'skills') r = await jobSkills(sys, left)
      else if (job === 'graph') r = await jobGraph(sys)
      else if (job === 'decay') r = await jobDecay(sys)
      // LOCAL PATCH (2026-10-03)：检索即复习（巩固/复活）。读取 R 路径内存计数，
      // 批量强化 active 卡 strength/last_touch、复活连续命中的 cold 卡。
      else if (job === 'reinforce') r = jobReinforce(sys)
      // dedup 两趟：① 断言卡走向量近重复；② 逐字卡走**文本全等**（它们按设计没有 embedding，向量一辈子扫不到）。
      else if (job === 'dedup') {
        const a = await jobDedup(sys, { ...dedup })
        const b = await jobDedup(sys, { predicate: 'said', byText: true })
        r = { did: a, said: b, archived: a.archived + b.archived, evidenceMerged: a.evidenceMerged + b.evidenceMerged }
      }
      else if (job === 'bias') r = await jobBias(sys)      // 必须在 probe 之前：探针测的是**已中心化**后的 T
      else if (job === 'probe') r = await jobProbe(sys)
      // LOCAL PATCH (2026-10-11, v8.0): Token 记忆内核 —— 大管家整理 job（token 活跃度/冲突/状态流转，内核管理）
      else if (job === 'steward') r = await jobSteward(sys, left)
      else r = { skipped: 'unknown job' }
    } catch (e) {
      r = { error: String(e?.message || e) }
    }
    results[job] = r
    sys.db.prepare('INSERT INTO curator_log(job,started_at,finished_at,processed,budget,interrupted,note) VALUES(?,?,?,?,?,?,?)')
      .run(job, started, nowMs(), r.processed ?? 0, left, r.interrupted ? 1 : 0, clip(JSON.stringify(r), 200))
    // v8.1：每作业后 PASSIVE checkpoint + 让出，避免多作业累积 WAL 后触发
    // 一次 >50ms 的自动 checkpoint 尖峰（实测连续跑完整轮时主线程被占 ~108ms）。
    try { sys.db.exec('PRAGMA wal_checkpoint(PASSIVE)') } catch { /* 失败不阻断 */ }
    await yieldEventLoop()
  }
  // LOCAL PATCH (2026-10-03)：curator_log 保留上限（仿 recall_trace 的滚动账本，
  // 防止维护日志无限增长——这是记忆库长期膨胀的一个来源）。
  try {
    sys.db.prepare('DELETE FROM curator_log WHERE id NOT IN (SELECT id FROM curator_log ORDER BY id DESC LIMIT ?)').run(KEEP_CURATOR_LOG)
  } catch { /* 清理失败不阻断维护轮 */ }
  sys.markCardsDirty?.()  // Curator 可能写过 facts → 向量池懒重建（span_anchor 未变，不重扫）
  return results
}
/** LOCAL PATCH (2026-10-11, v8.0): Token 记忆内核整理 job —— 同步 fact_tokens、token 冲突、token 引用强化、状态流转。 */
async function jobSteward(sys, left) {
  const start = nowMs()
  let synced = 0, conflicts = 0, boosted = 0, toCold = 0, toArchived = 0
  try { synced = syncFactTokens(sys.db) } catch (e) { console.warn('[steward] syncFactTokens:', e?.message) }
  try { conflicts = tokenConflictDetect(sys.db) } catch (e) { console.warn('[steward] tokenConflictDetect:', e?.message) }
  try { boosted = tokenReferenceBoost(sys.db, { recentRounds: 200 }) } catch (e) { console.warn('[steward] tokenReferenceBoost:', e?.message) }
  try { const m = maintain(sys.db, { activeDays: 30, coldDays: 90 }); toCold = m.toCold; toArchived = m.toArchived } catch {}
  // LOCAL PATCH (2026-11-25, u5): 状态流转的同一拍清掉离场卡的 FTS/fact_tokens 行
  // （maintain/forgetMatch/REJECT 只改 facts 本身；见 db.js pruneStaleFts 的病灶注释）。
  let ftsPruned = 0, tokensPruned = 0
  try { const p = pruneStaleFts(sys.db); ftsPruned = p.ftsPruned; tokensPruned = p.tokensPruned } catch (e) { console.warn('[steward] pruneStaleFts:', e?.message) }
  return { synced, conflicts, boosted, toCold, toArchived, ftsPruned, tokensPruned, interrupted: Date.now() - start > (left?.budgetMs || 5000), processed: synced + conflicts + boosted + toCold + toArchived }
}
/** LOCAL PATCH (2026-10-03)：curator_log 保留的最大行数。 */
const KEEP_CURATOR_LOG = 2000


/* ── ⓪g verbatim：**原话卡** —— 把"有锚点、却一张卡都产不出来"的事件物化成可返回的原子
 *
 * 取证（bin/probe-jia.mjs + bin/probe-jia-cause.mjs，2026-09）：甲类（查询 = 用户原话）
 * 14 条漏召逐条查下来，**12/12 是同一件事** ——
 *   · 目标事件在 E 通道的余弦排名 **12 条里 12 条都是全场第 1~3**（未扣偏置 0.925~0.967），
 *     事件识别**完全正确**；
 *   · 14 个源事件 **100% 已在 span_anchor 池里**（假设乙"池没覆盖"不成立，0 例）；
 *   · 查询前 40 字 **100% 落在 user_head 原文内**（假设甲"400 字截断/窗口没盖住"也不成立，
 *     head 长度 30~401 字，窗口向量 1~11 个都正常）；
 *   · 12 个事件的 `fact_evidence` 现行卡数 **全部为 0**。
 * 而全库口径：5303 个有锚点的事件，只有 1702 个（**32.1%**）抽出过任何事实。
 * 漏的不是"表示"，是"**表示 → 可返回单元**"这一步：E 通道把事件排到第 1，
 * vecScan 却只能展开成**卡**（out.E.push 的元素是 {fact, score}），零卡事件 ⇒ 恒为空。
 * v0.1 赢在这一档，靠的是 mem_spans 整段存 10101 段近乎原话。
 *
 * 补法（不是照抄 v0.1 的整段存储 —— 那会把噪声控制和弃权纪律一起丢掉，见下面的护栏）：
 * 给"**抽取侧没能产出任何现行卡**"的事件，物化一张**原话卡**：内容就是用户自己的话。
 * 这是表示覆盖的补齐，不是降门限：门限、零分布、显著性判定、注入预算一律未动。
 *
 * 五条入场判据（每条都是已有的、结构性的判据，不是新调出来的阈值）：
 *   ① COALESCE(informative,1)=1  —— 事件有检索资格（triage 事件资格门）
 *   ② 在 span_anchor 里有向量   —— 已经进了事件索引，才有 E 通道可依
 *   ③ 该事件**没有现行卡**      —— 判据是"这个事件返回不了任何东西"，不是"像不像"
 *      （现行 = status='active' AND superseded_by IS NULL；被 NOOP/UPDATE 折进别处的
 *        旧卡不算数 —— 它们的证据已迁到别的事件，查询照样召不回本事件）
 *   ④ LENGTH(user_head) >= 24   —— 就是 VERBATIM_MIN 这一条线，不另立标准
 *   ⑤ **所在会话已有至少一张事实卡**（见下，这是弃权纪律的护栏）
 *
 * ⚠ 护栏⑤为什么必须有：丙类负样本（"该会话确无任何卡片"）正是由⑤排除掉的那 258 个
 *   事件构成的。v0.1 之所以在丙类上 **100% 误注入**，就是因为它对什么都存。
 *   本引擎与 v0.1 的核心差异就是"没被学习过的会话不因为逐字记下来而变得可召回" ——
 *   为了甲类分数把这条抹掉，等于用弃权纪律换召回，本末倒置。
 *
 * 为什么不走 pending → finalize：finalize 的算子裁决（NOOP/UPDATE）是给**断言卡**用的 ——
 *   "这条断言是不是旧断言的重复"。原话卡不是断言，没有"重复"可言：它按定义就是这个事件
 *   自己的逐字记录。让 finalize 裁决它，轻则被 NOOP 归档（修复自我抹除），重则被 UPDATE
 *   取代（版本链对"同一条原话"没有意义）。所以直接 active，并把这一条写进注释。
 *
 * embedding 留 NULL（不进内容池 S）：原话卡的语义表示**已经由事件锚点提供**（E 视图，
 * 多尺度窗口）。再往 S 里塞一份同一段文字的向量，是让同一条证据在两个视图里各记一次账，
 * 既抬 hubness 又改 S 的零分布。
 *
 * ⚠⚠ 关于词面通道 A：原话卡**要**进 A（实测：剔出 A 后甲类从 95.8% 掉到 85.0%，
 *   A 通道那部分收益是真的）。它带来的误注入风险不在这里治，而是治在**证据类型**上 ——
 *   recall.js 里的"原话卡不得以 A 的词面证据单独支撑注入"（与 lexDim 判据同族）。
 *   两者分工：这里管"排不排得进去"，那里管"允不允许开口"。
 *
 * embedding 仍留 NULL（不进内容池 S）：原话卡的语义表示**已经由事件锚点提供**（E 视图，
 * 多尺度窗口）。再往 S 里塞一份同一段文字的向量，是让同一条证据在两个视图里各记一次账，
 * 既抬 hubness 又改 S 的零分布。
 */
export const VERBATIM_MIN = 24   // 入场线：短于 24 字的原话多是填充轮，交给 triage 而不是这张卡

/* ⚠ 2026-09-27 删掉了这里一条**自锁闸门**：原先还要求"该会话至少已有一条 fact_evidence"。
 * 原话卡本身会写 fact_evidence ⇒ 一个还没产过任何卡的会话，永远过不了"先有卡才能补原话卡"
 * 这道门 —— 它把"这个会话是空的"当成了"这个会话不配记录"。
 * 实测代价（bin/diag-pool-coverage.mjs，快照库 <snapshot>.sqlite）：
 *   informative 且 ≥24 字的事件 3086 条，其中 2882 条（93.4%）已有现行卡；
 *   被这道门挡住的 190 条（6.2%）分布在 23 个"全会话零证据"的会话里。
 *   乙类取样池里同类占 21/240 = 8.75%。
 * 噪声控制不靠它：逐事件的 `informative` 位 + 长度线 + 必须有锚点（= 已被 triage 认过），
 * 三条都是 per-事件判据；会话级的"有没有别的卡"不是证据资格，只是历史偶然。 */

export async function jobVerbatim(sys, { minLen = VERBATIM_MIN, limit = 5000, dryRun = false } = {}) {
  const db = sys.db
  const rows = db.prepare(`
    SELECT s.session_id, s.start_seq, s.end_seq, s.time, s.user_head
    FROM spans s
    WHERE COALESCE(s.informative,1) = 1
      AND LENGTH(s.user_head) >= ?
      AND EXISTS (SELECT 1 FROM span_anchor a WHERE a.span_key = s.session_id || ':' || s.start_seq)
      /* 幂等判据改口径（v6.0）：原先是"这条事件**没有任何现行卡**才补原话卡"，
       * 于是有断言卡的 turn 永远没有逐字底账。实测账单（bin/diag-rank-gap.mjs，arm5，n=240 甲类）：
       *   目标 turn 的卡排在 6~10 名的只有 2 条，而**排在 40 名开外/根本不在榜上的有 25 条（10.4%）**
       *   —— top5 差 v0.1 的那 5 个点全在这一批里。它们不是"排序差一点"，是**这一轮没有逐字表示**：
       *   查询就是那句原话，而库里只有几句压缩过的断言卡。
       * 现在的口径：每个有锚点的 informative 事件都该有一条原话卡（逐字层＝事件的底账），
       * 断言卡照旧并存。幂等性由"该事件是否已有 said 卡"保证，重复跑是 no-op。
       * 噪声控制不在这里改：informative 位 + 长度线 + 必须有锚点，三条都还是 per-事件判据。
       *
       * LOCAL PATCH (2026-09-30): 幂等守卫改认"这个事件曾产过 said 卡"（任意状态），
       * 封死"退休卡再生"后门 —— 否则退休过的原话卡会被 verbatim 原样重建，让退休可逆。
       *   ⚠ 2026-09-30 守卫再收紧（封"退休卡再生"后门）：下面 NOT EXISTS 原来还带
       *   f.status='active' AND f.superseded_by IS NULL，等于"这张原话卡被归档/被并进别处了，
       *   就当它不存在" —— 于是 jobVerbatim 下一拍会**把同一段原话重新造一张新卡**，
       *   退休变成可逆操作：dedupe（同文件 archive 那步把并入方 UPDATE 成 cold）刚把旧卡收起来，
       *   verbatim 就把它复活。退休因此既不落 FTS 清理、也永远清不掉。
        *   实测活库（2026-09-30，只读统计；非固定值——本库持续摄入，条数会漂）：
        *   predicate='said' 的 cold 卡上千张，其中绝大多数 op='UPDATE'（dedupe 归档留下的），
        *   且每一张都还挂着 fact_evidence 指回当初那句原话——正是这条后门留下的疤：证据链在，守卫却当它不存在。
       *   口径改为：**这个事件只要曾经有过一张 said 卡，就不再产生候选**
       *   （不论 active/cold/DELETE，不论有没有被 superseded）。
       *   原话卡的幂等判据是"这段话说没说过"，不是"这张卡现在还在不在库里" ——
       *   退休是 curate 的裁决权，不是 verbatim 重新发言的许可。 */
      AND NOT EXISTS (
        SELECT 1 FROM fact_evidence fe JOIN facts f ON f.id = fe.fact_id
        WHERE fe.session_id = s.session_id AND fe.start_seq = s.start_seq
          AND f.predicate = 'said'
      )
    ORDER BY s.time DESC
    LIMIT ?
  `).all(minLen, limit)

  const insFact = db.prepare(`
    INSERT INTO facts(scope,subject,predicate,object,content,keywords,kind,confidence,strength,last_touch,op,event_time,ingest_time,status,embedding,session_id,start_seq,end_seq)
    VALUES('global','user','said',?,?,'','episode',0.9,1.0,?,'ADD',?,?,'active',?,?,?,?)
  `)
  const insEv = db.prepare('INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time) VALUES(?,?,?,?,?)')
  // LOCAL PATCH (2026-10-05, write-time dedup): 同一段原话在不同事件里重复出现时，
  // 之前每个事件会各写一张 said 卡（实测同一条 prompt 被记 6 次，sim=1.000）。
  // 写入前先按 object（=归一化原话前 60 字）查全局 active 的 said 卡；若已存在，把本事件
  // 的证据并入现有卡、刷新 last_touch/strength，不新增卡（也省一次 embedding 调用）。
  const stmtExistingSaid = db.prepare(`
    SELECT id FROM facts
    WHERE status='active' AND superseded_by IS NULL
      AND subject='user' AND predicate='said' AND object=?
    LIMIT 1
  `)
  const stmtRefreshSaid = db.prepare('UPDATE facts SET last_touch=?, strength=strength+0.1 WHERE id=?')
  let made = 0
  const sample = []
  if (dryRun) {
    for (const s of rows) {
      // 原话只做空白归一，不改一个字 —— 逐字记忆的前提就是"逐字"
      const head = String(s.user_head).replace(/\s+/g, ' ').trim()
      const content = '原话：「' + clip(head, 200) + '」'
      made++
      if (sample.length < 5) sample.push(content)
    }
    return { candidates: rows.length, made, minLen, dryRun: true, sample }
  }
  /* ── Phase 0 #2：事务里不再有任何 await ──
     原实现 BEGIN IMMEDIATE 之后在循环里逐行 `await embedText(head)`（最多 5000 次）：事务开着的时候事件循环
     照转，pre-step 的召回、轨迹写入、语料自愈全都在**同一个连接**上读到了未提交的行。现在分三段：
       A（同步读，无事务）归一原话、遗忘入口判定、写时去重判定 —— 决定每一行要不要嵌入；
       B（事务外，随便让出）只对"真要新卡"的行调 embedText；嵌入器降级时留 NULL（原话卡的表示由 E 锚点提供，
         NULL 本就是原话卡的合法状态，存量补齐走 _runSaidBackfill）；
       C（一个 withTxn）应用全部写入：卡 + 证据 + FTS + 语料增量 + token + 冲突，要么全成要么全不成。 */
  const plan = []
  for (const s of rows) {
    const head = String(s.user_head).replace(/\s+/g, ' ').trim()
    const content = '原话：「' + clip(head, 200) + '」'
    // LOCAL PATCH (2026-10-11, steward): 遗忘入口 —— 用户说"忘掉X/别再记"则软归档匹配卡，不写新 said 卡（0 token 规则，失败降级）
    if (forgetTarget(head)) { plan.push({ kind: 'forget', s, head }); continue }
    const existing = stmtExistingSaid.get(clip(head, 60))
    if (existing) { plan.push({ kind: 'existing', s, existing }); continue }
    plan.push({ kind: 'new', s, head, content })
  }
  let embedded = 0
  for (const p of plan) {
    if (p.kind !== 'new') continue
    // LOCAL PATCH (2026-10-03)：said 原话卡写入 embedding（进入 S 内容池，语义覆盖 100%）。
    // 用原话 head 做嵌入（与 S 检索向量同口径）；配合注入分节护栏（said ≤2 条）。
    p.emb = sys.vectorReady === false ? null : encodeBlob(await embedText(p.head))
    if (++embedded % 50 === 0) await yieldEventLoop()
  }
  try {
    withTxn(db, () => {
      for (const p of plan) {
        const s = p.s
        if (p.kind === 'forget') { forgetMatch(db, p.head); made++; continue }
        const existing = p.kind === 'existing' ? p.existing : stmtExistingSaid.get(clip(p.head, 60))   // 事务内复核：A 段之后可能已有同 object 的卡
        if (existing) {
          insEv.run(existing.id, s.session_id, s.start_seq, s.end_seq, s.time)
          stmtRefreshSaid.run(nowMs(), existing.id)
          made++
          continue
        }
        const r = insFact.run(clip(p.head, 60), p.content, nowMs(), s.time, nowMs(), p.emb, s.session_id, s.start_seq, s.end_seq)
        const id = Number(r.lastInsertRowid)
        insEv.run(id, s.session_id, s.start_seq, s.end_seq, s.time)
        syncFactFts(db, id, p.content, '')           // 词面通道（A）：实测剔掉它甲类要掉 10.8 个点
        corpusDelta(db, id, p.content + ' ', +1)     // BM25 语料统计增量（与全量重算同口径）
        // LOCAL PATCH (2026-10-11, steward): 大管家冲突检测 —— 四元组（subject/action/object/direction）冲突入 conflicts 表，失败降级不阻塞
        detectAndRecordConflicts(db, id, p.content)
        // LOCAL PATCH (2026-10-11, v8.0): Token 记忆内核 —— 写入固有部分：同步 fact_tokens（token 空间唯一表示）
        syncFactTokens(db, { factId: id })
        made++
        if (sample.length < 5) sample.push(p.content)
      }
      refreshCorpusSig(db)
      sys.markCardsDirty?.()
    })
  } catch (e) {
    return { error: String(e?.message || e), candidates: rows.length, made: 0 }
  }
  return { candidates: rows.length, made, minLen, dryRun: false, sample, embedded }
}


/* ── 事件锚点的多尺度窗口（v5.1）────────────────────────────────────────────
 * 为什么必须多尺度：单向量 CLS 池化把整段原话压成一个点。用户再提起时往往只**引用其中
 * 一段**（"你上次说的那个 fs.promises 的事"），那一段的语义被原话其余内容稀释 —— 这就是
 * 语义稀释。它只在**锚点视图**上成立：卡内容是裁剪过的短断言，本就没有可稀释的余地，
 * 实测内容视图改多向量反而更差（0.981 → 0.963），所以这个改造只做在锚点上。
 * 实测（bin/anchwin.mjs）G2 片段查询的事件识别准确率：整段锚点 0.600 → 窗口锚点 0.971，
 * 目标事件平均排名 2.40 → 1.00；G1（查询=整段原话）不受影响，仍是 0.981。
 *
 * 窗口参数不是调出来的，是**覆盖性约束**推出来的：
 *   记 L = 一次典型引用片段的长度。要让"任意长 L 的片段都完整落在某个窗口内"，
 *   必须 窗口长 W ≥ 2L  且  步长 S ≤ W − L。
 * 取 L = 40 字（口语引用的常见长度，也是 G2 金标准的片段长度）⇒ W = 80、S = 40
 * 是满足该约束的**最小开销**配置（再短的窗口会漏片段，再大的步长会留空隙）。
 * 末尾不足 L 字的残段丢弃：残段语义不足，只会给下面的 max 统计量添噪声。 */
const ANCHOR_WIN = 80        // 窗口长度 W（≥ 2L）
const ANCHOR_STRIDE = 40     // 步长 S（≤ W − L，保证覆盖）
const ANCHOR_MIN = 40        // 末尾残段的最小长度 L

/** 锚点索引的**结构版本号**：窗口配置一改，索引就与读取逻辑不再匹配 ⇒ 必须全量重建。
 *  与嵌入器版本并列存进 meta anchor_version（形如 "bge|span-ms80-40"）。 */
export const ANCHOR_SCHEMA = `span-ms${ANCHOR_WIN}-${ANCHOR_STRIDE}`

/** 一段原话 → 事件锚点向量组：seq 0 = 整段，seq ≥ 1 = 覆盖式滑动窗口。
 *  召回时事件得分取组内 max（即 ColBERT 式的 late-interaction MaxSim，
 *  但作用在**事件**这一层：先定位是哪件事，再在事件内选卡）。 */
export async function buildSpanAnchorVecs(userHead) {
  const h = String(userHead || '')
  if (h.length < 2) return []
  const out = [await embedText(h)]
  for (let s = 0; s + ANCHOR_MIN <= h.length; s += ANCHOR_STRIDE) {
    const w = h.slice(s, s + ANCHOR_WIN)
    if (w.length < ANCHOR_MIN) break
    out.push(await embedText(w))
  }
  return out
}

/** 增量补挂（finalize 用）：锚点是**事件**的属性，已存在则跳过（幂等，与 init 全量重建同源）。
 *  Phase 0 #3：拆成"算"与"写"两半 —— prepareAnchor（async，事务外）算向量，applyAnchor（同步）在调用方
 *  的事务里落库。锚点向量是 finalize 一张卡时唯一的另一个 await，必须在事务之前完成。 */
async function prepareAnchor(sys, factId, sessionId, startSeq, cache) {
  if (!sessionId || startSeq == null) return null
  const k = sessionId + ':' + startSeq
  if (cache.has(k)) return null
  cache.set(k, 1)
  const has = sys.db.prepare('SELECT 1 FROM span_anchor WHERE span_key=? LIMIT 1').get(k)
  if (has) return null
  const sp = sys.db.prepare('SELECT user_head FROM spans WHERE session_id=? AND start_seq=?').get(sessionId, startSeq)
  if (!sp?.user_head) return null
  if (sys.vectorReady === false) return null   // Phase 0 #6：降级期不写锚点
  return { k, vecs: await buildSpanAnchorVecs(sp.user_head) }
}

/** 把 prepareAnchor 的结果写进 sidecar + span_anchor（同步；调用方负责 flushAnchorStore 与 markAnchorDirty）。 */
function applyAnchor(sys, anchor, aPath) {
  if (!anchor) return
  // LOCAL PATCH (2026-11-25, u5): 锚点 BLOB 追加进 sidecar，主库只写 (span_key, seq, off, len)
  const up = sys.db.prepare('INSERT OR REPLACE INTO span_anchor(span_key, seq, off, len, embedding) VALUES(?,?,?,?,X\'\')')
  for (let i = 0; i < anchor.vecs.length; i++) {
    const { off, len } = appendAnchorBlob(aPath, encodeBlob(anchor.vecs[i]))
    up.run(anchor.k, i, off, len)
  }
}

/** ⑨' anchors：给"有 informative 位、却没锚点"的事件补挂多尺度锚点（幂等、预算制）。
 * 为什么必须单独成一条作业：锚点原先只有两个来源 —— init 时按版本全量重建，
 * 或 finalize 时顺带补挂（setAnchor）。两个都要求"这张卡存在"，而 jobVerbatim 又要求
 * "这条事件有锚点"，于是**没产出过卡的事件永远进不了 E 视图**（先有鸡先有蛋）。
 * v5.8 拆掉会话级自锁闸门之后，锚点就是原话卡唯一的入场前提，所以补锚点必须自己会跑。
 * 实测缺口（快照）：informative 且 ≥24 字的事件里缺锚点的 16 条 / 3086 条 = 0.5%；
 * 在线写回时每出一个新 turn 就会多一条，所以这是常驻缺口，不是一次性欠账。 */
/** 准入放宽（2026-09-27 夜，配对账单见 README「v6.1 事后三笔」）：
 * 锚点是**事件的表示**，不是"这段话信息量够不够"的判决 —— 后者归 informative（决定逐字层与卡片）。
 * 原先 informative=0 就不建锚点，于是出现自相矛盾的状态：库里已经存着**引用这一轮**的现行卡，
 * 但 E 视图看不见这件事 ⇒ 绝对同事件许可永远开不了口（弃权题取证：arm6 十条里六条死在这条上，
 * 全库有 42~47 个"有现行卡却无锚点"的 span）。改成：**有现行卡就要锚**，与 triage 判定解耦。
 * 代价可忽略（每库 +42 条锚点 / 11,391 = 0.4%，E 的零分布不搬家）；收益由配对两臂判（不涨即撤）。
 */
export async function jobAnchors(sys, budgetMs = 15000, limit = 500) {
  const t0 = nowMs()
  if (sys.vectorReady === false) return { processed: 0, candidates: 0, vecs: 0, ms: 0, interrupted: false, skipped: 'embed degraded' }   // Phase 0 #6
  const rows = sys.db.prepare(`
    SELECT s.session_id, s.start_seq, s.user_head
    FROM spans s
    WHERE (COALESCE(s.informative,1) = 1 OR EXISTS (SELECT 1 FROM fact_evidence fe JOIN facts f ON f.id = fe.fact_id WHERE fe.session_id = s.session_id AND fe.start_seq = s.start_seq AND f.status='active' AND f.superseded_by IS NULL)) AND LENGTH(s.user_head) >= ?
      AND NOT EXISTS (SELECT 1 FROM span_anchor a WHERE a.span_key = s.session_id || ':' || s.start_seq)
    ORDER BY s.time DESC LIMIT ?
  `).all(VERBATIM_MIN, limit)
  // 阶段 A（事务外）：把本轮预算内的锚点向量全部算完 —— 事务里不许有 await（Phase 0 #1/#3）
  const work = []
  let vecs = 0
  for (const sp of rows) {
    if (nowMs() - t0 > budgetMs) break
    const vs = await buildSpanAnchorVecs(sp.user_head)
    work.push({ k: sp.session_id + ':' + sp.start_seq, vecs: vs })
    vecs += vs.length
  }
  // 阶段 B：一个事务写元数据；sidecar 字节在 COMMIT 之前 fsync（Phase 0 #7）
  // LOCAL PATCH (2026-11-25, u5): 锚点 BLOB 追加进 sidecar，主库只写元数据
  const aPath = anchorStorePath(sys.dbPath)
  const done = work.length
  if (done) {
    withTxn(sys.db, () => {
      for (const w of work) {
        applyAnchor(sys, w, aPath)
      }
      flushAnchorStore(aPath)
    })
    sys.markAnchorDirty?.()
  }
  return { processed: done, candidates: rows.length, vecs, ms: nowMs() - t0, interrupted: done < rows.length }
}

/** ② finalize：pending → 阈值裁决 → active + 嵌入 + 证据链（v7.0 起灰区不再交给模型判）
 *  Phase 0 #3：一张卡 = 一个事务。原实现每张卡 ~8 条相关写入之间夹着 3 个 await：status='active' 先落、
 *  嵌入和 FTS 行后落 —— 中途崩溃就留下"active 却在词面通道里隐形"的卡。现在嵌入与锚点向量在事务之前算好，
 *  事务里只有同步写入：status / 证据 / 语料增量 / embedding / FTS / 锚点要么全成，要么这张卡仍是 pending。 */
export async function jobFinalize(sys, budgetMs) {
  const t0 = nowMs()
  const anchorCache = new Map() // spanKey → 本轮已处理（幂等去重）
  const pend = sys.db.prepare("SELECT * FROM facts WHERE status='pending' ORDER BY id ASC LIMIT 500").all()
  let processed = 0, ops = { ADD: 0, UPDATE: 0, NOOP: 0 }
  // Phase 0 #6：裁决靠"新卡向量 × 存量卡向量"的余弦 —— 嵌入器降级时两者不在同一语义空间，比出来的 NOOP/UPDATE
  // 是掷骰子。降级 ⇒ 整个作业跳过，候选留 pending 等嵌入器回来；绝不写半张卡的向量。
  if (sys.vectorReady === false) return { processed: 0, ops, interrupted: false, skipped: 'embed degraded', pending: pend.length }
  const getFts = sys.db.prepare(`
    SELECT f.* FROM facts f WHERE f.status='active' AND f.subject=? AND f.predicate=? AND f.scope=? AND f.id<>?
    ORDER BY f.strength DESC LIMIT 12
  `)
  const getAllActive = sys.db.prepare("SELECT * FROM facts WHERE status='active' AND scope=? AND embedding IS NOT NULL LIMIT 800")
  const spanInformative = sys.db.prepare('SELECT COALESCE(informative,1) AS informative FROM spans WHERE session_id=? AND start_seq=?')
  const aPath = anchorStorePath(sys.dbPath)
  for (const p of pend) {
    if (nowMs() - t0 > budgetMs) return { processed, ops, interrupted: true }
    // Triage is an upstream eligibility decision. Never promote a candidate
    // whose source turn was revoked or whose confidence is below the durable
    // fact floor; it remains auditable as pending instead of polluting recall.
    const source = p.session_id != null && p.start_seq != null ? spanInformative.get(p.session_id, p.start_seq) : null
    if (source && Number(source.informative) === 0 || Number(p.confidence || 0) < 0.45) {
      withTxn(sys.db, () => { sys.db.prepare("UPDATE facts SET status='cold', op='REJECT' WHERE id=? AND status='pending'").run(p.id) })
      processed++
      continue
    }
    // ── 事务外的两个 await：嵌入（必需）与锚点向量（仅 ADD/UPDATE 需要）──
    const emb = await embedText(p.content)
    // --- 找相似旧卡（同主谓优先 + 全库向量兜底）---
    let best = null, bestSim = 0
    for (const cand of getFts.all(p.subject, p.predicate, p.scope, p.id)) {
      let sim
      if (cand.embedding) sim = cosine(emb, decodeBlob(cand.embedding))
      else sim = jaccard(terms(p.content), terms(cand.content))
      if (sim > bestSim) { bestSim = sim; best = cand }
    }
    if (bestSim < SIM_UPDATE) {
      // 全库向量兜底（不同谓词也可能语义重复）
      for (const cand of getAllActive.all(p.scope)) {
        const sim = cosine(emb, decodeBlob(cand.embedding))
        if (sim > bestSim) { bestSim = sim; best = cand }
      }
    }

    // ── 阈值裁决（v7.0 起这是唯一路径）──
    let op = 'ADD'
    if (best && bestSim >= SIM_NOOP) op = 'NOOP'
    else if (best && bestSim >= SIM_UPDATE && best.predicate === p.predicate && best.scope === p.scope) op = 'UPDATE'
    const anchor = op === 'NOOP' ? null : await prepareAnchor(sys, p.id, p.session_id, p.start_seq, anchorCache)

    // ── 一张卡一个事务：从此处到 COMMIT 没有任何 await ──
    withTxn(sys.db, () => {
      if (op === 'NOOP') {
        sys.db.prepare('UPDATE facts SET strength=MIN(3.0, strength*1.15), last_touch=? WHERE id=?').run(nowMs(), best.id)
        // pending 卡转正为证据补充（内容并入旧卡证据，不重复注入）
        sys.db.prepare("UPDATE facts SET status='cold', op='NOOP', superseded_by=? WHERE id=?").run(best.id, p.id)
        linkEvidence(sys, best.id, p)
        // 语料无变化：best 仍在语料中，p 从未入过语料 → 零 delta
      } else if (op === 'UPDATE') {
        sys.db.prepare("UPDATE facts SET status='cold', superseded_by=?, op='UPDATE' WHERE id=? AND status='active' AND superseded_by IS NULL").run(p.id, best.id)
        sys.db.prepare("UPDATE facts SET status='active', superseded_by=NULL, op='UPDATE' WHERE id=?").run(p.id)
        linkEvidence(sys, p.id, p)
        // 规模层：旧版出语料，新版入语料（文本口径与全量重算严格一致）
        corpusDelta(sys.db, best.id, best.content + ' ' + (best.keywords || ''), -1)
        corpusDelta(sys.db, p.id, p.content + ' ' + (p.keywords || ''), +1)
        applyAnchor(sys, anchor, aPath)
      } else {
        sys.db.prepare("UPDATE facts SET status='active' WHERE id=?").run(p.id)
        linkEvidence(sys, p.id, p)
        corpusDelta(sys.db, p.id, p.content + ' ' + (p.keywords || ''), +1)
        applyAnchor(sys, anchor, aPath)
      }
      sys.db.prepare('UPDATE facts SET embedding=?, confidence=MAX(confidence,?) WHERE id=?')
        .run(encodeBlob(emb), p.confidence, p.id)
      // v2.0.1 修复：转正（ADD/UPDATE → active）时同步 FTS 索引；NOOP 卡转 cold 不入索引
      if (op !== 'NOOP') syncFactFts(sys.db, p.id, p.content, p.keywords)
      if (anchor) { flushAnchorStore(aPath); sys.markAnchorDirty() }   // 锚点字节先于记录它们的元数据落盘（Phase 0 #7）
    })
    ops[op] = (ops[op] || 0) + 1
    processed++
  }
  // delta 批次完整跑完才刷新签名（中断则留旧签名 → 读侧下次全量自愈）
  withTxn(sys.db, () => refreshCorpusSig(sys.db))
  return { processed, ops }
}

function linkEvidence(sys, factId, cand) {
  if (!cand.session_id) return
  sys.db.prepare(`
    INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time) VALUES(?,?,?,?,?)
  `).run(factId, cand.session_id, cand.start_seq ?? 0, cand.end_seq ?? 0, cand.event_time ?? null)
}

function jaccard(a, b) {
  if (!a.size || !b.size) return 0
  let inter = 0
  for (const x of a) if (b.has(x)) inter++
  return inter / (a.size + b.size - inter)
}

/** ② 身份解析 + 图合并：从事实卡抽实体 → 全局节点（别名归一）→ 双时态边 */
export async function jobGraph(sys) {
  const db = sys.db
  const rows = db.prepare(`
    SELECT f.* FROM facts f LEFT JOIN edges e ON e.fact_id=f.id
    WHERE f.status='active' AND e.fact_id IS NULL LIMIT 400
  `).all()
  // v8.1：预编译语句移出循环（原实现在 getNode 里每次调用都 prepare，造成
  // 同步 SQL 编译开销累积为 >50ms 的批内长块）。只执行不编译。
  const selNode = db.prepare('SELECT * FROM nodes WHERE canonical=?')
  const selAlias = db.prepare("SELECT * FROM nodes WHERE aliases LIKE ? LIMIT 1")
  const insNode = db.prepare('INSERT INTO nodes(canonical,aliases,kind,freq,updated_at) VALUES(?,?,?,?,?)')
  const selNodeById = db.prepare('SELECT * FROM nodes WHERE id=?')
  const updFreq = db.prepare('UPDATE nodes SET freq=freq+1, updated_at=? WHERE id=?')
  const insEdge = db.prepare(`
    INSERT OR IGNORE INTO edges(src,dst,kind,event_from,event_to,weight,ingest_at,fact_id)
    VALUES(?,?,?,?,?,1.0,?,?)
  `)
  const getNode = (name, kind) => {
    const canon = String(name).toLowerCase().replace(/[\\\/\s]+$/g, '').trim()
    let n = selNode.get(canon)
    if (!n) {
      const aliasCheck = selAlias.get('%"' + canon.replace(/"/g, '') + '"')
      if (aliasCheck) n = aliasCheck
    }
    if (!n) {
      const r = insNode.run(canon, '[]', kind, 0, nowMs())
      n = selNodeById.get(r.lastInsertRowid)
    }
    updFreq.run(nowMs(), n.id)
    return n.id
  }
  let linked = 0, processed = 0
  // v8.1：每 25 行一个事务 + 批间让出（消除隐式事务 fsync 尖峰与长阻塞）
  // Phase 0 #1：切片成批、每批 withTxn —— 抛错必 ROLLBACK，不再留下孤儿事务（空结果集也不会白开一个）
  for (let i = 0; i < rows.length; i += 25) {
    const batch = rows.slice(i, i + 25)
    withTxn(db, () => {
      for (const f of batch) {
        processed++
        const subjectNode = getNode(f.subject, 'actor')
        const ents = extractEntities(f.object + ' ' + f.content)
        for (const [name, kind] of ents) {
          const id = getNode(name, kind)
          insEdge.run(subjectNode, id, f.predicate, f.event_time ?? null, null, nowMs(), f.id)
          linked++
        }
      }
    })
    await yieldEventLoop()
  }
  return { processed, linked }
}

const PATH_RE = /[A-Za-z]:\\[\w\-. \\]{3,40}/g
function extractEntities(text) {
  const out = []
  for (const m of String(text).matchAll(PATH_RE)) out.push([m[0].replace(/\\+$/,''), 'path'])
  for (const m of String(text).matchAll(/\b(sqlite|postgres|mysql|node|electron|python|deepseek|stata|ftxui|qwen|loRA)\b/gi)) {
    out.push([m[1].toLowerCase(), 'tech'])
  }
  return out.slice(0, 6)
}

/** ④ 技能蒸馏：工具计时遥测流（TOOL-PRE / TOOL-POST / TOOL-SLOW）→ 技能卡（trigger/steps/pitfalls）。
 *  事件来自 adapter.toolTelemetry()（AsyncIterable<{kind,name,resultIsError?,ms?}>）—— 宿主把它自己的
 *  工具计时日志解码成这个形状；没有适配器就不跑。 */
export async function jobSkills(sys, budgetMs) {
  const t0 = nowMs()
  const events = typeof sys.adapter?.toolTelemetry === 'function' ? sys.adapter.toolTelemetry() : null
  if (!events) return { processed: 0, skipped: 'no tool telemetry' }
  const stats = new Map()
  const statOf = (name) => {
    let s = stats.get(name)
    if (!s) stats.set(name, (s = { calls: 0, slow: 0, err: 0, msSum: 0, msN: 0 }))
    return s
  }
  for await (const j of events) {
    if (nowMs() - t0 > budgetMs) break
    if (!j || !j.name) continue
    if (j.kind === 'TOOL-PRE') statOf(j.name).calls++
    else if (j.kind === 'TOOL-POST') { if (j.resultIsError) statOf(j.name).err++ }
    else if (j.kind === 'TOOL-SLOW') {
      const s = statOf(j.name)
      s.slow++
      if (typeof j.ms === 'number') { s.msSum += j.ms; s.msN++ }
    }
  }
  const insSkill = sys.db.prepare(`
    INSERT INTO skills(trigger,steps,pitfalls,success_rate,uses,last_used_at,evidence) VALUES(?,?,?,?,?,?,?)
  `)
  const existing = new Set(sys.db.prepare("SELECT trigger FROM skills").all().map((r) => r.trigger))
  let made = 0
  withTxn(sys.db, () => {
    for (const [tool, s] of stats) {
      if (!s.slow && !s.err) continue
      const trigger = '调用 ' + tool + ' 之前'
      if (existing.has(trigger)) continue
      const avgSlow = s.msN ? Math.round(s.msSum / s.msN) : 0
      const pitfalls = []
      if (s.slow) pitfalls.push('实测有 ' + s.slow + ' 次慢调用' + (avgSlow ? '（平均 ' + avgSlow + 'ms）' : '') + '，先预估返回体量、必要时分页/限量')
      if (s.err) pitfalls.push('实测失败率 ' + (100 * s.err / Math.max(1, s.calls)).toFixed(1) + '%，失败后先查参数再重试')
      insSkill.run(trigger, '1) 明确最小参数集 2) 先小范围试探 3) 失败即停并读错误原文',
        pitfalls.join('；'), 1 - (s.err / Math.max(1, s.calls)), 0, null,
        'tool-telemetry: calls=' + s.calls + ' slow=' + s.slow + ' err=' + s.err)
      made++
    }
  })

  return { processed: stats.size, made }
}

/** ⑤ 遗忘报告：惰性衰减模型下的冷候选（不物理删，只降权/归档建议） */
export async function jobDecay(sys) {
  const now = nowMs()
  const rows = sys.db.prepare("SELECT * FROM facts WHERE status='active' LIMIT 3000").all()
  let cold = 0, processed = 0
  const upd = sys.db.prepare("UPDATE facts SET status='cold' WHERE id=?")
  // v8.1：每 500 条让出一次，避免惰性衰减阶段同步主线程长冻结
  for (const f of rows) {
    processed++
    const es = effectiveStrength(f, now)
    // LOCAL PATCH (2026-10-03)：新记忆巩固期 —— 刚写入 24h 内的卡不因「还没被问」
    // 就被 decay 归档（记忆需要巩固期，符合记忆固化理论；不改变检索排序，零风险）。
    if (es < 0.12 && f.op !== 'UPDATE' && !isImportantFact(f) && !isFreshMemory(f, now)) {
      upd.run(f.id)
      corpusDelta(sys.db, f.id, f.content + ' ' + (f.keywords || ''), -1) // 出语料（规模层增量）
      cold++
    }
    if (processed % 500 === 0) await yieldEventLoop()
  }
  refreshCorpusSig(sys.db)
  const active = sys.db.prepare("SELECT COUNT(*) c FROM facts WHERE status='active'").get().c
  return { processed: rows.length, coldArchived: cold, active }
}

/** LOCAL PATCH (2026-10-03)：判断一张事实卡是否「高重要度」。
 *  纯规则、零 LLM：按类型/置信度/已强化强度保护关键记忆，防止被惰性衰减误归档。 */
function isImportantFact(f) {
  if (f.kind === 'project' || f.kind === 'policy' || f.kind === 'environment' || f.kind === 'user') return true
  if (f.predicate === 'constraint' || f.predicate === 'project' || f.predicate === 'policy') return true
  if (Number(f.confidence ?? 0) >= 0.75) return true
  if (Number(f.strength ?? 0) >= 2.0) return true
  return false
}

/** LOCAL PATCH (2026-10-03)：新记忆巩固期（24h 内不被惰性衰减归档）。 */
const MEMORY_CONSOLIDATION_MS = 24 * 60 * 60 * 1000
function isFreshMemory(f, now) {
  const t = Number(f.ingest_time || f.event_time || 0)
  return t > 0 && (now - t) < MEMORY_CONSOLIDATION_MS
}

/**
 * LOCAL PATCH (2026-10-03)：检索即复习（记忆巩固 + 冷卡复活）。
 *
 * 理论依据（双成分模型 + 检索练习）：记忆的可提取性应随成功检索而增强，
 * 而不是只随 event_time 单向指数衰减。R 路径（recallCore/recallTool）保持纯读，
 * 只在内存 Map（sys._recalled）里累计被注入/被主动召回的 fact id；
 * 本作业在空闲维护轮把计数批量写回：
 *   - active 卡：strength = MIN(3.0, strength*1.1)，last_touch=now（衰减变慢）；
 *   - cold 卡：若被主动检索命中 ≥2 次，复活为 active（用户「又问到了」= 记忆仍有用）。
 * 全程零 LLM、不改变检索排序语义，只改变记忆寿命与状态。
 */
export function jobReinforce(sys) {
  const rec = sys._recalled
  if (!rec || rec.size === 0) return { processed: 0, reinforced: 0, revived: 0 }
  const now = nowMs()
  const rows = []
  for (const [id, r] of rec) rows.push([id, r.count, r.lastTs])
  rec.clear()
  const get = sys.db.prepare('SELECT status FROM facts WHERE id=?')
  const boost = sys.db.prepare("UPDATE facts SET strength=MIN(3.0, strength*1.1), last_touch=? WHERE id=?")
  const revive = sys.db.prepare("UPDATE facts SET status='active', last_touch=? WHERE id=?")
  let reinforced = 0, revived = 0
  for (const [id, count] of rows) {
    const f = get.get(id)
    if (!f) continue
    if (f.status === 'active') {
      boost.run(now, id)
      reinforced++
    } else if (f.status === 'cold' && count >= 2) {
      revive.run(now, id)
      revived++
    }
  }
  return { processed: rows.length, reinforced, revived }
}

/** ⑧ dedup：事件摘要卡（predicate='did'）的语义去重（v5.7）。
 *
 * 病根（历史）：v5.6~v6.x 的 episode 作业曾用生成模型从 span 的 assistant_tail 蒸馏"当时做了什么"（v7.0 已删该作业）。
 * 同一件事被反复问、反复做时，每个 span 各自蒸馏出一张措辞略异的摘要卡 ——
 * 实测 1142 张现行 did 卡里有 35 个 cos>0.9 的近重复组（最大一组 15 张，全是
 * "解释 JavaScript 闭包"），16 组连 (predicate,object) 都字面相同。
 *
 * 为什么这要治（不是"看着乱"，是有可测后果）：零分布是在**被检验的同一批卡**上拟合的，
 * 一叠几乎同义的卡在同一次查询里贡献 N 份几乎相同的分数 ⇒ 尾部质量被顶厚 ⇒
 * 稳健尺度估计量 σ̂ 被抬高 ⇒ z = (s−μ)/σ 偏小。实测补 did 卡前后的误注入率
 * 1.3% → 5.0%（bin/ab-v2.mjs，丙+丁 n=80）。去重是**缩语料**，不是降门槛。
 *
 * 判据：两张卡 embedding 余弦 > 0.9 ⇒ 同一条事件。
 * 归并走**版本链**（铁律#4：只归档，不物理删，历史可回放）：
 *   被并入卡 → status='cold'、op='UPDATE'、superseded_by=保留者
 *   证据 → INSERT OR IGNORE 迁到保留者（一条都不能丢）
 *   问句向量 → 删（doc2query 视图会引用归档卡，留着就是给死卡投票）
 *   BM25 语料统计 → corpusDelta(-1) + refreshCorpusSig（规模层必须同步，否则 df/N 失真）
 *
 * 幂等：候选集只取 status='active' AND superseded_by IS NULL，归档过的卡第二遍根本不在
 * 候选里；UPDATE 带同样的守卫条件；证据插入走 OR IGNORE（主键 fact_id+session+start_seq）。
 * 连通分量是**传递闭包**：A~B、B~C 即 A、B、C 同属一条事件（判据本身是二元的，
 * 事件身份才有传递性），但链上两端可能只到 0.8x —— 这是去重阈值本身的性质，不是 bug。
 */
export const DEDUP_SIM = 0.9   // did 卡近重复判据：余弦 > 0.9 ⇒ 同一条事件

/** ⑥ dedup：把"同一条事实被记了 N 遍"合并成一张卡 + N 条证据。
 *  两种判据：向量近重复（默认，cos>th，服务 did/claim 这类断言卡）与**逐字文本全等**（byText，服务 `said` 卡
 *  —— 它们按设计 embedding 留 NULL（表示由 E 视图的锚点提供），向量版一辈子扫不到它们）。
 *  关键动作是 `moveEv`：被归档卡的事实证据整批迁到保留卡名下 ⇒ 一张卡带着它出现过的**全部会话**，会话归属不丢。
 *  ⇒ 判据侧（sessOf / turn 目标都从 fact_evidence 算）理论上一条轴都不该动 —— 这正是要用配对两臂验的事：
 *  v6.4 在**读侧**丢票把 甲 top5 从赢做成输，就是"丢卡不迁证据"的下场。 */
export async function jobDedup(sys, { predicate = 'did', th = DEDUP_SIM, dryRun = false, limit = 4000, byText = false, minText = 24, judgeGate = undefined } = {}) {
  const db = sys.db
  const gate = judgeGate ?? sys.config?.judgeGate ?? true
  const t0 = nowMs()
  const before = Number(db.prepare("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL AND predicate=?").get(predicate).c)
  const rows = db.prepare(`
    SELECT id, content, keywords, strength, confidence ${byText ? '' : ', embedding'}
    FROM facts WHERE status='active' AND superseded_by IS NULL AND predicate=? ${byText ? '' : 'AND embedding IS NOT NULL'}
    ORDER BY id ASC LIMIT ?`).all(predicate, limit)

  const result = {
    processed: rows.length, predicate, threshold: th, mode: byText ? 'text' : 'vector', groups: 0, archived: 0,
    evidenceMerged: 0, noEmb: 0, badDim: 0, badProvCards: 0, badProvRows: 0, judgeGate: gate, before, after: before,
    ms: 0, dryRun: !!dryRun,
  }
  if (rows.length < 2) { result.ms = nowMs() - t0; return result }

  // 只保留向量维度正确的卡（坏向量不参与判定，宁可漏判不可误判）；byText 模式不看向量
  // 键**不截断**：截断到固定长度会把"前 200 字相同、后面不同"的两句并成一条（这正是我们要避免的那类错误）
  const normKey = (t) => String(t || '').replace(/\s+/g, '')
  const cards = []
  const pending = []
  let scanned = 0
  // v8.1：每 500 行让出一次，避免 said 趟字符串规范化循环同步主线程
  for (const r of rows) {
    scanned++
    if (!byText) {
      const v = decodeBlob(r.embedding)
      if (!v) { result.noEmb++; continue }
      if (v.length !== DIM) { result.badDim++; continue }
      cards.push({ id: Number(r.id), content: String(r.content), keywords: String(r.keywords || ''), strength: Number(r.strength || 0), confidence: Number(r.confidence || 0), v })
    } else {
      const k = normKey(r.content)
      if (k.length < (minText || 24)) continue     // 短行不合并：路径/标题撞字不代表同一条事实
      pending.push({ id: Number(r.id), content: String(r.content), keywords: String(r.keywords || ''), strength: Number(r.strength || 0), confidence: Number(r.confidence || 0), v: null, k })
    }
    if (scanned % 500 === 0) await yieldEventLoop()
  }
  /* ⚠ byText 的键**不能直接用卡内容**：逐字卡按设计截断到 ~187 字并加省略号，
   *   两句只在截断点之后才不同的长原话会被并成一张（实测 279 组里有 3 组这样，出处被张冠李戴）。
   *   ⇒ 用该卡**主证据 span 的完整原话**当键；查不到 span 的卡退回用内容（那种卡本来就是全文，没截断）。 */
  if (byText && pending.length) {
    const spanText = new Map()
    // v8.1：把 4247 级的大 IN 查询拆成每 500 一批，批间让出，避免 said 趟同步 JOIN 长阻塞
    const BATCH = 500
    for (let b = 0; b < pending.length; b += BATCH) {
      const chunk = pending.slice(b, b + BATCH)
      for (const r of db.prepare(`SELECT fe.fact_id f, s.user_head h FROM fact_evidence fe
          JOIN spans s ON s.session_id = fe.session_id AND s.start_seq = fe.start_seq
          WHERE fe.fact_id IN (SELECT value FROM json_each(?)) ORDER BY fe.rowid ASC`).all(JSON.stringify(chunk.map((p) => p.id)))) {
        const f = Number(r.f)
        if (!spanText.has(f)) spanText.set(f, [])
        spanText.get(f).push(String(r.h || ''))
      }
      if (b + BATCH < pending.length) await yieldEventLoop()
    }
    const saidText = (s) => {
      const m = String(s || '').match(/^原话[：:]\s*「([\s\S]*)」$/)
      return m ? m[1] : String(s || '')
    }
    const gateKey = (t) => normKey(t).replace(/…/g, '').replace(/\.\.\./g, '')
    for (const p of pending) {
      const quotes = (spanText.get(p.id) || []).map(gateKey).filter(Boolean)
      if (gate) {
        const text = gateKey(saidText(p.content))
        const bad = quotes.filter((q) => !q.startsWith(text))
        if (bad.length) {
          result.badProvCards++
          result.badProvRows += bad.length
          continue                       // 出处站不住的卡不参与合并；留给 repair 处理
        }
        const uniq = [...new Set(quotes)].sort()
        if (uniq.length) {
          p.k = uniq.length === 1 ? uniq[0] : uniq.join('\u0000')  // 多出处必须整套相同才可合并
          cards.push(p)
          continue
        }
      } else {
        const full = quotes[0] || ''
        if (full.length >= (minText || 24)) { p.k = full; cards.push(p); continue }
      }
      cards.push(p)                                   // 没有 span 可依：退回按内容合（内容即全文）
    }
  }
  if (cards.length < 2) { result.ms = nowMs() - t0; return result }

  // 证据条数（保留者择先的第二判据）
  const evCount = new Map()
  // v8.1：把 4247 级的大 IN GROUP BY 拆成每 500 一批，批间让出
  const EV_BATCH = 500
  for (let b = 0; b < cards.length; b += EV_BATCH) {
    const chunk = cards.slice(b, b + EV_BATCH)
    for (const r of db.prepare(`
      SELECT fact_id, COUNT(*) c FROM fact_evidence
      WHERE fact_id IN (SELECT value FROM json_each(?)) GROUP BY fact_id`).all(JSON.stringify(chunk.map(c => c.id))))
      evCount.set(Number(r.fact_id), Number(r.c))
    if (b + EV_BATCH < cards.length) await yieldEventLoop()
  }

  /* ── 一遍 O(n²) 扫出所有 cos>th 的对，并查集聚成"同一条事件" ── */
  const parent = cards.map((_, i) => i)
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x] } return x }
  const uni = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[b] = a }
  let pairs = 0
  for (let i = 0; i < cards.length; i++)
    for (let j = i + 1; j < cards.length; j++) {
      if (byText ? cards[i].k === cards[j].k : cosine(cards[i].v, cards[j].v) > th) uni(i, j)
      // v8.1：每 1000 对让出一次，避免 O(n²) 去重扫描（said 文本趟最坏 ~千万对）同步主线程长冻结
      if (++pairs % 1000 === 0) await yieldEventLoop()
    }
  const comp = new Map()
  for (let i = 0; i < cards.length; i++) { const r = find(i); if (!comp.has(r)) comp.set(r, []); comp.get(r).push(i) }
  const groups = [...comp.values()].filter(g => g.length > 1)
  result.groups = groups.length
  if (!groups.length || dryRun) { result.ms = nowMs() - t0; result.after = before; return result }

  /* ── 择保留者：strength 大 → 证据多 → 置信度高 → id 小（id 小 = 更早的蒸馏，是"原件"）── */
  const byPriority = (a, b) => (cards[b].strength - cards[a].strength)
    || ((evCount.get(cards[b].id) || 0) - (evCount.get(cards[a].id) || 0))
    || (cards[b].confidence - cards[a].confidence)
    || (cards[a].id - cards[b].id)

  const archive = db.prepare("UPDATE facts SET status='cold', op='UPDATE', superseded_by=? WHERE id=? AND status='active' AND superseded_by IS NULL")
  const moveEv = db.prepare(`
    INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time)
    SELECT ?, session_id, start_seq, end_seq, time FROM fact_evidence WHERE fact_id=?`)
  const dropFts = db.prepare('DELETE FROM facts_fts WHERE rowid=?')
  const evOf = db.prepare('SELECT COUNT(*) c FROM fact_evidence WHERE fact_id=?')

  try {
    withTxn(db, () => {
      for (const g of groups) {
        const idx = [...g].sort(byPriority)
        const keep = cards[idx[0]]
        for (const i of idx.slice(1)) {
          const c = cards[i]
          const ch = archive.run(keep.id, c.id)
          if (!ch.changes) continue                        // 已被别的轮次归档（守卫命中）
          result.archived++
          result.evidenceMerged += Number(evOf.get(c.id).c)  // 迁移条数（OR IGNORE 后可能少于它）
          moveEv.run(keep.id, c.id)
          dropFts.run(c.id)
          corpusDelta(db, c.id, c.content + ' ' + c.keywords, -1)   // 出 BM25 语料（规模层）
        }
      }
    })
  } catch (e) {
    result.error = String(e?.message || e)
    result.after = Number(db.prepare("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL AND predicate=?").get(predicate).c)
    result.ms = nowMs() - t0
    return result
  }
  refreshCorpusSig(db)                 // 活库签名变了：读侧据此选择增量/全量
  sys.markCardsDirty?.()                // 池/BM25 快照/缓存全失效 ⇒ 懒重建（span_anchor 未变，不重扫）
  result.after = Number(db.prepare("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL AND predicate=?").get(predicate).c)
  result.ms = nowMs() - t0
  return result
}


/** ⑦ 通用度偏置 b_j（v5.2 双向中心化）—— 见 db.js 的 score_bias 表注释。
 *
 *  伪查询集 = 每个 span 的**整段原话**向量（span_anchor 的 seq=0）。
 *  ⚠ 这是零成本的：整段原话向量在 _ensureAnchors 里已经算过并存表了，直接复用，
 *    不需要重新嵌入、不需要任何模型调用、不需要额外的向量存储。
 *  ⚠ 留一法：算某张卡 / 某个事件的 b_j 时，**排除它自己所属 span 的那条原话**。
 *    否则"这张卡命中产生它的那句话"会被计进它的通用度 ⇒ 查询到来时反而罚掉正确卡。
 *
 *  成本：S 视图 spans×m 次余弦、E 视图 spans×spans×窗口数 次余弦。
 *  大语料下按等步长抽样把伪查询集压到 BIAS_MAX_Q（确定性抽样，不引入随机性）。
 */
export const BIAS_MAX_Q = 512

export async function jobBias(sys) {
  sys._ensurePool?.()
  const pool = sys._pool, ap = sys._anchorPool
  if (!pool || !pool.n || !ap?.spans) return { processed: 0, skipped: 'pool unavailable' }
  const t0 = nowMs()

  /* 这两段循环搬到 src/bias-fast.js（定义式仍留在那边，既作兜底也作对照组）。
   * 搬的理由是量出来的，不是想重构：折叠前整轮 8.7 秒、单次最长被占 1.5~1.8 秒；
   * 折叠＋wasm f32x4 之后 539 毫秒、最长 28 毫秒；模长不为 1／内核缺失／DIM 非 4 倍数时它自己退回定义式
   * （4.1 秒、单块 205 毫秒）。等价性判据在 bin/verify-bias-fast.mjs：逐格偏差 S 2.3e-7／E 1.0e-8、
   * 名次位移 0、装桩内核必须转红。 */
  const R = await biasReductions(sys, { DIM, BIAS_MAX_Q })
  if (R.empty) return { processed: 0, skipped: R.note }
  const sumS = R.sumS, cntS = R.cntS, sumE = R.sumE, cntE = R.cntE
  /* ── A 视图（词面 BM25）也要中心化（v6.0）──
   * 理由与实测见 recall.js 的 computeLexBias：A 通道原先只有 IDF 与长度归一，没有"这张卡
   * 对任何问题都便宜地匹配"这一项。补原话卡之后 turn 级 R@1 90.9→73.6（邻近轮次顶进头名）
   * 就是它的账单。量具直接复用 channelBM25，不另写一遍词面数学。
   * 它不读 score_bias ⇒ 挪到写库之前算，三段合成一次落盘（stageBiasRows）。 */
  const { computeLexBias } = await import('./recall.js')
  const bA = computeLexBias(sys, {})
  const rows = []
  for (let i = 0; i < pool.n; i++) if (cntS[i] > 0) rows.push(['S', String(pool.ids[i]), sumS[i] / cntS[i], cntS[i]])
  for (let j = 0; j < ap.spans; j++) if (cntE[j] > 0) rows.push(['E', ap.keys[j], sumE[j] / cntE[j], cntE[j]])
  for (const [id, b] of bA) rows.push(['A', String(id), b, bA.nQ || 0])
  /* 写库的三代形状（每一代都是被上一代的读数逼出来的）：
   *   ① 原样：一万条 INSERT 每条一个事务 ⇒ 实测 6725 条语句 14.8 s，全是 fsync，且中途崩会留下半张表；
   *   ② 上一版：包成一个大事务 ⇒ fsync 省了，但变成**一整块 1.5~1.9 秒**不让出；
   *   ③ 现在：分块灌进暂存表（每 500 行一事务、块与块之间让出宏任务），最后一次短事务整体换进
   *      score_bias ⇒ 读侧任何时刻看到的都是"完整的一张表"（旧的或新的），既没有中间态也不是一个大块。 */
  const staged = await stageBiasRows(sys, rows)
  sys.markBiasDirty?.()   // 偏置随表变 ⇒ 内存池里的 _biasS/_biasE 必须重建（数据池不变，不扫描）
  const nSeen = bA.size
  const bS = [...sumS].map((s, i) => (cntS[i] ? s / cntS[i] : NaN)).filter(Number.isFinite).sort((a, b) => a - b)
  return {
    processed: pool.n + ap.spans,
    staged: staged.rows + ' 行/' + staged.batches + ' 批',
    ms: nowMs() - t0,
    pseudoQ: R.pseudoQ,
    aView: { docs: nSeen, nQ: bA.nQ || 0 },
    biasSpread: bS.length ? { min: +bS[0].toFixed(3), median: +bS[bS.length >> 1].toFixed(3), max: +bS[bS.length - 1].toFixed(3) } : null,
  }
}

/** ⑥ 漂移哨兵：每轮 Curator 实测一次"似是而非证据"的 z 上界（目标剔除探针），
 *  写进 meta probe_max_z；在线召回取 max(理论门槛 Φ⁻¹(1-α/m), 实测上界)。
 *  这是给"零分布近似正态"这条尾部建模假设上的经验保险 —— 假设错了也不至于漂。
 *  动态 import recall.js：recall 静态依赖本模块的 effectiveStrength，静态互引会成环。 */
export async function jobProbe(sys) {
  sys._ensurePool?.()
  const { probeDrift } = await import('./recall.js')
  /* ⚠ 原先这里传 { n: 6 }（省算力），但那把保证强度从承诺的 5% 变成 1/(6+1) = 14%，
   * 更糟的是**与评测台的 n 不一致** ⇒ meta 里的 ρ* 取决于"谁最后跑过" ——
   * 哨兵本身成了一个漂移源。哨兵的样本量只能由承诺的误注入率决定，不能由调用方预算决定。 */
  const z = probeDrift(sys)
  return { processed: z?.n ?? 0, probeMaxZ: z }
}

/** 读路径用的惰性强度查询（供 recall.js 与报告）；只看现行版本（版本链头） */
export function topFacts(sys, limit = 20) {
  const now = nowMs()
  return sys.db.prepare("SELECT * FROM facts WHERE status='active' AND superseded_by IS NULL ORDER BY strength DESC LIMIT ?")
    .all(limit)
    .map((f) => ({ ...f, effective: effectiveStrength(f, now) }))
    .sort((a, b) => b.effective - a.effective)
}

/** Memory Judge v1：一次性修复存量 said 卡。
 *  - 多出处的卡：按每一条完整证据原话拆成独立卡（不再把不同原话并成一张）；
 *  - 单一出处且卡文不是该原话前缀的卡：改写为完整原话；
 *  - 默认 dryRun，不写库；apply 时同步 facts_fts 与 BM25 corpus 统计。
 * 不自动运行；由维护命令在快照上先 dryRun，再由人决定是否写活库。 */
export async function jobRepairSaid(sys, { dryRun = true, limit = 5000 } = {}) {
  const db = sys.db
  const t0 = nowMs()
  const norm = (s) => String(s || '').replace(/\s+/g, '').replace(/…/g, '').replace(/\.\.\./g, '')
  const stripSaid = (s) => {
    const m = String(s || '').match(/^原话[：:]\s*「([\s\S]*)」$/)
    return m ? m[1] : String(s || '')
  }
  const span = new Map()
  for (const r of db.prepare('SELECT session_id,start_seq,user_head FROM spans').all())
    span.set(r.session_id + ':' + r.start_seq, String(r.user_head || ''))
  const ev = new Map()
  for (const r of db.prepare('SELECT fact_id,session_id,start_seq,end_seq,time FROM fact_evidence ORDER BY rowid').all()) {
    const id = Number(r.fact_id)
    if (!ev.has(id)) ev.set(id, [])
    ev.get(id).push({ session_id: String(r.session_id), start_seq: Number(r.start_seq), end_seq: Number(r.end_seq), time: r.time })
  }
  const rows = db.prepare("SELECT * FROM facts WHERE predicate='said' AND status='active' AND superseded_by IS NULL LIMIT ?").all(limit)
  const plan = { splits: [], rewrites: [], badProvRows: 0, beforeActive: rows.length }
  const scan = []
  for (const f of rows) {
    const keys = ev.get(Number(f.id)) || []
    const fulls = keys.map((e) => span.get(e.session_id + ':' + e.start_seq)).filter(Boolean)
    const groups = new Map()
    for (const full of fulls) {
      const k = norm(full)
      if (!groups.has(k)) groups.set(k, { full, evidence: [] })
    }
    for (const e of keys) {
      const full = span.get(e.session_id + ':' + e.start_seq)
      if (full && groups.has(norm(full))) groups.get(norm(full)).evidence.push(e)
    }
    const unique = [...groups.values()]
    const text = norm(stripSaid(f.content))
    plan.badProvRows += fulls.filter((full) => !norm(full).startsWith(text)).length
    if (unique.length > 1) {
      plan.splits.push({ id: Number(f.id), variants: unique.length, groups: unique })
      scan.push(f)
    } else if (unique.length === 1 && !norm(unique[0].full).startsWith(text)) {
      plan.rewrites.push({ id: Number(f.id), full: unique[0].full })
      plan.badProvRows++
      scan.push(f)
    }
    if (scan.length % 200 === 0) await yieldEventLoop()
  }
  plan.ms = nowMs() - t0
  plan.dryRun = !!dryRun
  plan.afterActive = plan.beforeActive
  if (dryRun || (!plan.splits.length && !plan.rewrites.length)) return plan

  const insFact = db.prepare(`INSERT INTO facts(scope,subject,predicate,object,content,keywords,kind,confidence,strength,last_touch,op,event_time,ingest_time,status,session_id,start_seq,end_seq)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`)
  const insEv = db.prepare('INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time) VALUES (?,?,?,?,?)')
  const make = (f, full, evidence) => {
    const content = `原话：「${full}」`
    const info = insFact.run(f.scope, f.subject, f.predicate, full, content, f.keywords, f.kind, f.confidence, f.strength, f.last_touch, 'REPAIR', f.event_time, f.ingest_time, 'active', f.session_id, f.start_seq, f.end_seq)
    const id = Number(info.lastInsertRowid)
    for (const e of evidence) insEv.run(id, e.session_id, e.start_seq, e.end_seq, e.time)
    syncFactFts(db, id, content, f.keywords || '')
    corpusDelta(db, id, content + ' ' + (f.keywords || ''), 1)
    plan.badProvRows += 0
    return id
  }
  withTxn(db, () => {
    for (const s of plan.splits) {
      const f = db.prepare('SELECT * FROM facts WHERE id=?').get(s.id)
      if (!f) continue
      const newIds = []
      for (const g of s.groups) newIds.push(make(f, g.full, g.evidence))
      db.prepare("UPDATE facts SET status='cold', op='REPAIR' WHERE id=?").run(s.id)
      db.prepare('DELETE FROM facts_fts WHERE rowid=?').run(s.id)
      corpusDelta(db, s.id, String(f.content || '') + ' ' + String(f.keywords || ''), -1)
      s.newIds = newIds
    }
    for (const r of plan.rewrites) {
      const f = db.prepare('SELECT * FROM facts WHERE id=?').get(r.id)
      if (!f) continue
      const content = `原话：「${r.full}」`
      corpusDelta(db, r.id, String(f.content || '') + ' ' + String(f.keywords || ''), -1)
      db.prepare("UPDATE facts SET object=?, content=?, op='REPAIR' WHERE id=?").run(r.full, content, r.id)
      syncFactFts(db, r.id, content, f.keywords || '')
      corpusDelta(db, r.id, content + ' ' + String(f.keywords || ''), 1)
      r.newContent = content
    }
    refreshCorpusSig(db)
  })
  sys.markCardsDirty?.()
  plan.afterActive = Number(db.prepare("SELECT COUNT(*) c FROM facts WHERE predicate='said' AND status='active' AND superseded_by IS NULL").get().c)
  plan.ms = nowMs() - t0
  return plan
}
