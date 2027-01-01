// recall.js —— R 读路径：**两级检索（事件识别 → 卡选择）** → 多通道 z 空间分数级融合
//             → 显著性判定 → 分节注入。
// 铁律#2：在线路径零 LLM、零重计算。LLM 精排只留接口（rerank 钩子），默认关闭。
//
// ── v5.1 成绩：综合分 0.9892（G1 0.907/1.0/0.946｜G2 1.0/1.0/MRR 1.0｜T1 1.0｜A1 1.0 零误注入）
//   本轮改了四处，每一处都是"原先的做法在原理上就不成立"，不是调参：
//   ① 事件锚点改**按事件存 + 多尺度窗口**（表示侧）—— 见 buildSpanAnchorVecs；
//   ② 零分布**取消单侧截尾**（统计侧）—— σ̂ 原被系统性压低到真值的 0.807，见 CALIB_TRIM；
//   ③ **移除 Rocchio**（架构侧）—— 伪相关反馈让分数自我实现，见 channelVec；
//   ④ ρ* 改**单标量**（决策侧）—— 校正因子的量纲必须等于被检验统计量 T 的量纲，见 readProbeRho。
//
// ── v4 要解决的根本问题：漂移 ────────────────────────────────────────────
// v3 的每一道门限都是**绝对门限**（余弦 ≥0.42、融合分 ≥0.011、BM25 min-max）。
// 绝对门限必然漂移：
//   · 语料变大 → "偶然高分"变多 → 同样的阈值越来越松 → 误注入率随规模单调上升；
//   · 换嵌入模型 / 换领域 → 分数整体平移 → 阈值立刻失真；
//   · 靠网格调参重新拟合？那是把漂移打包成一次性的过拟合，下次还得再调。
// v4 把"阈值"这件事从**参数**变成**测量**：
//
//   ① 在线蒙特卡洛自校准（零漂移基座）
//      每次查询当场抽样 N0 张随机卡，拟合**本查询·本语料·本模型**的零分布 (μ,σ)。
//      一切分数换算成 z = (s-μ)/σ。语料/模型/领域怎么变，(μ,σ) 就跟着变，z 不变。
//
//   ② 显著性门限由"误注入率"反解，而不是拍脑袋
//      语料 m 张卡，要求"若本查询在库内无答案，误注入概率 ≤ α"。
//      这正是 m 次独立抽样下的极值问题：门槛 z* = Φ⁻¹(1 - α/m)（Bonferroni）。
//      m 增大 → 门槛按 √(2 ln m) 自动抬高 → **误注入率恒定，与规模无关**。
//
//   ③ 取消 RRF 排名投票，改 z 空间分数级融合（保强度）
//      投票只数"命中了几个通道"，抹掉证据强度差，产生"双票压单票"
//      （A+B 两张中等匹配压过原话锚点 0.94 的逐字命中）—— 这是 v3 反复打补丁的根因。
//
//   ④ 路由权重由数据测出：w_c ∝ 结构先验 W_c × 本次查询该通道的最强 z⁺。
//
//   ⑤ 漂移哨兵：Curator 用"目标剔除探针"实测似是而非证据的 z 上界（meta probe_max_z），
//      在线取 max(理论门槛, 实测上界) —— 给②的尾部建模假设上一道经验保险。
//
//   ⑥ 两级检索（v5）：先识别**事件**，再在事件内选**卡**。
//      异质证据不可相加 —— E（原话锚点）回答"是不是在提起这件事"，S/A 回答"卡的内容
//      贴不贴"。加权相加会让"语义最像的卡"压过"确实是那件事的卡"（实测 rank1 0.704，
//      而事件级 argmax 有 0.944）。哪一级主导由两级实测判别力之比决定（见 recallCore）。
//
//   ⑦ 事件才是检索与判定的原子单元（v5.1）：既然结论落在事件上，锚点就该**按事件存**、
//      按**多尺度窗口**表示。原因：单向量把整段原话压成一个点，用户只引用其中一段时，
//      那段的语义被其余内容稀释（语义稀释 —— 只发生在锚点视图，卡内容是短断言没得稀释）。
//      实测 G2 片段查询的事件识别准确率 0.600 → 0.971。见 buildSpanAnchorVecs。
//
// 检索面（词面 + 两个语义视图 + 关联扩展）：
//   A = 词面（two-pass Okapi BM25：BM25+ 非负 IDF、tf 饱和 k1=1.2、长度归一化 b=0.75）
//   S = 语义视图·内容（bge 查询向量 × 卡内容向量，含自适应 Rocchio 伪相关反馈）
//   E = 语义视图·原话锚点（episodic：查询 × 卡的来源原话向量 —— 逐字级"你当时说过"）
//   （Q = 生成式提问视图，v7.0 已删：它的生产者要一个生成式模型。删读者与留空壳不等价，见 VIEWS 注释）
//   C = 关联（本地图扩散，HippoRAG 2 的 PPR 思想，跳数≤2、节点≤300；二阶间接证据）
//
//   S/E 是**同一份记忆的两个表示视图**，不是两条独立证据：融合时按实测相关 ρ 去重复
//   计数（max + (1-ρ)·其余），避免"多视图累加"退化成"多票压单票"。
//   Q 的意义（v4.1，v7.0 已删该视图）：卡是断言式（"用户偏好 X"），查询是提问式（"我以前说过喜欢什么？"），
//   同一嵌入空间下余弦被措辞距离系统性压低（实测目标卡内容 cos≈0.46 而锚点 cos≈0.79）。
//   Q 把这层差距在**索引侧**消掉 —— 修的是表示，不是融合。
import { terms, termFreq, estTokens, clip, nowMs, BM25_CORPUS_SQL, qMatchTokens } from './db.js'
import { embedText, cosine, cosinesAt, decodeBlob, DIM } from './embed.js'
import { effectiveStrength, SIM_UPDATE } from './curator.js'
import { isReadOnly, withTxn } from './txn.js'

function stmt(sys, key, sql) {
  if (sys._stmtDb !== sys.db) { sys._stmtDb = sys.db; sys._stmts = new Map() }
  let s = sys._stmts.get(key)
  if (!s) { s = sys.db.prepare(sql); sys._stmts.set(key, s) }
  return s
}

const BM25_K1 = 1.2                            // tf 饱和参数（经典值）
const BM25_B = 0.75                            // 文档长度归一化强度（经典值）
// （Rocchio 相关常量已于 v5.1 移除 —— 见 channelVec 的注释：伪相关反馈会让分数自我实现，
//   与"零分布必须与被测查询同源"这条铁律冲突。弱信号应在索引侧补视图，不在查询侧凑。）

/* 融合权重（结构性先验，不是拟合值）：
 *   A 词面 0.9 / S 语义 1.0 / E 原话 1.1（原话级证据最硬，略高）/ C 关联 0.5（二阶间接）
 * 最终权重 = 先验 × 本次查询该通道实测判别力（见 routeWeights），两者缺一不可。
 * v7.0：Q（生成式提问视图）随其生产者一并删除 —— 它需要一个生成式模型给每张卡写"用户会怎么问"。 */
const W = { A: 0.9, S: 1.0, E: 1.1, C: 0.5 }

/* ── LOCAL PATCH (2026-11-25): Q 通道 —— 生成式提问视图（doc2query / HyDE 式索引）──
 * 这一段与 v7.0 删掉的“Q 语义视图”不是同一条路径：旧 Q 需要给每张卡存一个嵌入，
 * 读侧还要参与 S/E 的零分布与相关性去重；本 Q 是**词面通道**，索引侧只存
 * “这张卡能回答的问题”，读侧走 FTS5（qtok 已按 qMatchTokens() 预分词）。
 * 目的：桥接“抽象卡”和“用户口语提问”之间为零的词面重叠；episode 卡不在生成对象内。
 * 保护：Q 只参与排序（进 fused），**不参与 passDirect/abstain** —— 它不能单独让系统开口。
 * 开关：MEMORY2_QVIEW=0 关闭；MEMORY2_Q_WEIGHT 默认 1.2。
 * Q_SCALE 把 BM25 证据压到与 A/S/E 融合分同一量级（实测基线 top1 约 0.2~0.4）。 */
const QVIEW_ON = !(typeof process !== 'undefined' && process.env?.MEMORY2_QVIEW === '0')
const Q_WEIGHT = (() => {
  const n = Number((typeof process !== 'undefined' && process.env?.MEMORY2_Q_WEIGHT) || '')
  return Number.isFinite(n) && n > 0 ? n : 1.2
})()
const Q_SCALE = 0.5
const Q_TOP_N = 20

/* ── LOCAL PATCH (2026-11-25): RQ 通道 —— 真实问法索引（B 路线，零模型）──────────
 * 与 Q 通道（LLM 生成的问法）**同构但数据源不同**：索引侧是用户当年真说过的整句，
 * 建在 fact_realqueries / fact_realqueries_fts(qtok, fact_id)。
 * 分词口径与读侧 qMatchTokens() 同源（db.js 的 terms() bigram + Q_STOP 过滤），
 * 但**不**走 qIndexText() —— 后者只取「」内的短语，是为 LLM 的包装模板设计的；
 * 真实问法本身是人话，没有包装模板，直接索引全部 qMatchTokens。
 * 默认开（MEMORY2_REALQ=0 关闭）；与 LLM 版可分别测：MEMORY2_QVIEW=0 只留真实问法。
 * 同 Q 的纪律：只参与排序（进 fused），**不参与 passDirect/abstain** —— 不能单独让系统开口。
 * 表不存在/为空时静默降级（catch → unavailable），绝不阻断一回合。 */
const REALQ_ON = !(typeof process !== 'undefined' && process.env?.MEMORY2_REALQ === '0')
const RQ_WEIGHT = (() => {
  const n = Number((typeof process !== 'undefined' && process.env?.MEMORY2_RQ_WEIGHT) || '')
  return Number.isFinite(n) && n > 0 ? n : 1.2
})()
const RQ_SCALE = 0.5
const RQ_TOP_N = 20

/* ── LOCAL PATCH (2026-11-25): A 路线 —— 语料全局共现（NPMI）查询扩展 ──────────
 * 与 m4 Rocchio 的区别（这是本补丁存在的理由）：Rocchio 的扩展词来自**首轮检索结果**
 * （伪相关反馈）—— 首轮一个相关的都没召回来时，反馈集里没有信息，扩展就退化成噪声，
 * 这正是 2026-11-24 那次 m4 失效的机制。这里用的是**整个会话语料**的共现统计
 * （term_assoc 表，由离线构建脚本生成），
 * 与"本轮召回了什么"无关：装依赖↔npm/pnpm 这类**词面桥接**是语料里可数的关联，
 * 不需要语言模型生成。零模型调用。
 *
 * 统计口径（全部实测，见 build 脚本头注释）：
 *   文档单元 = 单条 message body（82,245 篇 → 去样板/去重后 51,125 篇）
 *   词表 = df∈[10, 0.25N] 且属于 facts 词表（扩展词必须能在 A 通道里撞到卡），
 *          且 facts df ≥ 3（只命中 1~2 张卡的词是"单卡指针"，是噪声不是桥）
 *   NPMI = log(p(x,y)/(p(x)p(y))) / -log(p(x,y))，p 用文档频率；cooc ≥ 8，NPMI ≥ 0.05
 *   每词保留 top-15，另按「同一化合物相邻切片」闸剔除同义反复的扩词
 *          （依赖 → 赖的/赖和 这类：它在目标索引里命中的还是同一批卡）
 *
 * 开关：MEMORY2_PMIX=0 关闭（默认开）；MEMORY2_PMIX_W 扩展词权重（默认 0.4）；
 *       MEMORY2_PMIX_N 每个查询词最多扩几个（默认 4，上限 10）。
 * 表不存在 / 读取失败 ⇒ 静默退化回原路径（绝不阻断一回合）。 */
const PMIX_ON = !(typeof process !== 'undefined' && process.env?.MEMORY2_PMIX === '0')
const PMIX_W = (() => {
  const n = Number((typeof process !== 'undefined' && process.env?.MEMORY2_PMIX_W) || '')
  return Number.isFinite(n) && n > 0 ? n : 0.4
})()
const PMIX_N = (() => {
  const n = Number((typeof process !== 'undefined' && process.env?.MEMORY2_PMIX_N) || '')
  return Number.isFinite(n) && n > 0 ? Math.min(10, Math.floor(n)) : 4
})()
const PMIX_MIN_NPMI = 0.05
const PMIX_MAX_SRC = 12          // 最多对多少个查询词做扩展（与 A 通道取词预算同量级）

/** 查询词的语料级关联词（term_assoc 查表）。返回 Map<assoc, weight> 或 null。
 *  只取 A 通道用得上的词：长度≥2、不在停用表、facts 侧 df>0 且 df/N≤0.5（与
 *  channelToken 的 kept 判据同源 —— 索引侧不可能匹配的词不进查询侧）。 */
function pmixExpand(sys, qTerms, stat) {
  if (!PMIX_ON) return null
  const N = stat.N
  if (!N) return null
  try {
    if (!sys._pmixState) {
      const has = sys.db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='term_assoc'").get()
      if (has) {
        /* 词表侧（term_assoc 里当源的词，约 6.8k 行）一次读进内存：
         * 查询分词会产出大量跨词边界假双字（你自/是我/这种/了本），它们**不该占扩词预算** ——
         * 实测第一版把 12 个源词名额全给了这些词，真查询词（依赖/训练/端口）连一个都没轮到。
         * 判据：只有当源词本身是语料统计里出现过的词时才扩（它才可能有稳定的关联词）。 */
        const srcVocab = new Set()
        for (const r of sys.db.prepare('SELECT DISTINCT term FROM term_assoc').iterate()) srcVocab.add(r.term)
        sys._pmixState = srcVocab.size
          ? { srcVocab, stmt: sys.db.prepare('SELECT assoc, npmi FROM term_assoc WHERE term=? ORDER BY npmi DESC LIMIT ?') }
          : { off: true }
      } else sys._pmixState = { off: true }
    }
    const st = sys._pmixState
    if (st.off) return null
    const src = [...qTerms]
      .filter((t) => t.length >= 2 && !TOKEN_STOP.has(t) && (stat.df.get(t) || 0) > 0 && st.srcVocab.has(t))
      .sort((a, b) => (stat.df.get(a) || 0) - (stat.df.get(b) || 0))   // 高区分度优先
      .slice(0, PMIX_MAX_SRC)
    const w = new Map()
    const detail = []
    for (const t of src) {
      let rows
      try { rows = st.stmt.all(t, PMIX_N * 2) } catch { continue }
      let taken = 0
      for (const r of rows) {
        if (taken >= PMIX_N) break
        const a = String(r.assoc)
        if (a.length < 2 || qTerms.has(a) || TOKEN_STOP.has(a) || w.has(a)) continue
        const d = stat.df.get(a) || 0
        if (!d || d / N > 0.5) continue
        if (!(Number(r.npmi) >= PMIX_MIN_NPMI)) continue
        w.set(a, PMIX_W)
        taken++
        if (detail.length < 20) detail.push(t + '>' + a)
      }
    }
    if (!w.size) return null
    return { terms: w, detail }
  } catch { return null }
}

/* ── LOCAL PATCH (2026-11-23): 检索修复第一期 m1 —— 检索池按 kind 过滤与加权 ──
 * 依据（2026-11-23 快照库 <snapshot> 实测，10 个改写问题，见 eval-result.json）：
 *   · 基线 recall@5 = 0/10；top-12 里 episode 原话卡占 115/120（96%），其中**非目标** said 卡
 *     114/120 —— episode 原话是整段口语，与任何提问共享大量廉价双字（hubness），把真目标挤出榜单；
 *   · policy 卡是规则（"禁止修改 main"这类），在向量空间跟什么都像（10 个不同问题的 top-3
 *     反复是同一撮通用模板卡 #41/#43/#44）⇒ 整类退出相似度竞争（见 channelPolicy）。
 * 权重乘在**融合分**上（跨 kind 重排；同 kind 内相对序不变）。可用环境变量覆盖，未设置用默认：
 *   MEMORY2_W_EPISODE / MEMORY2_W_ENVIRONMENT / MEMORY2_W_PROJECT / MEMORY2_W_RSI / MEMORY2_W_PREFERENCE */
const KIND_WEIGHT_DEFAULT = { episode: 0.3, environment: 1.5, project: 1.5, rsi: 1.5, preference: 1.0 }
const KIND_WEIGHT = (() => {
  const env = (typeof process !== 'undefined' && process.env) || {}
  const num = (v, d) => { const n = Number(v); return Number.isFinite(n) && n > 0 ? n : d }
  return {
    episode: num(env.MEMORY2_W_EPISODE, KIND_WEIGHT_DEFAULT.episode),
    environment: num(env.MEMORY2_W_ENVIRONMENT, KIND_WEIGHT_DEFAULT.environment),
    project: num(env.MEMORY2_W_PROJECT, KIND_WEIGHT_DEFAULT.project),
    rsi: num(env.MEMORY2_W_RSI, KIND_WEIGHT_DEFAULT.rsi),
    preference: num(env.MEMORY2_W_PREFERENCE, KIND_WEIGHT_DEFAULT.preference),
  }
})()

/* ── LOCAL PATCH (2026-11-23): m4 Rocchio 伪相关反馈查询改写（治「改写泛化失败」）──
 * 历史账（改前必读）：v5.1 以「伪相关反馈让分数自我实现、与零分布同源铁律冲突」移除了
 * 自适应 Rocchio（见 channelVec 上方 v5.1 注释）。本轮重开不是翻案，是换了依据并加三道闸。
 * 实测依据（2026-11-24 快照库 <snapshot>，10 个改写问题，探针 veccexp-variants.mjs /
 * rocchio-probe-design.mjs 可复算）：
 *   · 基线 recall@5 = 2/10；8 题与目标卡 token 交集为空；目标卡纯余弦 rank 103~3421；
 *   · 向量质心扩展（top-30 邻居相似度加权质心以 0.5 权重并入查询向量，含「质心−全局均值」
 *     话题位移变体）实测目标 S 排名 better=2/worse=8、无一进 top-5 —— 目标卡与查询的缺口
 *     是**词面**的（目标卡含 609mb/gpu/1388/不相干/重启 等查询没有的稀有词），bge-m3 空间里
 *     方向本身分不开；
 *   · 词面扩词（反馈集区分词）实测 Q4 目标 A 通道分 0→14.75（扩出「内存」）、S rank 103→24，
 *     Q2 扩出「重启」（目标卡即「重启服务」）。
 * 三道闸（防 v5.1 指出的「分数自我实现」）：
 *   ① 扩展词必须出现在 ≥ROCCHIO_FB_DF_MIN 张反馈卡里（单卡噪声不成词）；
 *   ② 扩展词在 A 通道里只值 ROCCHIO_TERM_W=0.4× 权重；
 *   ③ 第二轮证据整体乘 ROCCHIO_BETA=0.75，且用**自己的零分布**（null2_/thr2）归一 ——
 *     两轮各自与同源零分布比，融合发生在「显著性门槛的倍数」这个量纲上，不混原始分。
 * 开关：MEMORY2_ROCCIO=0 或 MEMORY2_VECEXP=0 关闭（保持原路径）；默认开。 */
const ROCCHIO_FB_K = 30          // 反馈集大小：S 通道 top-30
const ROCCHIO_TERM_N = 10        // 扩展词个数
const ROCCHIO_TERM_W = 0.4       // 扩展词在 A 通道里的权重
const ROCCHIO_BETA = 0.75        // 第二轮证据的融合权重（α=1 原始 + β 扩展）
const ROCCHIO_FB_DF_MIN = 2      // 闸①：扩展词至少出现在几张反馈卡里
const ROCCHIO_MIN_TERMS = 3      // 扩展词少于这个数 ⇒ 不改写（保持原路径）
const ROCCHIO_A2_MAXTOK = 24     // 第二轮 A 通道 token 预算（原查询 + 扩展词共存，不被 df 序挤掉）
const ROCCHIO_ON = (() => {
  const env = (typeof process !== 'undefined' && process.env) || {}
  /* LOCAL PATCH (2026-11-25): 默认关闭（opt-in）。依据 u2 实测：recall@5 相对基线 0 增益、
   * p50 +158ms（47→158ms），向量质心 5 变体更好 2/8 更差。按"通道正交、无收益即删"原则
   * 改为默认关。开启：MEMORY2_ROCCIO=1（MEMORY2_VECEXP=0 仍可强制关闭）。 */
  return env.MEMORY2_ROCCIO === '1' && env.MEMORY2_VECEXP !== '0'
})()
/* 扩展词排除表：中文高频衔接词（channelToken 的 STOP 之外）+ 英文虚词。
 * 只作用于**扩词**这一步，不进 A 通道的查询分词（那套 STOP 是为查询设计的）。 */
const ROCCHIO_EXP_STOP = new Set(['另外', '不是', '一点', '有些', '这么', '那么', '时候', '事情', '意思', '一直', '一个', '感觉', '知道',
  'and', 'you', 'it', 'the', 'is', 'are', 'was', 'were', 'for', 'with', 'this', 'that', 'not', 'but', 'can', 'will',
  'have', 'has', 'had', 'did', 'does', 'do', 'of', 'to', 'in', 'on', 'at', 'by', 'an', 'as', 'or', 'if', 'we',
  'me', 'my', 'he', 'she', 'they', 'them', 'his', 'her', 'its', 'be', 'been'])

/* 语义视图表：同一个嵌入空间里的两个**文档视图**（内容 / 来源原话）。
 * 两者的分数是相关证据，不是独立证据 —— 相关性由本查询抽样实测（见 calibrate.rho），
 * 融合时按 max + (1-ρ)·其余 合并，避免"多视图累加"变回"多票压单票"。
 * ⚠ v7.0 量到一条反直觉的数：**空视图不是中性的**。库里没有 fact_query 行时，
 *   把 Q 留在视图表里（池 n=0）比把 Q 整个删掉更差 —— 同一份零 LLM 库、同一批题：
 *   留空壳 甲 turn R@1 98.1／G1 97.1／开口 99.8／丁 0%；删掉读者 99.2／98.8／100%／0.5%。
 *   因为零分布拟合拿到 0 个样本时那一路的阈值/ρ 会退化成拖分项。
 *   ⇒ 规矩：**删生产者必须同时删读者**，不许留"反正它是空的"的第三种状态。 */
const VIEWS = ['S', 'E']
const VIEW_POOL = { S: '_pool', E: '_anchorPool' }
const VIEW_WHY = { S: '语义相似', E: '原话锚点' }
const VIEW_SD = { S: 1e-3, E: 1e-3 }

/* z 饱和上限：证据超过 Z_CAP 个标准差后一律视为"同等确凿"，不再互相区分。
 * 这不是调参 —— ① 10σ 对应 p≈7.6e-23，远超任何需要的显著性，再大的数值没有决策含义；
 * ② σ 由有限样本估出，样本极少时 σ̂→0、z→∞，若无上限，单通道会独裁融合。 */
const Z_CAP = 10
/* 逐字孪生折叠：只作用在**注入文本**上，不作用在候选池（配对读数：README v6.4 节）。
 * 必须是**模块级**常量 —— 第一版声明在 recallCore 里，而 buildInjection 是另一个函数 ⇒ 整条注入路径 ReferenceError，
 * 但 `node --check` 全绿（语法检查看不见作用域）。教训：改完源码要跑一支真走到该路径的最小冒烟。 */
const DEDUP_VERBATIM_TWIN = true   // 注入层折叠：19 格轴逐格相同（证明零代价），代价是省掉 8% 的重复行

/* 零分布尾部可信所需的最小样本量（t 分布自由度 ν = k-1 ≥ 7）。
 * ν < 7 时 t 的尾部极重（ν=1 即柯西，一阶矩都不存在），Cornish-Fisher 外推失真，
 * 此时"这个分数在零分布下有多极端"是**测不出来**的 —— 该通道不得单独支撑注入。
 * 这是统计惯例（如同"n≥30 才用正态近似"），不是拟合出来的参数。 */
const K_MIN = 8

export const INJECT_BUDGET = 500        // tokens/步（与 v0.1 对齐）
export const SESSION_BUDGET = 2500      // tokens/会话上限

/**
 * 召回主入口（异步）：查询向量在线计算后进入同步核心。
 */
/* ── LOCAL PATCH (2026-11-23): m4 Rocchio 扩展词提取 ──
 * 反馈卡 content+keywords 的区分词：打分 = Σ_反馈卡 tf(t)×idf(t)（idf 用现有 corpus_df，
 * 与 channelToken 的 qidf 同式）。排除：查询已有词、ROCCHIO_EXP_STOP、df=0（匹配不到任何卡）、
 * df/N>0.5（虚词/高频模板词，与 channelBM25 的 kept 判据同源）、单字。
 * 闸①：反馈集内 df ≥ ROCCHIO_DF_MIN —— 单卡噪声（跨字边界双字「障瓶/颈记」这类）不成词。 */
function rocchioExpandTerms(fbHits, qTerms, stat) {
  const N = stat.N
  if (!N || !fbHits?.length) return []
  const tfSum = new Map(), fbDf = new Map()
  for (const h of fbHits) {
    const tf = termFreq(String(h.fact?.content || '') + ' ' + (h.fact?.keywords || ''))
    const seen = new Set()
    for (const [t, f] of tf) {
      if (t.length < 2 || qTerms.has(t) || ROCCHIO_EXP_STOP.has(t) || TOKEN_STOP.has(t)) continue
      const d = stat.df.get(t) || 0
      if (d === 0 || d / N > 0.5) continue
      tfSum.set(t, (tfSum.get(t) || 0) + f)
      if (!seen.has(t)) { seen.add(t); fbDf.set(t, (fbDf.get(t) || 0) + 1) }
    }
  }
  const idf = (t) => { const d = stat.df.get(t) || 0; return Math.log(1 + (N - d + 0.5) / (d + 0.5)) }
  const out = []
  for (const [t, s] of tfSum) {
    if ((fbDf.get(t) || 0) < ROCCHIO_FB_DF_MIN) continue
    out.push({ t, s: s * idf(t) })
  }
  out.sort((a, b) => b.s - a.s)
  return out.slice(0, ROCCHIO_TERM_N).map((x) => x.t)
}

export async function recall(sys, query, { topK = 12, sessionInjected = 0, rerank = null, embedQuery = true } = {}) {
  const t0 = nowMs()
  const qTerms = terms(query)
  if (!qTerms.size) return { hits: [], fused: [], injection: '', latencyMs: 0, channels: {}, abstain: true }
  // embedQuery=false：嵌入器降级时引擎不给查询向量 —— qv 为 null 则 S/E 两条向量通道弃权（与 recallSync 无缓存时同一条路径），
  // 词面通道 A/C 照常。Phase 0 #6：另一种语义空间的查询向量 × 存量向量 = 噪声，宁可少两条通道。
  const qv = embedQuery === false ? null : await embedText(query, { isQuery: true })
  /* ── LOCAL PATCH (2026-11-23): m4 Rocchio 伪相关反馈查询改写 ──
   * 首轮反馈集 = 现有 S 通道 top-30：vecScan 内部的 vecScores(sys, qv) 按 qv 引用缓存全群
   * 余弦，下面 recallCore 的 channelVec 再走一遍时直接命中缓存 —— **不新算嵌入**。
   * 扩展词从反馈卡提取后拼进查询文本，重嵌入一次（本机制唯一新增的一次推理）；
   * 第二轮全通道重召回与两轮融合都在 recallCore 内做（见 addR / thr2）。 */
  let rocchio = null
  if (ROCCHIO_ON) {
    try {
      const stat = getCorpusStats(sys)
      const fb = vecScan(sys, qv, ROCCHIO_FB_K, null, null)
      const expTerms = rocchioExpandTerms(fb.S || [], qTerms, stat)
      if (expTerms.length >= ROCCHIO_MIN_TERMS) {
        const expQuery = query + ' ' + expTerms.join(' ')
        const qv2 = await embedText(expQuery, { isQuery: true })
        if (qv2) rocchio = { expTerms, expQuery, qv2, fbIds: (fb.S || []).map((h) => h.fact?.id).filter(Boolean) }
      }
    } catch { rocchio = null }   // 扩展失败一律退回原路径，不影响可用性
  }
  return recallCore(sys, query, { topK, sessionInjected, rerank }, qv, t0, { qTerms, rocchio })
}

/**
 * 同步召回（评测台/测试用）：查询向量来自预计算缓存 sys.vecCache。
 * 缓存未命中时 S/E 通道跳过（A/C 照常）—— 评测台先 await sys.precomputeQueries()。
 */
export function recallSync(sys, query, { topK = 12, sessionInjected = 0, rerank = null } = {}) {
  const t0 = nowMs()
  const qTerms = terms(query)
  if (!qTerms.size) return { hits: [], fused: [], injection: '', latencyMs: 0, channels: {}, abstain: true }
  const qv = sys.vecCache?.get(query) || null
  return recallCore(sys, query, { topK, sessionInjected, rerank }, qv, t0)
}

/* 时间词窗口表：正则 → [fromDaysAgo, toDaysAgo] */
const TIME_WINDOWS = [
  [/今天|刚刚|刚才/, 0, 1], [/昨天/, 1, 2], [/前天/, 2, 3],
  [/最近|近期|这几天| lately /i, 0, 7], [/上周/, 7, 14], [/这个月|本月/, 0, 30],
  [/上个月|上月/, 30, 60], [/今年/, 0, 365],
]
function parseTimeWindow(query) {
  const s = String(query || '')
  for (const [re, from, to] of TIME_WINDOWS) {
    if (re.test(s)) return { from: nowMs() - to * 86400e3, to: nowMs() - from * 86400e3 }
  }
  return null
}

/* 事件锚点得分：一个事件占锚点池里连续的一段（整段 + 覆盖式滑动窗口），取段内 max。
 * 这就是 ColBERT 的 late-interaction MaxSim，但作用在**事件**这一层 ——
 * 先定位是哪件事（max 选最像的那段原话），再在事件内选卡（那是内容层的职责）。 */
function spanAnchorScore(pool, j, qv) {
  let best = -Infinity
  const a = pool.off[j], b = pool.off[j + 1]
  for (let i = a; i < b; i++) {
    const s = cosine(qv, pool.vecs.subarray(i * DIM, (i + 1) * DIM))
    if (s > best) best = s
  }
  return best === -Infinity ? 0 : best
}

/** 本次查询的**全群向量分数**缓存（2026-09-27 延迟优化）。
 *
 *  s：内容池**逐槽位**的原始余弦（未扣通用度偏置）。
 *  e：锚点池**逐事件**的分数（段内 max，已扣 biasE）—— 与旧的 es.arr 同一口径。
 *  dots：锚点池逐向量的原始余弦，只在填充 e 时用一次（不外传）。
 *
 *  为什么要有这个缓存：**同一查询内 calibrate 与 vecScan 需要的是同一批余弦** ——
 *  同一个 qv、同一份池、同一个偏置，两处算出来必然逐位相同。以前 E 视图靠
 *  _eScoreCache 已经复用（见 calibrate），S 却没有，两个函数各扫一遍全群：
 *  2018×2 次点积白算第二遍。现在两个视图统一走这里，全查询只扫一遍。
 *
 *  新鲜度判定：qv 身份（Float32Array 引用）+ 两个池的对象身份。每次 _ensurePool
 *  都会重建这些对象 ⇒ 池一变缓存自动作废；写入路径另有 markPoolDirty 显式清空。
 *  稳态（同池、同 qv 重复调用）直接返回，连数组都不重新分配。 */
/* ── LOCAL PATCH (2026-10-03)：二值粗排（实验性，默认不启用）──
 * 实证结论（2026-10-03，verify-binary/verify-binary2）：sign-bit 与 2-bit 签名的
 * 汉明距离相对精确余弦的 top-10 事件重叠率仅 63.6%/64.0% —— 保真度不足以迁移 E 视图
 * 零分布标定（会显著改变排序，20 轴大概率判负）。因此**默认不启用**：BINARY_E_THRESHOLD
 * 提高到 200000 仅作极端兜底（预计多年内不触发），默认路径永远是 wasm 精确全群扫描。
 * 真正去线性化应走「锚点降级 + said 卡并入 S 池」（见 memory-arch-review.md），
 * 该方案需要重启窗口 + 完整 20 轴配对评测后实施。
 */
const BINARY_E_THRESHOLD = 200000
const MEMORY2_BINARY_E = (typeof process !== 'undefined' && process.env?.MEMORY2_BINARY_E === '1')
const BINARY_POP = (() => {
  const p = new Uint8Array(256)
  for (let i = 1; i < 256; i++) p[i] = p[i >> 1] + (i & 1)
  return p
})()

/** 全群汉明相似度：每事件取段内最大 `1 - hamming/512`，结果写进 out（长度=事件数）。 */
function binaryEventScores(ab, qv, out, biasE) {
  const q = new Uint8Array(64)
  for (let d = 0; d < DIM; d++) if (qv[d] >= 0) q[d >> 3] |= (1 << (d & 7))
  const vecs = ab.vecs
  const off = ab.off
  const pop = BINARY_POP
  for (let j = 0; j < ab.spans; j++) {
    let best = -1
    for (let i = off[j]; i < off[j + 1]; i++) {
      const base = i * 64
      let s = 0
      for (let k = 0; k < 64; k++) s += pop[q[k] ^ vecs[base + k]]
      const sim = 1 - s / DIM
      if (sim > best) best = sim
    }
    out[j] = (best === -1 ? 0 : best) - (biasE?.[j] ?? 0)
  }
}

function vecScores(sys, qv) {
  const p = sys._pool, a = sys._anchorPool
  let c = sys._vecScores
  if (c && c.qv === qv && c.pool === p && c.anchor === a) return c
  if (!c || c.pool !== p || c.anchor !== a) c = sys._vecScores = { qv, pool: p, anchor: a, s: null, e: null, dots: null }
  else c.qv = qv
  // LOCAL PATCH (2026-10-03)：wasm f32x4 快路径（池重建时上传，见 _ensurePool）。
  // 与 JS cosinesAt 最大绝对偏差 1.8e-7（bias-fast 验证链覆盖）；wasm 不可用时回退 JS。
  const w = sys._wasmPool
  const wasmOk = !!(w && w.pool === p && w.anchor === a && w.eng.mode === 'wasm')
  if (p?.n) {
    if (!c.s || c.s.length !== p.n) c.s = new Float64Array(p.n)
    if (wasmOk) w.eng.setQ(qv).dots(w.cardsPtr, p.n, DIM, c.s)
    else cosinesAt(p.vecs, p.n, qv, c.s)
  } else c.s = null
  if (a?.keys) {
    // LOCAL PATCH (2026-10-03)：汉明降级（增长保护）。启用条件：强制开关，或锚点数超阈值。
    // 二进制池是懒构建的（默认不建，避免维护轮开销），需要时才 ensureAnchorBinary。
    let ab = sys._anchorBinary
    if (ab === null && (MEMORY2_BINARY_E || a.n > BINARY_E_THRESHOLD) && typeof sys.ensureAnchorBinary === 'function') {
      ab = sys.ensureAnchorBinary()
    }
    const useBinaryE = !!(ab && (MEMORY2_BINARY_E || a.n > BINARY_E_THRESHOLD))
    if (useBinaryE) {
      if (!c.e || c.e.length !== a.spans) c.e = new Float64Array(a.spans)
      binaryEventScores(ab, qv, c.e, sys._biasE)
      c.dots = null
    } else {
      if (!c.dots || c.dots.length !== a.n) c.dots = new Float64Array(a.n)
      if (wasmOk) w.eng.setQ(qv).dots(w.anchorsPtr, a.n, DIM, c.dots)
      else cosinesAt(a.vecs, a.n, qv, c.dots)
      if (!c.e || c.e.length !== a.spans) c.e = new Float64Array(a.spans)
      const biasE = sys._biasE
      for (let j = 0; j < a.spans; j++) {
        let best = -Infinity
        const s0 = a.off[j], s1 = a.off[j + 1]
        for (let i = s0; i < s1; i++) { const s = c.dots[i]; if (s > best) best = s }
        c.e[j] = (best === -Infinity ? 0 : best) - (biasE?.[j] ?? 0)
      }
    }
  } else if (a?.n) {
    // 旧版锚点池（按卡存）：无事件分段，且旧实现不扣偏置 —— 保持原样
    if (!c.e || c.e.length !== a.n) c.e = new Float64Array(a.n)
    if (wasmOk) w.eng.setQ(qv).dots(w.anchorsPtr, a.n, DIM, c.e)
    else cosinesAt(a.vecs, a.n, qv, c.e)
  } else c.e = null
  return c
}

/* ── 在线自校准（v5.2：**全群标定**，不再抽样）────────────────────────────────
 * ⚠ v4~v5.1 曾抽样 N0=64 张卡来估计零分布的 (μ,σ)，注释写着"64 个样本足以稳定估计"。
 *   这句话在两个层面上都是错的，v5.2 把它整个删掉：
 *
 *  ① **有限总体不需要抽样。** 零分布不是某个无限总体的抽象分布，它就是**这个语料里
 *     m 张卡 / spanN 个事件的分数集合**。有限总体的 (μ,σ) 的充分统计量就是全群本身，
 *     抽样是纯粹的信息损失：64/241 ≈ 27% 的样本被用了，73% 白扔。
 *
 *  ② **成本是零，不是"亚毫秒"。** vecScan 本来就要对每张卡（S 视图）和每个事件（E）
 *     算一遍余弦 —— 全群分数在检索那一趟里已经全部产生。再抽 64 个样本去"估"它们，
 *     是把已经算出来的东西重算一遍，还顺手加上抽样噪声。
 *
 *  ③ **抽样噪声正是 ρ* = 1.65 的主要成因。** 决策统计量 T = z/z*，而 z = (s-μ̂)/σ̂：
 *     σ̂ 偏低一点，所有 z 一起被放大。n=64 时 σ̂ 的相对标准差是 1/√(2(n-1)) ≈ 8.9%，
 *     而探针要在 59 次 × 241 张卡 ≈ 1.4 万个 z 上取最大值 —— 取 max 这件事本身就是
 *     在专门挑选"σ̂ 抽歪了的那一次"。于是 ρ* 测到的不是"零分布有多厚尾"，
 *     而是"我的尺子有多抖"。全群标定后 σ̂ 无抽样噪声，ρ* 应当塌回 1 附近。
 *
 *  ④ **抽样还污染了门槛公式本身。** 原门槛里有 `Math.max(n.p0, 1/(CALIB_N0+2))`，
 *     其中 1/66 是"64 个样本估不出比 1/66 更小的概率" —— 这是**测量仪器的分辨率**，
 *     却被当成**被测量的物理常量**写进了判定式。全群后 p0 是精确计数（命中文档数/语料数），
 *     下界改由语料规模 N 决定（Laplace 接续律 1/(N+2)），与任何预算无关。
 *
 * 顺带消除的两个副作用：
 *   · 原实现用 hashStr(query) 播种 ⇒ 同一查询在不同语料顺序下会得到不同的 (μ,σ)；
 *     全群标定是确定性的，可复现性不再依赖哈希播种。
 *   · E 视图原按**卡**采样（姐妹卡重复计权），但 Bonferroni 用的是**事件数** ——
 *     检验单元与总体定义不一致。全群标定下 E 直接遍历事件，两边口径统一。 */
const CALIB_ALPHA = 0.05 // 目标误注入率：库内无答案时错误注入的概率上界
/* 截尾比例 = 0（v5.1 修正）：
 * ⚠ 原为 0.10，动机是"抽样可能抽到真命中卡，污染零分布会抬高门槛导致漏报"。
 *   但实测（bin/estim.mjs，300 次重抽样 × 真零假设查询）单侧截尾 10% 会把 σ̂ 系统性
 *   压到真值的 **0.807** —— 丢掉高端样本既是"剔异常"也是"削掉分布本来就该有的右尾"。
 *   σ̂ 偏低 ⇒ 每个 z 都被放大 ≈1.2 倍 ⇒ 理论门槛形同虚设：A1 域外查询的 zTop（3.75）
 *   与理论门槛（3.72）几乎相等，误注入率实测 **65%**（应为 ≤5%）。
 *   同一份实测里，"不截尾的 sd" 是真零假设下的无偏估计（0.992）且波动最小（±0.094），
 *   而"抽样混入命中卡"的污染在期望上几乎抵消（库内有答案的查询下仍是 0.995）——
 *   因为 64 个样本里混进 1 个离群值只把 σ̂ 抬高约 17%，且只在约 1/4 的查询上发生，
 *   方向还是**保守**的（更倾向弃权，不是更倾向误注入）。
 * 结论：用"偶发的保守偏差"换掉"恒定的反保守偏差"。这一步把 ρ* 从 2.19 拉回 ~1.3。 */
const CALIB_TRIM = 0

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const hashStr = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) } return h >>> 0 }

/** 正态上尾分位数 z = Φ⁻¹(1-p)（A&S 26.2.23 有理逼近，全量程 |ε| < 4.5e-4）。 */
function invNormTail(p) {
  const q = Math.min(0.5, Math.max(1e-300, p))
  const t = Math.sqrt(-2 * Math.log(q))
  const c0 = 2.515517, c1 = 0.802853, c2 = 0.010328
  const d1 = 1.432788, d2 = 0.189269, d3 = 0.001308
  return t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)
}

/** t 分布上尾分位数（Cornish–Fisher 展开）。ν 越小尾部越重 —— 这正是"样本少就不许
 *  下结论"的数学形式：ν=1（柯西）时门槛会飙到几十，任何证据都过不了。 */
function invTStudentTail(p, nu) {
  const z = invNormTail(p)
  const v = Math.max(1, nu)
  return z + (z * z * z + z) / (4 * v) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * v * v)
}

/** 零分布拟合（混合模型 + 截尾）。
 *  ⚠ 关键教训（v4 实测）：直接对 BM25 零分布套高斯是**无效模型** —— 随机卡绝大多数
 *  得 0（零膨胀），σ→0，于是任何正分的 z 都爆到无穷。表现是 A 通道 z 恒等于饱和上限、
 *  独裁融合权重、并把漂移哨兵的实测上界顶到天花板。
 *  正解：先做原子检测（占比过半的众数视为点质量），把分布拆成
 *       P(X > atom) = p0（命中概率，Laplace 平滑）  ×  P(X ≥ s | X > atom)（连续部分）
 *  两参数混合模型。连续部分才用 (μ,σ) 描述，显著性门槛按 α/(m·p0) 反解 ——
 *  命中概率越低（查询词越稀有），同样的分数越显著。
 *
 *  ⚠ 第二层教训（v4 实测）：混合模型还不够。稀有查询下"命中层"在语料里只占千分之几，
 *  **均匀抽样 64 张卡根本采不到一个命中样本** → 条件分布无样本 → σ 退化为下界 →
 *  z 爆到 1e4。那不是"证据极强"，那是"没有样本"（实测探针把 A 通道上界顶到 1e4）。
 *  正解是**分层抽样**：命中概率 p0 用精确的命中文档数/语料数（不用采样估），
 *  条件分布则从"命中层"里抽满 N0 份 —— 尾部住在稀有层里，就必须去稀有层采样。 */
/** 有序样本的中位数（O(1)，要求已排序） */
function medianSorted(s) {
  const h = s.length >> 1
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2
}

/** Tukey 双权中方差（biweight midvariance）—— 零分布尺度估计量的最终选型。
 *
 *  ⚠ 为什么不能用普通 sd（v5.2 实测，见 bin/nullest.mjs）：
 *    零分布拟合在**被检验的同一批卡**上，而"这批卡里有没有真命中"正是本次要检验的事情。
 *    命中卡是信号不是噪声，却被当成噪声拟合 ⇒ **σ̂ 被系统性抬高 ⇒ z 被压低**。
 *    这个偏差是**不对称**的：有答案的查询被压，没答案的查询（A1）零污染 ⇒
 *    它压缩"有答案 vs 无答案"的对比度，方向恰好是错的。实测（有答案查询，对照剔除
 *    真命中后的干净 σ）：S 通道 1.016、**E 通道 1.180**（59 事件里那 1 个命中事件位于
 *    ~5σ，杠杆极大），抽样 64 的旧实现则是 1.029 / 1.127。
 *
 *  ⚠ 为什么不是单侧截尾（CALIB_TRIM）—— 那是**目标对、工具错**：
 *    截尾确实想"别让离群值主导 σ̂"，但它连分布的固有右尾一起削掉，把 σ̂ 系统性压到
 *    真值的 0.807（见该常量注释），A1 误注入率实测 65%。稳健统计里这件事的正解是
 *    **给离群值降权而不是删除**：权函数连续趋于 0，中心部分权重不变 ⇒ 无偏且免疫。
 *
 *  ⚠ 为什么不是 MAD—— MAD 崩溃点同样是 50%，但高斯下效率只有 0.37（双权是 0.86）：
 *    实测跨查询振荡 MAD ±0.088 / 双权 ±0.027（S 通道）。"更少的样本"敌不过"更稳的估计"。
 *   ⚠ 为什么不是下半侧镜像（σ̂² 取低于中位数的那半的平方偏差均值）—— 它依赖对称性，
 *    而 S 通道零分布实测右偏 +0.283 ⇒ 偏差 0.916；E 通道近对称（-0.096）才勉强可用。
 *
 *  选型结论：双权中方差在两个通道上偏差都在 3% 内（0.997 / 0.967），振荡接近全群 sd，
 *  且保有 50% 崩溃点。**崩溃点不是调出来的，是问题定义要求的**：被拟合的数据里是否
 *  含有信号，正是本检验要回答的问题 —— 估计量必须先对"有信号"这一情形免疫。 */
/* 双权尺度的 MAD 暂存缓冲：按通道复用。稳态下（池规模不变）不再分配。 */
let _devBuf = new Float64Array(0)

function biweightScale(sorted) {
  const n = sorted.length
  if (n < 4) return NaN
  const M = medianSorted(sorted)
  /* 2026-09-27 延迟优化：MAD 原本是 `sorted.map(x => Math.abs(x-M)).sort((a,b)=>a-b)`
   * —— 分配一个普通数组，再用 **JS 比较器**做一遍 O(n log n) 排序。E 通道 n=5313、
   * S/Q 各 2101（v7.0 起 Q 已删，现只有 S），每查询三遍，比较器调用约 2×10⁵ 次（profiler: biweightScale 1.3% +
   * 排序比较器回调 0.5%，而它们**随卡数线性放大**）。
   * 改成预分配 Float64Array + TypedArray 原生数值排序：**不经过 JS 回调**。
   * ⚠ 逐位相同的依据：两版排的是同一批 double，得到的升序序列逐位相同；
   *   后续的求和顺序也相同（都是按升序下标 0..n-1 累加）。 */
  if (_devBuf.length < n) _devBuf = new Float64Array(n)
  const dev = _devBuf
  for (let i = 0; i < n; i++) dev[i] = Math.abs(sorted[i] - M)
  const dv = dev.subarray(0, n)
  dv.sort()
  const mad = medianSorted(dv)
  if (!(mad > 1e-12)) return NaN           // 分布退化（大量并列值）⇒ 交给调用方回退
  let sa = 0, sb = 0
  for (let i = 0; i < n; i++) {
    const u = (sorted[i] - M) / (9 * mad)
    if (Math.abs(u) >= 1) continue          // |u|≥1 权重为 0：离群值被**降权**而非删除
    const w = 1 - u * u
    const a = (sorted[i] - M) * w * w
    sa += a * a
    sb += w * (1 - 5 * u * u)
  }
  if (!(sb > 0)) return NaN
  return Math.sqrt(n * sa / (sb * sb))
}

/** 任意数值序列 → 升序的 Float64Array 副本。
 *  ⚠ 必须是**副本**：调用方传进来的可能是共享缓存（E 通道的 es.arr），排序是破坏性的。 */
const sortedCopy = (xs) => (ArrayBuffer.isView(xs) ? xs.slice() : Float64Array.from(xs))

function fitNull(xs, sdFloor, p0Override, robust = true) {
  const n = xs.length
  if (n < 2) return { mu: 0, sd: sdFloor, p0: 1, atom: -Infinity, n, k: n }
  /* ── 原子（众数）检测 ──────────────────────────────────────────────────────
   * 2026-09-27 延迟优化：原实现建一个 Map，把 2101~5313 个 double 逐个哈希计数
   * （每查询三条通道 ⇒ 上万次 Map.set），再遍历 Map 找众数。
   * 改成"先排序、再数最长等值游程" —— 排序这一步本来就要做（下面本来有 `[...tail].sort()`），
   * 于是原子检测**几乎免费**。
   *
   * ⚠ 与 Map 版逐位等价的证明（两版都可能选出"计数并列最大"的值，tie-break 不同）：
   *   · 若众数计数 > n/2，它必然**唯一**（两个计数都 > n/2 的值，其和 > n，不可能），
   *     此时 tie-break 无从体现 ⇒ atom 相同。
   *   · 若众数计数 ≤ n/2，则 heavy=false，atom **根本不参与任何计算**
   *     （返回 -Infinity、tail=全部样本、p0=1），tie-break 同样无从体现。
   * ⇒ heavy 与 atom 两版恒等。
   * ⚠ NaN 是唯一的例外：Map 用 SameValueZero 视 NaN 为合法 key，等值比较 `===` 对 NaN 恒假，
   *   游程会把连续的 NaN 拆成一个个长度 1 的游程。TypedArray 排序把 NaN 排在**末尾**，
   *   于是"末位是不是 NaN"是一次 O(1) 判定；一旦发现 NaN 就整体退回原 Map 口径，
   *   分毫不差（实测语料里 305 条查询的 E/S/Q/A 四条通道均无 NaN，此分支从未被走到）。 */
  const sorted = sortedCopy(xs)
  sorted.sort()
  if (sorted[n - 1] !== sorted[n - 1]) return fitNullViaMap(xs, sdFloor, p0Override, robust)
  let atom = sorted[0], atomN = 0
  for (let i = 0; i < n;) {
    const v = sorted[i]
    let j = i + 1
    while (j < n && sorted[j] === v) j++
    if (j - i > atomN) { atomN = j - i; atom = v }
    i = j
  }
  const heavy = atomN > n * 0.5
  /* 截尾后的条件层：原实现是 xs.filter(x => x > atom)。升序序列里"严格大于 atom"
   * 的元素恰好是 atom 游程之后的那个后缀 ⇒ 免掉一次全量 filter 与它的分配。 */
  let off = 0
  if (heavy) { while (off < n && !(sorted[off] > atom)) off++ }
  const tail = sorted.subarray(off, n)
  if (!tail.length) return { mu: 0, sd: sdFloor, p0: p0Override != null ? p0Override : 1 / (n + 2), atom, n, k: 0 }
  /* 位置与尺度都用**稳健估计量**（v5.2，robust=true 时）：
   * μ̂ 取中位数（命中卡拖不动它）、σ̂ 取双权中方差（50% 崩溃点）——理由见 biweightScale。
   * ⚠ 原先用"均值 + 截断后的普通 sd"，两者都会被命中卡污染，且污染只发生在有答案的查询上。
   *
   * ⚠ A 通道必须走 robust=**false**（v5.2 实测，代价惨痛：不改这一点综合分 0.9892→0.949）。
   *   原因不是"词面通道更脏"，而是**它的重尾属于零分布自身，不属于信号**：
   *     · S/E：零分布近对称（偏度 +0.28 / −0.10），右端的离群值就是我们要找的真命中
   *       ⇒ 降权它们 = 剔除信号 ⇒ 双权估计出的正是干净 σ（实测 0.997 / 0.967）。
   *     · A：词面重合度近似 Zipf 分布，**零分布本身就是零膨胀 + 重右尾**；模板卡之间
   *       共享廉价 token（"涉及路径：<path>"）拿到的高分是**合法的噪声**，
   *       不是信号。对它们降权，等于把"我们正要外推进去的那个尾"先削掉 —— 循环论证。
   *       实测把双权用到 A 上，探针 T_A 从 1.47 飙到 **3.01** ⇒ ρ* 被 A 一个通道绑架到
   *       3.01 ⇒ 所有通道门槛齐涨 3 倍 ⇒ 召回崩塌。
   *   于是 A 保留普通 (均值, sd)：那些重尾点进入 σ̂，构成一种**隐式的重尾校正** ——
   *   σ̂ 偏大 ⇒ z 偏小 ⇒ 门槛偏严，方向是保守的。这一点不漂亮，但**保守方向明确**，
   *   且由漂移哨兵继续兜底（A1 实测零误注入）。
   *   ★ 判据留给实测，不靠嘴说：bin/nullest.mjs 可复算两条通道的污染偏差与偏度。 */
  let mu, sd
  if (robust) {
    mu = medianSorted(tail)
    sd = biweightScale(tail)
    if (!Number.isFinite(sd)) robust = false   // 分布退化 ⇒ 回退
  }
  if (!robust) {
    // Float64Array.prototype.reduce 与 Array.prototype.reduce 同样按下标 0..len-1 累加、
    // 同样以 0 为初值 ⇒ 逐位相同（探针已验证：升序序列两版一致）。
    mu = tail.reduce((a, b) => a + b, 0) / tail.length
    sd = Math.sqrt(tail.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(1, tail.length - 1))
  }
  return {
    mu,
    sd: Math.max(sd, sdFloor),
    p0: p0Override != null ? p0Override : (heavy ? (tail.length + 1) / (n + 2) : 1),
    atom: heavy ? atom : -Infinity,
    n,
    k: tail.length,   // 条件层样本量：决定这条零分布的尾部能不能被信任
  }
}

/** fitNull 的 NaN 兜底：样本里混进了 NaN 时的原 Map 口径（见 fitNull 里的说明）。
 *  正常语料永不触发；保留它是为了让"原子检测"这一步在任何输入下都保持原语义。 */
function fitNullViaMap(xs, sdFloor, p0Override, robust = true) {
  const n = xs.length
  const cnt = new Map()
  for (const x of xs) cnt.set(x, (cnt.get(x) || 0) + 1)
  let atom = -Infinity, atomN = 0
  for (const [x, c] of cnt) if (c > atomN) { atomN = c; atom = x }
  const heavy = atomN > n * 0.5
  const tail = heavy ? xs.filter((x) => x > atom) : xs
  if (!tail.length) return { mu: 0, sd: sdFloor, p0: p0Override != null ? p0Override : 1 / (n + 2), atom, n, k: 0 }
  const sorted = [...tail].sort((a, b) => a - b)
  let mu, sd
  if (robust) {
    mu = medianSorted(sorted)
    sd = biweightScale(sorted)
    if (!Number.isFinite(sd)) robust = false
  }
  if (!robust) {
    mu = sorted.reduce((a, b) => a + b, 0) / sorted.length
    sd = Math.sqrt(sorted.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(1, sorted.length - 1))
  }
  return {
    mu,
    sd: Math.max(sd, sdFloor),
    p0: p0Override != null ? p0Override : (heavy ? (sorted.length + 1) / (n + 2) : 1),
    atom: heavy ? atom : -Infinity,
    n,
    k: sorted.length,
  }
}

/** 标定用的定长暂存：按卡索引，随池增长。挂在 sys 上复用 ——
 *  稳态下（池规模不变）每查询不再新分配 ~90KB 的 typed array。 */
function calibScratch(sys, n) {
  let c = sys._calibScratch
  if (!c || c.pool !== sys._pool || c.n < n) {
    const cap = Math.max(n, 64)
    c = sys._calibScratch = {
      pool: sys._pool, n: cap,
      s: new Float64Array(cap),                                  // 各视图的**紧凑**分数序列（喂 fitNull）
      aS: new Float64Array(cap), aE: new Float64Array(cap),              // **对齐**副本（只给 rho）
      mask: new Uint8Array(cap),                            // 对齐槽位的存在位掩码 bit0=S bit1=E
    }
  }
  return c
}

/** 卡索引 → 锚点池的事件下标（-1 = 无事件或事件不在锚点池里）。
 *  等价于原实现里 `eByKey.get(spanOf.get(id))`：锚点池的 keys 来自 Map 的键 ⇒ 唯一，
 *  所以 byKey 就是 idx 的转置，查不查得到由 idx.get(k) 决定，两种写法同解。
 *  缓存在 sys 上、按池/事件表的对象身份失效（每次 _ensurePool 都会重建这些对象）。 */
function cardSpanIdx(sys, p) {
  let c = sys._cardSpan
  if (c && c.pool === sys._pool && c.anchor === p && c.spanOf === sys._spanOf) return c.arr
  const n = sys._pool.n
  const arr = new Int32Array(n).fill(-1)
  const so = sys._spanOf
  if (so && p.idx) for (let i = 0; i < n; i++) { const k = so.get(sys._pool.ids[i]); const j = k != null ? p.idx.get(k) : undefined; arr[i] = j == null ? -1 : j }
  sys._cardSpan = { pool: sys._pool, anchor: p, spanOf: so, arr }
  return arr
}

/** 通道零分布在线标定：返回 {A,S,E} 各自的 (μ,σ) 与视图间相关性 rho。
 *  qv=null 时各语义视图不可用（退化为 {0,1}）。 */
function calibrate(sys, query, qv, toks, stat, exclude) {
  const pool = sys._pool
  const views = VIEWS.filter((t) => sys[VIEW_POOL[t]] && sys[VIEW_POOL[t]].n)
  const sA = []

  /* ── E 视图：总体单位是**事件**，逐事件各取一次 ──────────────────────────
   * E 是事件级量（同一事件内为常数，锚点按事件存、组内取 max），所以它的总体
   * 就是 spanN 个事件，不是 m 张卡。
   * ⚠ v5.1 曾按**卡**采样（随机卡只用来指出是哪个事件），于是每个事件被"它拥有
   *   多少张卡"加权 —— 而门槛里 Bonferroni 用的却是**事件数** spanN。总体的定义
   *   与检验单元的定义不一致，是个潜伏的口径错配。全群标定下两者自动统一：
   *   遍历事件、每个恰好一次、无重复计权、无抽样噪声。
   * （此前"按事件去重"实测变差，根因是去重后样本掉到 ~35 个、σ̂ 噪声变大；全群
   *   标定拿到的是**全部**事件，比 64 次按卡抽样得到的去重样本更多，方差问题消失。） */
  const ap = sys._anchorPool
  // 2026-09-27 延迟优化：全群分数由 vecScores 统一算一遍（E = 5313 事件 / 11426 锚点
  // 向量，S/Q 各 2018 张卡），calibrate 与 vecScan 共用；见 vecScores 的说明。
  // 其中 byKey/eByKey 那两个 spanN 条的 Map 也一并消失：事件键来自锚点池的 idx，
  // 由卡索引经 cardSpanIdx 直取，逐位等价。
  const vs = qv ? vecScores(sys, qv) : null
  const scE = (qv && views.includes('E')) ? vs.e : null

  /* ── S / Q 视图：总体单位是**卡**，逐卡各取一次 ────────────────────────
   * 融合层按卡打分 ⇒ 卡片就是这两个视图的总体单位。
   *
   * 2026-09-27 延迟优化（profiler: calibrate 41.6% self time）：原实现在这一圈里
   *  ① 每张卡 new 一个 row={} 对象（随后必然转入字典模式），
   *  ② Object.keys(row).length 判空 —— 每卡再分配一个字符串数组，
   *  ③ row[t] 动态写 + 读回（字典模式下的哈希查找），
   *  ④ push 进 paired（2101 个对象常驻），
   *  ⑤ 末尾再遍历 paired 三遍，把配对拆成 6 个长度 2101 的普通数组。
   * 这些分配**全部随卡数线性增长**，是"卡数翻倍、p50 翻倍"的那一半。
   *
   *  改成**对齐定长数组**：同一张卡的各视图分数写在同一槽位，配一个存在位掩码。
   *  ⚠ 与原实现逐位相同的依据：配对的定义（两视图都在的槽位）与**槽位顺序**（仍是卡序）
   *    都没变，pearson 的两遍求和顺序也就没变 ⇒ mx/my/sxy/sxx/syy 的浮点累加逐位相同。
   *    存在位用掩码而不是 NaN 哨兵，是因为原判据是 `!= null`（NaN 是"存在"的），
   *    用 NaN 当缺失会改变配对集合。 */
  const nCards = (qv && pool && pool.n) ? pool.n : 0
  const buf = nCards ? calibScratch(sys, nCards) : null
  const pS = nCards && views.includes('S') ? pool : null
  const spanIdx = (nCards && ap?.keys) ? cardSpanIdx(sys, ap) : null
  const biasS = sys._biasS
  const rawS = pS ? vs.s : null
  let mS = 0, mAl = 0
  for (let i = 0; i < nCards; i++) {
    const id = pool.ids[i]
    if (exclude && exclude.has(id)) continue
    let mk = 0, s = 0, e = 0
    if (rawS) {
      const j = pS.index.get(id)
      // 扣掉卡的通用度 b_j（双向中心化）—— 剩下的是"这一问 × 这一卡"的特异匹配
      if (j != null) { s = rawS[j] - (biasS?.[j] ?? 0); buf.s[mS++] = s; mk = 1 }
    }
    if (spanIdx) {
      // E 从事件结论回填（卡 → 事件 → 该事件的锚点分），供视图间相关性配对使用
      const sj = spanIdx[i]
      if (sj >= 0) { e = scE[sj]; mk |= 2 }
    }
    if (mk) { buf.mask[mAl] = mk; buf.aS[mAl] = s; buf.aE[mAl] = e; mAl++ }
  }

  // ── A 通道：p0 精确计数 + 条件层用全部命中文档 ──
  // p0 = 命中概率，在门槛里是 α/(m·p0) 的一个乘子 ⇒ **p0 估低会把门槛压低、误注入变多**。
  // 用 Laplace 接续律 (命中数+1)/(N+2)：零命中时不至于得到 p0=0（那是"这辈子不可能
  // 命中"的断言，样本根本不支持），而是一个随 N 正确缩放的下界 1/(N+2)。
  // 命中数用**精确 COUNT**（不受候选集 LIMIT 4000 截断影响）—— 截断会让 p0 在大语料上
  // 被系统性低估，那正是"误注入率随规模上升"这一漂移的典型形态。
  let p0A = 1
  if (toks.length && stat.N) {
    const fm = ftsMatch(sys, toks)
    const matched = fm.ids.filter((id) => !exclude || !exclude.has(id))
    p0A = Math.min(1, (fm.count + 1) / (stat.N + 2))
    if (matched.length) {
      const cachedRows = sys._poolRows?.map
      let rs
      if (cachedRows && sys._poolRows.sig?.startsWith(stat.key + ':')) {
        const missing = []
        rs = []
        for (const id of matched) {
          const r = cachedRows.get(id)
          if (r) rs.push(r)
          else missing.push(id)
        }
        if (missing.length) {
          for (const r of stmt(sys, 'factsCKByIds', 'SELECT id, content, keywords FROM facts WHERE id IN (SELECT value FROM json_each(?))').all(JSON.stringify(missing))) rs.push(r)
        }
      } else {
        rs = stmt(sys, 'factsCKByIds', 'SELECT id, content, keywords FROM facts WHERE id IN (SELECT value FROM json_each(?))').all(JSON.stringify(matched))
      }
      /* ⚠ 修 bug（v5.1）：此处原本写成 docLen(**null**, r.id, stat)。
       * docLen 的语义是"语料长度表缺失时**用 tf 现算**"，传 null 就只剩 `|| 1` ——
       * 凡是 corpus_len 里没有的卡，文档长度一律当成 1。后果有两层：
       *   ① 长度归一化 b·dl/avgdl 项失真 ⇒ BM25 分被系统性抬高；
       *   ② 更致命：大批样本拿到**同一个** dl ⇒ BM25 分完全相同 ⇒ fitNull 把分布误判为
       *      "零膨胀"（众数占比 >1/2）⇒ 条件层只剩个位数样本 ⇒ k < K_MIN ⇒
       *      词面通道的显著性门槛恒为 Infinity —— 也就是说**词面这条最硬的证据从来
       *      没法单独支撑注入**，只能以退化模式参与排序。 */
      for (const r of rs) {
        const tf = termFreq(r.content + ' ' + (r.keywords || ''))
        /* 候选分减 b_j，但**零分布不跟着减** —— 这不是遗留不一致，是配对测出来的选择（arm4 两跑）：
         *   同一份库、同一套题，零分布也减 b_j ⇒ 会话级 top5 94.2→91.7、turn 级 R@5 85.4→80.8，
         *   注入率与 top1 一分不涨。中心化把每卡自己的方差也乘进了 σ̂ ⇒ 门槛变宽，尾部先倒霉。
         * 所以 b_j 只用于**排序去通用度**，不用于定门槛；两处的量纲本就不同（一个是候选分，
         * 一个是零分布的形状）。若有人再来"统一量纲"，先复跑这两臂再说。 */
        sA.push(bm25Score(tf, docLen(tf, r.id, stat), toks, stat))
      }
    }
  }

  const out = { A: fitNull(sA, 1e-9, p0A, false), rho: 0 }   // A 不用稳健估计量，见 fitNull
  if (buf) {
    out.S = fitNull(buf.s.subarray(0, mS), VIEW_SD.S)
  } else {
    out.S = fitNull([], VIEW_SD.S)
  }
  out.E = fitNull(scE || [], VIEW_SD.E)
  // 视图间相关性取**最大两两相关**：越相关越不该重复计数，取最保守的那个。
  // 原实现是"遍历 paired 把两视图都在的抽成两个普通数组再算 pearson"；现在直接在
  // 对齐数组上按掩码过滤，两遍求和的**顺序与原版完全一致**（槽位序 = 卡序）⇒ 逐位相同。
  let rho = 0
  if (buf) {
    for (let a = 0; a < views.length; a++) {
      for (let b = a + 1; b < views.length; b++) {
        const ba = 1 << VIEWS.indexOf(views[a]), bb = 1 << VIEWS.indexOf(views[b])
        rho = Math.max(rho, pearsonMasked(buf[viewSlot(views[a])], buf[viewSlot(views[b])], buf.mask, ba, bb, mAl))
      }
    }
  } else {
    for (let a = 0; a < views.length; a++)
      for (let b = a + 1; b < views.length; b++) rho = Math.max(rho, pearson([], []))   // 无样本 ⇒ pearson 返回 1
  }
  out.rho = views.length > 1 ? rho : 0
  return out
}

const viewSlot = (t) => (t === 'S' ? 'aS' : 'aE')

/** pearson 的掩码版：只统计"两视图都在"的槽位。累加顺序 = 槽位序，与把配对抽成
 *  普通数组后逐个累加**逐位相同**（同序、同 double、同初值 0）。 */
function pearsonMasked(ax, ay, mask, bitA, bitB, n) {
  let c = 0, mx = 0, my = 0
  for (let i = 0; i < n; i++) {
    const m = mask[i]
    if ((m & bitA) && (m & bitB)) { c++; mx += ax[i]; my += ay[i] }
  }
  if (c < 8) return 1
  mx /= c; my /= c
  let sxy = 0, sxx = 0, syy = 0
  for (let i = 0; i < n; i++) {
    const m = mask[i]
    if ((m & bitA) && (m & bitB)) {
      const a = ax[i] - mx, b = ay[i] - my
      sxy += a * b; sxx += a * a; syy += b * b
    }
  }
  const d = Math.sqrt(sxx * syy)
  if (!(d > 0)) return 1
  return Math.max(-1, Math.min(1, sxy / d))
}

/** Pearson 相关系数。样本不足（<8 对）时返回 1 —— 保守方向：假定完全相关，
 *  即不重复计数（宁可少算证据，不可把同一份证据算两遍）。 */
function pearson(xs, ys) {
  const n = Math.min(xs.length, ys.length)
  if (n < 8) return 1
  let mx = 0, my = 0
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i] }
  mx /= n; my /= n
  let sxy = 0, sxx = 0, syy = 0
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx, b = ys[i] - my
    sxy += a * b; sxx += a * a; syy += b * b
  }
  const d = Math.sqrt(sxx * syy)
  if (!(d > 0)) return 1
  return Math.max(-1, Math.min(1, sxy / d))
}

/** 命中层：匹配任一查询词的全部现行文档 id（A 通道分层抽样的抽样框） */
/** 词面命中（一次 SQL 同时取命中文档 id（≤4000）与**精确**总命中数）。
 *  LOCAL PATCH (2026-10-12 性能)：合并原 ftsMatchIds + ftsMatchCount —— 窗口
 *  COUNT(*) OVER () 在 LIMIT 之前计算 ⇒ total 是不受截断影响的精确命中数，
 *  语义与原两次查询完全一致（SQLite 窗口函数在 LIMIT 前求值）。 */
function ftsMatch(sys, toks) {
  try {
    const match = toks.map((t) => '"' + t + '"').join(' OR ')
    const rows = stmt(sys, 'ftsMatch', `
      SELECT COUNT(*) OVER () AS total, f.id AS id
      FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
      WHERE facts_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL
      LIMIT 4000
    `).all(match)
    return { ids: rows.map((r) => r.id), count: rows.length ? Number(rows[0].total) : 0 }
  } catch {
    const ids = stmt(sys, 'ftsFbIds', "SELECT id FROM facts WHERE status='active' AND superseded_by IS NULL LIMIT 4000").all().map((r) => r.id)
    const c = stmt(sys, 'ftsFbCnt', "SELECT COUNT(*) AS c FROM facts WHERE status='active' AND superseded_by IS NULL").get()?.c || 0
    return { ids, count: c }
  }
}

function ftsMatchIds(sys, toks) {
  try {
    const match = toks.map((t) => '"' + t + '"').join(' OR ')
    return stmt(sys, 'ftsMatchIds', `
      SELECT f.id AS id FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
      WHERE facts_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL LIMIT 4000
    `).all(match).map((r) => r.id)
  } catch {
    return stmt(sys, 'ftsFbIds', "SELECT id FROM facts WHERE status='active' AND superseded_by IS NULL LIMIT 4000").all().map((r) => r.id)
  }
}

/** 词面命中文档数（**精确**，不受候选集 LIMIT 4000 截断）。
 *  p0 是门槛里 α/(m·p0) 的乘子，必须随语料规模正确缩放。若用截断后的候选集长度去估，
 *  语料一大就会被系统性低估 ⇒ 门槛变松 ⇒ 误注入率随规模上升（正是要防的漂移）。
 *  FTS 不可用时退化为"全部文档命中"（与 ftsMatchIds 的兜底口径一致）。 */
function ftsMatchCount(sys, toks) {
  try {
    const match = toks.map((t) => '"' + t + '"').join(' OR ')
    return stmt(sys, 'ftsMatchCnt', `
      SELECT COUNT(*) AS c FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
      WHERE facts_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL
    `).get(match)?.c || 0
  } catch {
    return stmt(sys, 'ftsFbCnt', "SELECT COUNT(*) AS c FROM facts WHERE status='active' AND superseded_by IS NULL").get()?.c || 0
  }
}

/** 通道内 z 归一化（并饱和）。分母取 σ̂·√(1+1/k) —— 对新观测做 t 预测区间的标准尺度：
 *  零分布的 (μ,σ) 本身是估出来的，样本越少这份不确定性越大，必须计入分母。 */
const zOf = (s, n) => Math.min((s - n.mu) / (n.sd * Math.sqrt(1 + 1 / Math.max(1, n.k))), Z_CAP)

/* ── 证据单位：以"显著性门槛"为尺 ──────────────────────────────────────────
 * ⚠ 关键教训（v4 实测）：**跨通道的 z 不可比**。A 通道的零分布零膨胀、条件分布极紧，
 * σ 比 S/E 小一个量级，于是词面命中的 z 天然高一档（实测恒达饱和上限 10，而 S/E 只有
 * 3~6）。直接加权求和的结果是：所有词面命中的卡都被加上同一个巨大的常数，S/E 的强度
 * 差被彻底淹没 —— 排序退化成"谁词面命中谁赢"。
 * 正解：证据强度用**实测显著性门槛的倍数**来度量
 *       r_c = z_c / z*_c      （r ≥ 1 即"该证据已通过 5% 误注入率门槛"）
 * 两边的门槛虽然数值不同，却是**同一个决策量**（都表示"误注入率 5%"这一操作点），
 * 于是 r 才是真正跨通道可比的量纲 —— 好比把不同货币按购买力折算成同一种商品。
 *
 * 再对 r 取对数压缩：e = ln(1 + r)。
 * ① 单调 ⇒ 显著性判定完全等价（e ≥ ln2 ⟺ z ≥ z*），判定逻辑不受影响；
 * ② 重尾区（σ 由极少样本估出、极不可靠）的细微差别被压平 —— 这是**方差稳定化**：
 *    不信任就不该让它主导排序。实测这一步把 G1 MRR 从 0.757 拉到 0.881。 */
const evOf = (z, thr) => Math.log(1 + Math.max(0, z) / Math.max(thr, 1e-6))

/* ── 查询路由（权重由数据测出，不是写死的）─────────────────────────────────
 * 每个通道本次查询的判别力 = 该通道最强候选的 r⁺（以门槛为单位的信噪比）。
 * 最终权重 = 结构先验 W_c × 实测 r⁺，再归一化：
 *   · 只有词面信号 → 词面主导；只有原话信号 → 原话主导；
 *   · 规模/领域/模型变化时，r⁺ 自动跟随，无需重新拟合任何参数。
 * 全通道零信号时回落到结构先验（此时本来也该弃权）。 */
function routeWeights(eTop, views = VIEWS) {
  const keys = ['A', ...views]
  const raw = {}
  let sum = 0
  for (const k of keys) {
    const v = W[k] * Math.max(0, eTop[k] || 0)
    raw[k] = v
    sum += v
  }
  const out = {}
  for (const k of ['A', ...VIEWS]) out[k] = sum > 0 ? (raw[k] || 0) / sum : W[k]
  return out
}

/* 同步核心：路由 → 四通道 → z 融合 → 时间路由 → 显著性判定 */
function recallCore(sys, query, { topK = 12, sessionInjected = 0, rerank = null }, qv, t0 = nowMs(), extra = {}) {
  const qTerms = extra.qTerms || terms(query)
  const stat = getCorpusStats(sys)
  const exclude = extra.exclude || null

  // 本次查询真正可用的语义视图（池非空才算；Q 由 Curator 生成，可能尚未就绪）
  const views = VIEWS.filter((t) => sys[VIEW_POOL[t]] && sys[VIEW_POOL[t]].n)

  // ── 通道 A：词面（two-pass Okapi BM25，原始分；toks 供零分布复算 A 通道零分）──
  // v8.0 Token 记忆内核：A 通道默认走 token 空间匹配（MEMORY2_TOKEN_RECALL=0 可关闭退回 BM25），FTS 降级为兜底
  /* LOCAL PATCH (2026-11-25): A 路线 —— 先做语料级共现扩展，再把扩词并进 A 通道。
   * 扩词只进 A（词面）通道：它们的证据形态是"这个词在目标卡里出现过"，跟语义通道
   * 不是同一量纲，不能混进 S/E 的零分布；toks 会带上扩词，因此 A 的零分布是用**同一
   * 批查询词**拟合的（calibrate 拿的就是 chanA.toks）—— 口径不会被扩词悄悄改掉。 */
  const pmix = pmixExpand(sys, qTerms, stat)
  const qTermsA = pmix ? new Set([...qTerms, ...pmix.terms.keys()]) : qTerms
  const expW = pmix ? (t) => (pmix.terms.get(t) ?? 1) : null
  const chanA = process.env.MEMORY2_TOKEN_RECALL !== '0'
    ? channelToken(sys, qTermsA, topK, stat, exclude, true, pmix ? pmix.terms : null)
    : channelBM25(sys, qTermsA, topK, stat, exclude, true, expW)
  const toks = chanA.toks

  /* ── LOCAL PATCH (2026-11-25): Q 通道（生成式提问视图）──
   * 索引侧每张卡存 3~5 个“它能回答的问题”，读侧用 qMatchTokens() 分词后 FTS5 匹配。
   * Q 用查询内相对分（Q#1=1），不进入 A/S/E 的零分布与相关性配对 —— 它不是嵌入视图；
   * 这样问题库从 54 条长到 4,000+ 条时，目标卡的 Q 贡献不会被语料规模稀释。 */
  const chanQ = QVIEW_ON ? channelQ(sys, qTerms, topK, stat, exclude) : { hits: [], toks: [], kept: [], scores: [] }
  // LOCAL PATCH (2026-11-25): RQ 通道（真实问法索引，零模型）与 Q 并列、互不依赖
  const chanRQ = REALQ_ON ? channelRealQ(sys, qTerms, topK, stat, exclude) : { hits: [], toks: [], kept: [], scores: [] }

  // ── 在线零分布标定（A 与各语义视图各自的 μ,σ + 视图间相关性 ρ）──
  const null_ = calibrate(sys, query, qv, toks, stat, exclude)

  // ── 语义多视图检索（内容 / 原话锚点 / 生成式提问；Rocchio 触发条件也是 z）──
  const chan = channelVec(sys, qv, topK, null_, exclude, views)

  /* ── LOCAL PATCH (2026-11-23): m4 Rocchio 第二轮 —— 扩展查询重跑全通道 ──
   * A 第二轮改用 channelBM25（FTS 覆盖是 fact_tokens 的超集 —— m1.1 注释实测 25.6% 的
   * policy 卡没有 fact_tokens 行，token 通道对它们全盲；评测目标 #7433/#7482/#7323 正是此类）
   * 且 includePolicy=true：m1.1 的 hubness 顾虑只对「无差别向量相似」成立，扩展词是低 df
   * 区分词，词面命中是真实证据。扩展词权重 0.4×（闸②）。S/E 第二轮用扩展查询向量。
   * 零分布另拟（null2_）—— 两轮各自与同源零分布比，不混算（闸③的一半）。 */
  const policyN = Math.max(0, Math.floor(Number(process.env?.MEMORY2_POLICY_N) || 3))
  let rocA2 = null, rocChan2 = null, rocPolicy2 = null, null2_ = null
  if (extra.rocchio?.qv2 && extra.rocchio.expTerms?.length) {
    try {
      const expTerms = extra.rocchio.expTerms
      const expSet = new Set(expTerms)
      const wOf = (t) => (expSet.has(t) ? ROCCHIO_TERM_W : 1)
      const expQTerms = terms(extra.rocchio.expQuery)
      const rocDepth = Math.max(topK, ROCCHIO_FB_K)   // 第二轮取 deeper：topK=12 是注入预算，不是检索深度；目标卡要先进得了候选池才有证据可谈
      rocA2 = channelBM25(sys, expQTerms, rocDepth, stat, exclude, true, wOf, true, ROCCHIO_A2_MAXTOK)
      rocChan2 = channelVec(sys, extra.rocchio.qv2, rocDepth, null_, exclude, views)
      null2_ = calibrate(sys, extra.rocchio.expQuery, extra.rocchio.qv2, rocA2.toks, stat, exclude)
      rocPolicy2 = policyN > 0 ? channelPolicy(sys, expQTerms, policyN, stat) : []
    } catch { rocA2 = null; rocChan2 = null; rocPolicy2 = null; null2_ = null }   // 第二轮失败退回单轮
  }

  // 各通道最强证据的 z（探针只关心这个；正式路径还要用它做路由）
  const zTop = { A: chanA.hits.length ? zOf(chanA.hits[0].score, null_.A) : 0 }
  for (const t of views) zTop[t] = (chan[t] || []).length ? zOf(chan[t][0].score, null_[t]) : 0
  // ── 显著性门槛（必须在融合之前算出：它是证据的度量单位）──
  // 语料 m 张卡；要求"库内无答案时误注入 ≤ α" ⇒ 任一候选需通过 α/(m·p0) 的 Bonferroni 校正。
  // 门槛 z* = Φ⁻¹(1 - α/(m·p0))，随 m 按 √(2 ln m) 抬高 —— 这就是反漂移的那一项。
  const m = Math.max(1, stat.N)
  /* 理论门槛：Bonferroni 按**各自的检验单元**计数（A/S/Q 按卡数、E 按事件数），
   * 族系错误率就是 α —— 不必再按通道数分摊（那是松的并集界）。 */
  function theoryOf(n, tag) {
    if (n.k < K_MIN) return Infinity   // 尾部测不得：该通道不能单独支撑注入
    const mm = tag === 'E' ? Math.max(1, stat.spanN || m) : m
    /* p0 的下界：Laplace 接续律 1/(mm+2) —— "看了 mm 个单元一个都没命中"时，命中概率的
     * 无信息估计。⚠ 这里原本写成 1/(CALIB_N0+2)：那是**抽样预算**（64）留下的分辨率，
     * 是测量仪器的刻度，却被当成被测量的物理常量写进了判定式 —— 仪器换了数就该变？
     * 全群标定后，分辨率只由**实际看了多少个检验单元** mm 决定，与任何预算无关。 */
    return invTStudentTail(CALIB_ALPHA / (mm * Math.max(n.p0, 1 / (mm + 2))), n.k - 1)
  }
  if (extra.probe) {
    // 漂移哨兵探针：只取"目标剔除后最强似是而非证据"的分通道 z 与**理论门槛**，不走融合/注入。
    // 探针要测的是 r = z / z*_理论 —— 即"真实证据比理论预期强多少倍"这个无量纲量，
    // 而不是 z 本身（z 的量纲随通道、语料、模型变，不可跨查询聚合）。
    const pk = { A: null_.A.k }
    const pt = { A: theoryOf(null_.A, 'A') }
    for (const t of views) { pk[t] = null_[t].k; pt[t] = theoryOf(null_[t], t) }
    return { hits: [], injection: '', latencyMs: nowMs() - t0, abstain: true, probeZ: zTop, probeK: pk, probeThr: pt }
  }
  /* 尾部校正因子 r*_c（漂移哨兵逐通道实测）：理论门槛假设"零分布的连续部分近似正态"，
   * 真实分布可能更厚尾 ⇒ 把实测的偏离倍数逐通道乘回去。
   * 族系错误率：每通道 P(r_c > r*_c) ≤ 1/(n+1) = 1/60，三通道并集 ≤ 3/60 = 5% ✓。 */
  const rhoStar = readProbeRho(sys)   // 一个数：决策统计量 T 的 conformal 分位数（见该函数注释）
  const thr = { A: theoryOf(null_.A, 'A') * rhoStar }
  const eTop = { A: thr.A === Infinity ? Math.LN2 : evOf(zTop.A, thr.A) }
  for (const t of VIEWS) {
    thr[t] = theoryOf(null_[t], t) * rhoStar
    eTop[t] = thr[t] === Infinity ? Math.LN2 : evOf(zTop[t] || 0, thr[t])
  }
  
  /* m4：第二轮自己的显著性门槛（与 thr 同式，零分布换成本轮的 null2_）。
   * 闸③的另一半：第二轮证据的 z 与门槛都来自本轮自己的零分布；跨轮只在
   * 「证据单位 = 显著性门槛的倍数」这个量纲上融合（evOf 的既有思想）。 */
  const thr2 = {}
  if (null2_) {
    thr2.A = theoryOf(null2_.A, 'A') * rhoStar
    for (const t of VIEWS) thr2[t] = theoryOf(null2_[t], t) * rhoStar
  }

  /* v6.1 试过、当轮解除武装的一根杠杆（留着账单，别再来一遍）：
   *   "A 通道分总体定门槛"——断言卡与逐字卡各估一条零分布、各按自己总体数做 Bonferroni。
   *   想法对（两类词面行为确实不同），但**测不出来**：门里 M5 臂（popOf 一律返回 null）
   *   甲注入 99.4 与开着完全相同；记分台 1-query 的 ±0.2 抖动是噪声。原因写在
   *   calibrate 里：分总体之后每份样本常常 k<K_MIN ⇒ popOf 退回总门槛，等于没改。
   *   代价却是每问多两次 fitNull（p50 10→11ms）。⇒ 撤销。要复活它得先解决样本切分。 */

  /* ── 第一级：事件识别（v5 两级检索）────────────────────────────────────────
   * ⚠ 关键教训（v5 实测）：**异质证据不可相加**。
   *   16 条非 rank1 案例逐条核对，目标卡的原话锚点 z 全部高于 #1（5.96 vs 3.06、
   *   5.38 vs 3.63 …），而 #1 靠"弱 E + 强 S"两份证据累加翻盘。根因是 E 与 S 回答的
   *   是**不同层级的问题**：
   *       E  = 查询 × 用户当时的原话 → "用户是不是在提起**这件事**"（事件识别）
   *       S/A/Q = 查询 × 卡片内容   → "这张卡的**内容**贴不贴合"（内容匹配）
   *   把两者加权相加，等于让内容贴合度去干扰事件识别 —— 于是"语义最像的那张卡"压过
   *   "确实是那件事的那张卡"。实测：事件级 argmax(z_E) 命中目标事件 0.944，
   *   而当前加权和的 rank1 只有 0.704。
   *
   * 正解是**两级决策**（而非多通道加权和）：先识别事件，再在事件内选卡。
   * 事件级证据天然成立：同一 turn 的姐妹卡共享同一条来源原话嵌入 ⇒ E 在事件内是常数，
   * 它**本来就是事件级量**，把它当成"每张卡各有一份独立证据"是重复计数错误。
   *
   * 是否走事件级由**测量**路由（不是开关参数）：比较两级的判别力
   *       r_事件 = z_E_best / thr.E        r_内容 = max_{A,S,Q} zTop/thr
   * 都以各自的显著性门槛为单位 ⇒ 跨层可比（同 evOf 的量纲思想）。谁的证据更强就听谁的：
   *   · "上次说的那个实验室项目那件事" → 事件证据强 → 事件级主导；
   *   · "项目里 maxTokens 怎么配" → 内容证据强 → 内容级主导。
   * 比值比较 ⇒ 与语料规模、嵌入模型、领域全部无关（零漂移）。
   * 弃权判定不参与此路由 —— 排序怎么排是排序，显著性门槛照旧独立把关。 */
  const spanZ = new Map()
  let zEbest = -Infinity, spanBestKey = null
  if (chan.spanMax && views.includes('E')) {
    for (const [k, s] of chan.spanMax) {
      const z = zOf(s, null_.E)
      spanZ.set(k, z)
      if (z > zEbest) { zEbest = z; spanBestKey = k }
    }
  }
  /* ── 绝对同事件匹配（v6.0 新增的独立许可）──────────────────────────────
   * z 空间里 E 通道被自己的零分布压死了：全群 5285 个事件各取 max-over-windows，
   * 这个统计量的尾部本来就厚 ⇒ 真命中的 z 只有 0.8，而门槛 7~9 —— 于是"库里明明有
   * 这句话"这件最硬的事，在 z 体系里几乎发不出声。这正是"排得上来却不开口"的主因。
   * 换个统计量看同一件事：原始余弦的**绝对值**。实测（bin/diag-abs-match.mjs，arm4，
   * active 3897）三方分布完全分开：
   *      甲 原话 n=120：p05=0.888 p25=0.932 p50=0.948，且 argmax 就是目标 turn 占 83.3%
   *      乙 改写 n=120：p05=0.797 p50=0.919
   *      丁 域外 n=40 ：**max=0.574** p50=0.514
   * 正例的 5% 分位与域外的最大值之间隔着 **0.22 的余弦空带**（0.797 vs 0.574）——
   * 这不是调出来的阈值，是两侧根本不在同一个分布上。取 0.80：离域外上界留 0.226 的余量，
   * 覆盖甲 89.2%／乙 73.3%。
   * ⚠ 许可的作用域被严格限死：**只能让"已经排在注入榜上、且属于被认定那一事件"的卡说话**，
   * 它不引入任何新内容、不改排序（排序归排序、许可归许可，与 lexDim/said 两道判据同族）。
   * 域外漏口由 bin/verify-abstain.mjs 的丁臂每轮复测，涨了就会红。 */
  /* 门槛＝0.68，**由测量定**（v6.3，2026-09-28；旧值 0.75 是手调的，是全站最后一个手调常数）。
   * 依据一（`bin/probe-abs-bar.mjs` 六档行为级扫描，同一份臂、同一批题、父进程逐值改源码＋finally 还原）：
   *   丁 域外误注入对门槛**完全不敏感** —— 0.68/0.70/0.72/0.74/0.75/0.78/0.82 一路都是 **1.5%**，
     ⇒ "把门槛抬高能挡住域外"这句旧话不成立：域外是被**零分布门槛 + 词面孤证判据**挡住的，从来不是这条。
   *   而正例侧一直在付钱：乙 开口率 0.68→100／0.72→99.6／0.75→99.2／0.82→96.9（甲除 0.82 外恒 100）。
   *   精确率与各 top-k 只在 1 题粒度上抖（0.75→0.68：精确率 97.6→97.5、乙会话 top5 −0.2，都是 1/480 的步子）。
   * 依据二（该取哪一档）：丁 域外 n=200 的"全库最强锚点原始余弦"观测上界是 **0.663**，
   *   甲 n=480 的正例分布 p05 在 0.8 以上 ⇒ 0.68 ＝**噪声上界 + 0.017 余量**，是能自证的最小一档。
   *   再往上抬只买到弃权，买不到任何被量出来的误差减少。
   * 代价（记账，不许只看收益）：LOO 同风格群（整体删掉 8 个会话后拿其原话提问）许可开口 52.9%→**74.2%**。
     这条为什么仍判可接受：`bin/probe-license-margins.mjs` 量到那群与真命中**同分布**
   *   （raw−b_E 中位 0.428 vs 0.430；0.82 档也还有 50.8%）——它是同一人同一批项目的**合法跨会话联想**，
   *   不是虚构记忆；且注入块本身带"跨会话记忆（自动召回，可能不完整）"的自标注。
   *   ⇒ LOO 不作判据轴，只作诊断；但这笔账要留在这里，将来谁改这条都得看见它。
 * 复核：门（`bin/verify-abstain.mjs` 四臂）在 0.68 下 ①1.5% ②甲注入 100% ③甲 top5 99.8%，
 *   M1→53% 红／M3→top5 97.3% 红／M4→甲注入 86.9% 红；20 轴表 18✅/2＝/0❌（`reports/score-arm7-bar068.json`）。
 *
 * ⚠⭐ 2026-09-30 活库事故，0.68 → 0.82（复测取六档扫描里量过的那一档）：
 *   真实用户问「刚才电脑关机重启了 查是为什么 什么进程异常多」，被许可到 2026-08 上旬一句
 *   抱怨后台进程的原话卡（session-158cc823:485，卡 2430），单条注入 [L]。
 *   四个语义通道**全负**（S top≈−0.07、E top≈−0.06 = "库里没有这件事"）、丁臂闸全部正确弃权，
 *   开口的只有这条许可——licRaw 0.689，恰好压过旧线 0.017。
 *   根因：0.663 的"域外上界"量在**合成域外题**上（网球/周报/股市…），而真实硬负例是**同一用户
 *   同一注册语域、话题相邻**（进程/电脑/开关机）的话 —— 活库实测它到 0.689，真域外 0.50~0.64
 *   （股市句已到 0.640，离旧线只剩 0.04），空带假设在活库上不成立。
 *   而正例侧余量纹丝不动：甲活库逐字回头问 n=30 min=0.871/p05=0.891/median=0.942，
 *   系统注释引用的真实许可案例全在 0.93+。0.82 = 硬负例上界 +0.13、甲 p05 −0.07，
 *   代价按 v6.3 六档扫描记账：乙开口 100→96.9，LOO 同风格群 52.9→50.8（仍未超旧账）。 */
const ABS_EVENT_MATCH = 0.82
  /* 原始余弦在这里**不算**，留到许可判定处算（那时候选池已经建好）：
   * 取证 bin/diag-license-keys.mjs 显示"全局 argmax 事件"经常是说不出来的那个事件
   * （它的卡一张都不在榜上，或者干脆是另一个会话里逐字重复的任务书拷贝）。 */
  const rOf = (t) => (thr[t] === Infinity ? 0 : (zTop[t] || 0) / thr[t])
  let rContent = rOf('A')
  for (const t of views) if (t !== 'E') rContent = Math.max(rContent, rOf(t))
  const rEvent = thr.E === Infinity || zEbest === -Infinity ? 0 : zEbest / thr.E
  // 路由判据只有一条：**哪一级的证据更强就听哪一级**（r 以各自显著性门槛为单位 ⇒ 跨层可比）。
  // ⚠ 试过加"事件级还必须自身显著（r_事件 ≥ 1）"这一条，实测反而更差（0.9547 vs 0.9627）：
  //   门槛是给**弃权判定**用的（那是一个"要不要说话"的假设检验），而这里是"两种排序
  //   听谁的"—— 后者是相对比较，不需要绝对显著性。把绝对门槛搬到相对比较上，
  //   等于用"该不该说话"的标准去卡"怎么排"，会漏掉大量事件证据确实更强的查询。
  const eventMode = rEvent > rContent && spanZ.size > 0

  // ── 通道 C：关联（图扩散；种子取各直接通道的命中，种子强度换算到 r 后才可比）──
  const seeds = [...chanA.hits.map((h) => ({ ...h, score: evOf(zOf(h.score, null_.A), thr.A) }))]
  for (const t of views) seeds.push(...(chan[t] || []).map((h) => ({ ...h, score: evOf(zOf(h.score, null_[t]), thr[t]) })))
  const chanC = channelGraph(sys, seeds, topK, exclude)

  // ── LOCAL PATCH (2026-11-23): m1.1 policy 常驻通道 ──
  // policy 是规则卡，在向量空间跟什么都像（hubness 实测），已整类退出 A/S/E/C 相似度竞争；
  // 改由这条**词面**通道单独取 top-N，作为"常驻上下文"返回（r.policyHits / hits 尾部）
  // 并恒定带进注入的"稳定画像"节。它不参与显著性判定，也不把 abstain 拉起来以外的排序。
  // （policyN 已上移到 m4 第二轮块之前：第二轮 P 通道也要用）
  const policyHits = policyN > 0 ? channelPolicy(sys, qTerms, policyN, stat) : []
  /* m4：P 通道两轮按分融合（α=1 原始 + β 扩展）—— 扩展词命中 policy 目标卡时
   * 把它带进「稳定画像」常驻上下文（P 不参与显著性判定，只影响常驻携带与弃权）。 */
  let policyHitsFused = policyHits
  if (rocPolicy2?.length) {
    const pm = new Map()
    for (const h of policyHits) pm.set(h.fact.id, { h, s: h.score })
    for (const h of rocPolicy2) {
      const e = pm.get(h.fact.id)
      if (e) e.s += ROCCHIO_BETA * h.score
      else pm.set(h.fact.id, { h, s: ROCCHIO_BETA * h.score })
    }
    policyHitsFused = [...pm.values()].sort((a, b) => b.s - a.s).slice(0, policyN).map((e) => ({ ...e.h, score: e.s }))
  }

  // ── 分数级融合（保强度，非排名投票；单位 = 显著性门槛的倍数）──
  const w = routeWeights(eTop, views)
  const pool = new Map()
  const add = (list, tag, n, weight) => {
    const top = list.length ? list[0].score : 0
    for (const h of list) {
      // LOCAL PATCH (2026-11-23): m1.1 —— policy 整类退出相似度竞争（兜底；各通道 SQL 已滤）
      if (h.fact?.kind === 'policy') continue
      const z = zOf(h.score, n)
      if (z <= 0) continue // 低于零分布均值的候选没有证据价值
      const cur = pool.get(h.fact.id) || { fact: h.fact, score: 0, parts: {}, c: {}, channels: [], why: [] }
      // 门槛无穷 = 该通道零分布样本不足、尾部不可测 → 不以 z 参与排序（z 此时是假的），
      // 退化为"本查询内的相对覆盖度"，量级封在 ln2 以下（即永远够不到显著性）。
      const c = weight * (thr[tag] === Infinity ? Math.LN2 * (top > 0 ? h.score / top : 0) : evOf(z, thr[tag]))
      cur.score += c
      cur.c[tag] = c
      cur.parts[tag] = z
      cur.channels.push(tag)
      cur.why.push(h.why)
      pool.set(h.fact.id, cur)
    }
  }
  add(chanA.hits, 'A', null_.A, w.A)
  for (const t of views) add(chan[t] || [], t, null_[t], w[t])
  /* Q 单独 add：不走 add() 的 policy 过滤 —— policy/抽象卡正是本视图要救的对象；
   * 也不进 passDirect（见下方），所以它只改排序，不单独支撑注入。 */
  if (QVIEW_ON && chanQ.hits.length) {
    /* Q 用**查询内相对分**（Q#1 = 1.0），不做跨语料零分布标定。
     * 理由：Q 是词面通道，分数尺度随“问题库大小”漂移；把它塞进 A/S/E 的
     * z/门槛体系会让 4,000 条问题时的贡献缩到 0.02（实测），目标卡救不回来。
     * 相对分只回答“在这次 Q 命中的卡里，它有多强”，与库规模无关。
     * 上限 = 1.2 × 0.5 × ln2 ≈ 0.416，与基线 top1（0.2~0.4）同量级。 */
    const topQ = chanQ.hits[0].score || 1
    for (const h of chanQ.hits.slice(0, Q_TOP_N)) {
      if (!h.fact?.id) continue
      const rel = topQ > 0 ? h.score / topQ : 0
      const c = Q_WEIGHT * Q_SCALE * Math.LN2 * rel
      if (!(c > 0)) continue
      const cur = pool.get(h.fact.id) || { fact: h.fact, score: 0, parts: {}, c: {}, channels: [], why: [] }
      cur.score += c
      cur.c.Q = (cur.c.Q || 0) + c
      cur.parts.Q = rel
      cur.channels.push('Q')
      cur.why.push(h.why)
      pool.set(h.fact.id, cur)
    }
  }
  /* LOCAL PATCH (2026-11-25): RQ 融合 —— 与 Q 同纪律（查询内相对分、不参与 abstain），
   * 权重独立（MEMORY2_RQ_WEIGHT，默认 1.2）便于两条路线同尺对照。 */
  if (REALQ_ON && chanRQ.hits.length) {
    const topRQ = chanRQ.hits[0].score || 1
    for (const h of chanRQ.hits.slice(0, RQ_TOP_N)) {
      if (!h.fact?.id) continue
      const rel = topRQ > 0 ? h.score / topRQ : 0
      const c = RQ_WEIGHT * RQ_SCALE * Math.LN2 * rel
      if (!(c > 0)) continue
      const cur = pool.get(h.fact.id) || { fact: h.fact, score: 0, parts: {}, c: {}, channels: [], why: [] }
      cur.score += c
      cur.c.RQ = (cur.c.RQ || 0) + c
      cur.parts.RQ = rel
      cur.channels.push('RQ')
      cur.why.push(h.why)
      pool.set(h.fact.id, cur)
    }
  }
  /* ── LOCAL PATCH (2026-11-23): m4 Rocchio 证据融合（α=1 原始 + β=0.75 扩展，按 fact 去重）──
   * 每轮的 z 用**自己那轮**的零分布、e 用自己那轮的门槛（thr2），跨轮按 β 加权累加 ——
   * 融合发生在「显著性门槛的倍数」这个跨轮可比的量纲上，不是混原始分。
   * 与 add() 的两点差别：① 不滤 policy（第二轮词面重入池是本次的设计目的）；
   * ② round-2 的 z 记进 parts2（门槛判定用 parts2 对 thr2），不动 round-1 的 parts。 */
  const addR = (list, tag, n2, thr2v, weight) => {
    const top = list.length ? list[0].score : 0
    for (const h of list) {
      if (!h.fact?.id) continue
      // （反馈集排除实验过判负：Q6/Q8 的目标本身就在反馈集里，排除它们=删掉自己唯一的第二轮证据；
      //  自我实现由「扩展词 0.4× + β=0.75 + 第二轮自己的零分布」三道闸压住，实测不失控 —— 见报告）
      const z = zOf(h.score, n2)
      if (z <= 0) continue   // 低于本轮零分布均值的候选没有证据价值（与 add 同纪律）
      const cur = pool.get(h.fact.id) || { fact: h.fact, score: 0, parts: {}, parts2: {}, c: {}, channels: [], why: [] }
      if (!cur.parts2) cur.parts2 = {}
      const c = ROCCHIO_BETA * weight * (thr2v === Infinity ? Math.LN2 * (top > 0 ? h.score / top : 0) : evOf(z, thr2v))
      cur.score += c
      cur.c[tag] = (cur.c[tag] || 0) + c
      cur.parts2[tag] = Math.max(cur.parts2[tag] || 0, z)
      cur.channels.push(tag)
      cur.why.push(h.why)
      pool.set(h.fact.id, cur)
    }
  }
  if (rocA2 && null2_) addR(rocA2.hits, 'A', null2_.A, thr2.A, w.A)
  if (rocChan2 && null2_) for (const t of views) addR(rocChan2[t] || [], t, null2_[t], thr2[t], w[t])
  // C 是二阶间接证据：不是独立证据，只是"佐证"。
  // ⚠ 教训：此前按 `score += W.C·rel` 直接加分，最大 0.5 —— 比任何单个直接通道的
  // 贡献（w·e ≈ 0.25）还大，等于让图扩散凭空造分、压过真实命中。
  // 正确形态是**乘性放大**：关联只能放大已有的直接证据，不能无中生有。
  const cMax = chanC.hits.length ? chanC.hits[0].score : 1
  for (const h of chanC.hits) {
    const rel = cMax > 0 ? h.score / cMax : 0
    const cur = pool.get(h.fact.id)
    if (cur) { cur.score *= 1 + W.C * rel; cur.parts.C = rel; cur.channels.push('C'); cur.why.push(h.why) }
  }
  let fused = [...pool.values()]
  /* m4 诊断（env 开关，生产零开销）：MEMORY2_DIAG_ID=<factId> 时回报该卡的逐通道证据 */
  const diagId = Number(process.env?.MEMORY2_DIAG_ID) || 0
  if (diagId) {
    const d = pool.get(diagId)
    console.error(`[m4-diag] tgt=${diagId} inPool=${!!d} score=${d?.score?.toFixed(4)} parts=${JSON.stringify(d?.parts)} parts2=${JSON.stringify(d?.parts2 || {})} c=${JSON.stringify(d?.c)} ch=${JSON.stringify(d?.channels)}`)
  }

  // ── 语义多视图去重复计数 ──
  // S（内容）/ E（来源原话）/ Q（生成式提问）是**同一个嵌入空间**里的文档视图，它们的
  // 分数是相关证据而非独立证据：直接相加等于把同一份证据算 N 遍（实测：两条中等匹配
  // 累加 0.36，压过原话锚点单通道的 0.307 —— 换了个马甲的"多票压单票"）。
  // 相关证据的正确合并是 max + (1-ρ⁺)·其余：ρ=1 完全重合则只取最强的一份，
  // ρ=0 独立则完全相加。ρ 由本查询的配对抽样实测（见 calibrate.rho），取最大两两相关
  // —— 越相关越不该重复计数，取最保守的那个。
  const rho = views.length > 1 ? Math.max(0, null_.rho ?? 1) : 0
  if (rho > 0) {
    for (const h of fused) {
      let sum = 0, mx = 0
      for (const t of views) {
        const c = h.c?.[t] ?? 0
        if (c > 0) { sum += c; if (c > mx) mx = c }
      }
      if (sum > 0) h.score -= rho * (sum - mx)
    }
  }

  // 强度乘子：遗忘动力学参与最终排序（v2 既有设计，不改）
  const now = nowMs()
  for (const h of fused) h.score *= 0.7 + 0.3 * Math.min(1, effectiveStrength(h.fact, now))

  // LOCAL PATCH (2026-11-23): m1 —— kind 加权（乘在融合分上，跨 kind 重排；通道内相对序不变）。
  // 依据见文件头 KIND_WEIGHT_DEFAULT 处的实测账。policy 不在此列：它已整类退出检索池（m1.1）。
  for (const h of fused) {
    const wk = KIND_WEIGHT[h.fact?.kind]
    if (wk != null && wk !== 1) h.score *= wk
  }

  // ── 时间路由：带时间限定词的查询，窗外卡彻底出局 ──
  const tw = parseTimeWindow(query)
  if (tw && fused.length) {
    fused = fused.filter((h) => {
      const et = h.fact.event_time
      return et != null && et >= tw.from && et <= tw.to
    })
  }
  fused.sort((a, b) => b.score - a.score)
  /* （折叠不在这里做：放在候选池会把 @5 判据一起削掉，实测见 buildInjection 那段） */
  /* ⚠ 注入许可的判据域 = **全候选池**，不是截断后的 topK（v6.0）。
   * 下面显著性判定的注释写的是"任一候选在任一直接通道达到门槛，即可注入"，
   * 但实现原先在 `slice(0, topK)` 之后才筛 —— 于是在 S 排第 1、在融合榜上排第 20 的强证据
   * 根本进不了判定。实测账单：甲类 top5 命中 95% 而注入只有 57%（"排得上来说不出"）。
   * 截断只该作用于**展示/注入的内容**，不该作用于"有没有证据"这一问。
   * 时间窗过滤在上面已经作用到 fused 整体，所以 preSlice 也在窗内 ⇒ 不会放大域外漏口。 */
  const decisionPool = fused
  fused = fused.slice(0, topK)

  /* ── 第二级：事件级提名（两段式 = 内容召回 → 事件提名头名）──────────────────
   * ⚠ 教训（v5 实测，两步）：
   *   ① 对整个池做事件级全排序 → 事件识别一错（G2 片段查询约 46% 错），正确事件整组
   *      沉底，R@5 掉 6 个点；
   *   ② 改成两段式（只在内容召回的 topK 内重排）→ R@5 仍掉，因为把**整组**卡提到前面
   *      会把正确卡从第 2 位挤到第 6 位。
   * 根因是**证据的支撑力有限**：一次事件识别的结论（"用户提起的是这件事"）只够支撑
   * **一个名额**。它证明不了"这个事件的每张卡都该排在别的事件之前" —— 那是把一份
   * 证据外推成 N 份结论。多占的位置必须由卡级证据逐个证明（这是内容层的职责）。
   * 于是事件级的正确形态是**提名**：把识别到的事件里卡级最强的一张提到头名，
   * 其余位置仍由内容级竞争。识别对了 → rank1 命中；识别错了 → 只损失 1 个位置，
   * 正确卡顶多从第 2 落到第 3，R@5 不受影响。 */
  if (eventMode && sys._spanOf) {
    let bi = -1, bz = -Infinity
    for (let i = 0; i < fused.length; i++) {
      const k = sys._spanOf.get(fused[i].fact.id)
      if (k == null) continue
      const z = spanZ.get(k)
      if (z != null && z > bz) { bz = z; bi = i }
    }
    if (bi > 0) { const h = fused.splice(bi, 1)[0]; fused.unshift(h) }
  }
  for (const h of fused) h.channels = [...new Set(h.channels)].join('+')

  // ── 显著性判定：任一候选在任一直接通道上达到门槛，即可注入 ──
  // 直接证据必须来自 A/S/E 之一（C 只扩展不支撑）
  /* v6.0 曾在这里加过一道"证据类型"闸：**词面孤证要开口，语义侧至少不能反证**（某个视图 z > 零分布均值）。
   * 它的来历（bin/probe-ood.mjs 逐条取证）：补全逐字层之后丁类漏口从 5% 涨到 12.5%，**5/5 条泄漏同一个签名**
   * —— zTop.A 6.0~9.3 过门槛，而 S/E/Q 全为负（−0.38~−1.5）：三个语义视图一致说"库里没有这件事"，
   * 只有词面说像。放行的卡既有 said 也有 did（事件摘要卡一两百字自然语言，跟任何问题都共享"注意/要求/学习"）。
   * v6.6 扫过它的强度：抬到 1σ/2σ/3σ/半个门槛 ⇒ 零收益；整条拔掉 ⇒ 丁 2.5%→8.0%（多漏 11 条），
   * 当时它是合并臂上最强的一道纪律闸（门里 M6 永久盯着）。
   * **v7.0 把这道闸撤了，原因是因果链闭合而不是它变松了**：那 11 条漏口的支撑票来自生成式模型生的重复卡
   * —— LLM 补抽取/事件摘要往内容池里加了 1688 张断言式卡，正是这批卡造出了"词面像、语义不为负"的假签名。
   * 零模型臂（arm12，从零重建）上拔掉整条闸的配对读数：**20 轴质量项 0 差异**
   * （reports/score-sup-0.json vs reports/score-sup-off.json，逐字段；丁 0.5% 两边一样，`bin/diff-panels.mjs`）。
   * ⇒ 闸失去了对象，按"不留测不出差别的分支"这条纪律撤除；它的历史账单留在上面这几行里。
   * 若将来语料又长出同类重复卡，M1/M3/M4 三支臂会先红，那时再按当轮配对数决定要不要把闸装回来。 */
  const passDirect = (h) => {
    for (const t of views) if ((h.parts[t] ?? 0) >= thr[t]) return true
    if ((h.parts.A ?? 0) >= thr.A) return true
    if (thr2 && h.parts2) {   // m4：第二轮证据过**自己那轮**的门槛同样算直接证据
      for (const t of views) if ((h.parts2[t] ?? 0) >= thr2[t]) return true
      if ((h.parts2.A ?? 0) >= thr2.A) return true
    }
    return false
  }
  let direct = decisionPool.filter(passDirect)

  // ── 词面维度判据（结构性，与规模无关）──
  // 有效词面维度 < 2：查询与库"只有一个词对得上"。此时 A 通道的"显著"是**假显著** ——
  // 它的零分布零膨胀、条件分布极紧，任何命中都会被放大成天文数字的 z，而"什么"这类
  // 泛词在本库里 DF 极低只是语料体裁的假象，并不代表主题区分度。
  // 证据维度不足以建立主题对应时，词面孤证不能单独支撑注入，必须由 S/E 自己过显著性门槛。
  // 判据是"维度数 < 2"而非某个拟合比率：一条信息维度撑不起主题对应，这是结构性事实。
  if (qv !== null && chanA.kept.length < 2) {
    direct = direct.filter((h) => {
      for (const t of views) if ((h.parts[t] ?? 0) >= thr[t]) return true
      if (thr2 && h.parts2) for (const t of views) if ((h.parts2[t] ?? 0) >= thr2[t]) return true   // m4
      return false
    })
  }
  /* ── 原话卡（predicate='said'）的证据类型判据（结构性，与上面 lexDim 同族）────
   *
   * 为什么需要：原话卡是**用户自己的整段话**（≤200 字口语），而断言卡是一句压缩过的
   * 陈述。两者的词面行为完全不同，而 A 通道是 BM25 —— 它**没有 b_j 通用度中心化**
   * （只有 S/E 有），hubness 全靠 IDF 压。长口语文档与任何提问都共享大量通用双字
   * （"需要""注意""怎么""什么"），于是"两个文档有共同的词"会被 z 放大成"这是同一条记忆"。
   *
   * 实测（bin/probe-ood.mjs，40 条域外查询）：
   *   「网球发球教学需要注意什么」 zTop = {A:9.59, S:−1.07, E:−1.02, Q:−1.07}
   *   语义三通道**全为负**（= 正确地判定"库里没有这件事"），放行的是 A 通道，
   *   命中「原话：全部做完 让你拥有这些能力 … 这也是你的t省token**需要注意**的」。
   *   甲类（查询=用户原话）当时 95.8%，但丙+丁误注入 5.0% → 23.8%。
   *   同一份数据下，若把原话卡整个剔出 A 通道，误注入回到 0% 而甲类掉到 85.0%
   *   —— 说明 A 通道那部分收益是真的，丢不得。
   *
   * 判据不是阈值，是**证据类型**：A 通道回答的是"这两个文档有没有共同的词"，
   * S/E/Q 回答的是"内容/事件是不是这一件"。对断言卡，"有共同的词"加上高 IDF 大致
   * 意味着同一件事；对 200 字口语，它主要意味着"都是汉语"。所以：
   *   **原话卡不得以 A 通道的词面证据单独支撑注入**，必须有一个语义视图（S/E/Q）
   *   同时过门槛 —— 也就是"确实是在提起这件事"被独立地证明一次。
   * 这与 lexDim 判据同族：都是"某一类证据在缺少另一维度时不许单独定案"，
   * 都是结构性的、没有拟合出来的数。
   *
   * ⚠ 只影响**是否注入**，不影响排序：fused（→ r.hits）在此之前已排好，甲类的
   *   命中口径完全不受影响。这与"降门限提召回"正好相反 —— 它只会让系统更沉默。 */
  direct = direct.filter((h) => {
    if (h.fact?.predicate !== 'said') return true
    for (const t of views) if ((h.parts[t] ?? 0) >= thr[t]) return true
    if (thr2 && h.parts2) for (const t of views) if ((h.parts2[t] ?? 0) >= thr2[t]) return true   // m4
    return false
  })
  /* 绝对同事件许可：z 全库弃权、但原始余弦证明"这就是库里的同一件事"时，允许开口
   * （仅限注入榜上本来就属于该事件的卡 —— 见上方定义处的作用域限定）。 */
  /* 绝对同事件许可（v6.0 改版：许可**驱动检索**，不再只是"能不能开口"）
   *
   * 许可事件 = **选池里"有现行卡可说"的那些事件**中原始余弦最大的一个。
   * 为什么不是全库 argmax（旧版）：bin/diag-license-keys.mjs 在 arm6 上逐条取证，两类题被身份错位打死：
   *   ① 全库 argmax 就是目标事件，但它那张卡根本不在榜上（榜前十五全是别的会话）⇒ 旧许可要求
   *      "该事件的卡必须已经在榜"这条自我约束永远满足不了，于是原始余弦 0.931 已过线却弃权；
   *   ② harness 的任务书在几十个会话里**逐字重复** ⇒ 全库 argmax 常常命中另一个会话的那份拷贝，
   *      它的卡不在榜上，而榜上第 1 名正是本题自己的原话卡（0.938）——也被同一个自我约束打死。
   * 定义改成"在能说的那件事里挑最像的"之后两类都自然解，且约束更强了：**开口必须说这件事**，
   * 所以许可时如果该事件的最好一张卡不在 topK 榜上，就把它插回头部（否则注入里没有它 = 白许可）。
   *
   * ⚠ spanMax 存的是**扣过 b_E** 的分（vecScores: c.e = max cos − biasE），必须按事件把 b_E 加回去
   *   还原成原始余弦，才与 bin/diag-abs-match.mjs 的门槛同量纲 —— 第一版没加回来，许可静默失效，
   *   三臂数字与没写时一字不差；现在由 verify-abstain 的 M4 臂（门槛抬到 2.0）逼红它。
   * 门槛 0.75 的依据（域外 n=200 观测上界 0.663，甲 p05=0.888／乙 p05=0.811）见 v6.0 §L6。 */
  let licKey = null, licRaw = -Infinity
  const licensedCandidates = new Set()
  if (views.includes('E') && chan.spanMax && sys._anchorPool) {
    const apool = sys._anchorPool
    for (const [k, s] of chan.spanMax) {
      const i = apool.idx.get(k)
      if (i == null) continue
      const raw = s + (sys._biasE?.[i] ?? 0)
      if (raw > licRaw) { licRaw = raw; licKey = k }
    }
  }
  const absLicense = licKey != null && licRaw >= ABS_EVENT_MATCH
  if (absLicense) {
    const evCards = new Set(sys._spanCards?.get(licKey) || [])
    let best = fused.find((h) => evCards.has(h.fact.id))
    if (!best) best = decisionPool.filter((h) => evCards.has(h.fact.id)).sort((a, b) => b.score - a.score)[0]
    if (!best && evCards.size) {
      /* 许可驱动检索（v6.1 收口最后 1.2~1.7 个点用的就是这一步）：
       * 有些原话是**逐字模板**（"你在执行任务图中的一个节点…"在几十个会话里重复），
       * 它的孪生卡把本会话这张挤到候选池 48 名开外 ⇒ 榜单里没有它能说的话。
       * 旧许可因此自我否决（要求"该事件的卡必须已经在榜"）——那就是"证据在场但说不出"。
       * 现在直接把这件事最强的一张现行卡取回来放榜首：许可说的一定是**这句话本身**，
       * 不是邻近轮次。域外不会因此漏口：余弦要先过 0.75（域外 n=200 观测上界 0.663）。 */
      const row = stmt(sys, 'absLicFact', `
        SELECT f.id, f.content, f.kind, f.scope, f.strength, f.event_time, f.last_touch, f.op, f.keywords, f.predicate, f.superseded_by
        FROM facts f WHERE f.status='active' AND f.superseded_by IS NULL AND f.kind != 'policy'
          AND f.id IN (SELECT value FROM json_each(?)) ORDER BY f.strength DESC LIMIT 1
      `).get(JSON.stringify([...evCards]))
      if (row) best = { fact: row, score: Infinity, parts: {}, c: {}, channels: ['L'], why: ['绝对同事件许可'] }
    }
    if (best) {
      // LOCAL FIX (2026-10-21): at===0 时原来不 splice 却仍 unshift ⇒ 榜首重复一条。
      // 子 agent 实测 200 条查询里 176 个重复槽（11%），88% 的查询受影响。
      const at = fused.indexOf(best)
      if (at >= 0) fused.splice(at, 1)
      else best.channels = 'L'
      fused.unshift(best)
      if (fused.length > topK) fused.pop()
      licensedCandidates.add(best.fact.id)
      best.licensed = licKey
    }
  }
  /* ── 实体逐字许可（默认开；M2_ENTL=0 关掉，形状轴用它证明这根杆拖着 丙 那一列）──────
   * 只在"别的许可都不成立"时才试：`!direct.length && !absLicense` ⇒ 不给已经开口的题加塞，
   * 只把"身份级证据在场却被余弦线拦下"那一格救回来。
   * **许可驱动检索**（与 absLicense 同族）：候选池里没有也没关系——按组件 AND 走 FTS 索引
   * （`"sessions" AND "v3" AND "sqlite"`，快），再在返回的行上用 JS 核**整串逐字**（准），
   * 取最强的一张插回榜首。第一版只在候选池里找 ⇒ 丙 那一格候选池里根本没有它，白许可。 */
  let entLicense = null
  if (!direct.length && !absLicense && process.env.M2_ENTL !== '0') {
    const ents = queryEntities(sys, stat, query).sort((x, y) => x.df - y.df)
    for (const e of ents) {
      const parts = e.t.split(/[^a-z0-9]+/).filter((x) => x.length >= 2)
      const match = (parts.length ? parts : [e.t]).map((p) => '"' + p.replace(/["]/g, '') + '"').join(' AND ')
      let rows = []
      try {
        rows = stmt(sys, 'entLicFact', `
          SELECT f.id, f.content, f.kind, f.scope, f.strength, f.event_time, f.last_touch, f.op, f.keywords, f.predicate, f.superseded_by
          FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
          WHERE facts_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL AND f.kind != 'policy'
          ORDER BY f.strength DESC LIMIT 24`).all(match)
      } catch { rows = [] }
      const hit = rows.find((r) => String(r.content || '').toLowerCase().includes(e.t))   // 整串逐字才算身份级证据
      if (!hit) continue
      entLicense = { ent: e.t, df: e.df, id: hit.id }
      licensedCandidates.add(hit.id)
      const inList = fused.find((h) => Number(h.fact.id) === Number(hit.id))
      if (inList) { const at = fused.indexOf(inList); if (at > 0) { fused.splice(at, 1); fused.unshift(inList) } inList.licensedEnt = true }
      else {
        const h = { fact: hit, score: Infinity, parts: {}, c: {}, channels: 'X', why: ['实体逐字许可'], licensedEnt: true }
        fused.unshift(h); if (fused.length > topK) fused.pop()
      }
      break
    }
  }
  /* ── 片段逐字许可（第二条身份级证据；见函数定义处的扫描读数）──────────────────
   * 同样只在"本来要闭嘴"时跑：!direct.length && !absLicense && !entLicense。
   * 候选范围取 fused（榜前 topK），要求"逐字公共片段全库唯一"⇒ 不给泛词让路。 */
  let phraseLicense = null
  if (!direct.length && !absLicense && !entLicense && process.env.M2_PHRASE !== '0') {
    const hit = phraseIdentityHit(sys, query, fused)
    if (hit) {
      phraseLicense = { id: hit.fact.id }
      licensedCandidates.add(hit.fact.id)
      const at = fused.indexOf(hit)
      if (at > 0) { fused.splice(at, 1); fused.unshift(hit) }
      hit.channels = [...new Set([...(hit.channels ? String(hit.channels).split('') : []), 'P'])].join('')
      hit.licensedPhrase = true
    }
  }
  // LOCAL PATCH (2026-11-23): m1.1 —— policy 常驻上下文在场即不算弃权（规则是"恒定带上"的）
  let abstain = !direct.length && !absLicense && !entLicense && !phraseLicense && !policyHitsFused.length

  let injection = ''
  /* LOCAL PATCH (2026-10-01): 把**许可选中的卡并入 direct**，修"许可了却说不出话"。
   *
   * 病：`direct` 在 L999 就冻结，而三条许可通道（绝对同事件 L1090／实体逐字 L1122／片段逐字 L1140）
   *   只做两件事 —— `fused.unshift()` 把选中的卡放到榜首、`licensedCandidates.add()` 记下它的 id，
   *   **从不回写 `direct`**。于是下面 `direct.filter` 里那句 `licensedCandidates.has(...)` 短路
   *   只可能对"本来就在 direct 里的卡"生效 —— 而许可存在的意义恰恰是 direct 为空时救场
   *   （entLicense / phraseLicense 的闸就是 `!direct.length` 才跑）。⇒ **许可翻开了嘴，却产不出 injection**：
   *   许可层从"决定说什么"退化成"只改诊断标志"的死路径。
   *
   * 账（受控 A/B：探针复刻 bin/score.mjs 的记分循环，每支用全新库副本，480 题面板 + 200 道域外）：
   *   改前（md5 B5D831EA09C9AD39F5C6C569D4BBDB0A）甲注入 = 64.0%  ← 与 reports/score-latest.json 逐字一致
   *   改后                                甲注入 = 100.0%
   *   丢掉的 36 个点**全部**来自这一格：不是排序差、不是阈值差，是"开口了却没内容可注入"。
   *
   * 为什么选"并入 direct"而不是照 d5 的 C 臂把候选源整个换回 9-28 的 `fused`（两条都实测过，同一面板）：
   *   换回 `fused` 得甲 100，但那是把 abstain 守卫一起丢了才有的 —— 现写法是"靠 injectionCandidates
   *   为空来闭嘴"、根本不看 abstain，`const injectionCandidates = fused` ⇒ **丁域外误注入 0% → 100%**；
   *   把守卫补回去（abstain ? [] : fused）则是甲 100 / 丁 0.5%（多漏 1 条）。
   *   本行并入 direct 是甲 100 / **丁 0.0%（与改前逐位相同）**：许可只补它自己选中的那几张，
   *   不放宽 S∧E 显著性闸（那道闸管的是"没有许可时哪些卡配开口"），也不改 abstain 的定义。
   *
   * 作用域：`direct` 在本行之后无人再读（return 用的是 `fused`），就地 push 无副作用；
   * 顺序保持"原 direct 在前、许可卡补在后"，buildInjection 的分节与孪生折叠口径不变。 */
  for (const h of fused) {
    if (licensedCandidates.has(h.fact.id) && !direct.includes(h)) direct.push(h)
  }
  const injectionCandidates = direct.filter((h) => {
    if (licensedCandidates.has(h.fact.id)) return true
    if ((h.parts.S ?? -Infinity) >= thr.S && (h.parts.E ?? -Infinity) >= thr.E) return true
    // m4：第二轮的 S∧E 双视图一致也算（同一轮内双视图互证，语义不变）
    if (thr2 && h.parts2 && (h.parts2.S ?? -Infinity) >= thr2.S && (h.parts2.E ?? -Infinity) >= thr2.E) return true
    return false
  })
  // LOCAL PATCH (2026-11-23): m1.1 —— policy 常驻上下文恒定带进注入（buildInjection 按 kind
  // 把 policy 归入"◆ 稳定画像"节，预算内最多 6 行；与 m1.1"不参与相似度竞争"配套）
  if (injectionCandidates.length || policyHitsFused.length) {
    injection = buildInjection(sys, [...injectionCandidates, ...policyHitsFused], { budget: INJECT_BUDGET, sessionInjected, query })
  }

  const latencyMs = nowMs() - t0
  const r2 = (o) => {
    const x = { A: +o.A.toFixed(2) }
    for (const t of views) x[t] = +(o[t] ?? 0).toFixed(2)
    if (QVIEW_ON && o.Q != null) x.Q = +o.Q.toFixed(2)
    if (REALQ_ON && o.RQ != null) x.RQ = +o.RQ.toFixed(2)   // LOCAL PATCH (2026-11-25): RQ 诊断
    return x
  }
  const channels = { A: chanA.hits.slice(0, 3), C: chanC.hits.slice(0, 3) }
  for (const t of views) channels[t] = (chan[t] || []).slice(0, 3)
  if (QVIEW_ON) channels.Q = chanQ.hits.slice(0, 3)   // LOCAL PATCH (2026-11-25): Q 诊断
  if (REALQ_ON) channels.RQ = chanRQ.hits.slice(0, 3)   // LOCAL PATCH (2026-11-25): RQ 诊断
  channels.P = policyHitsFused.slice(0, 3)   // LOCAL PATCH (2026-11-23): m1.1 policy 常驻通道诊断
  /* LOCAL PATCH (2026-11-25): Q 可把 policy 带回 fused，而 policyHitsFused 又恒在尾部
   * ⇒ 按 fact.id 去重，避免同一张 policy 在 hits 里出现两次（基线无此路径，行为不变）。 */
  const hitSeen = new Set()
  const hitList = (policyHitsFused.length ? [...fused, ...policyHitsFused] : fused)
    .filter((h) => {
      const id = h?.fact?.id
      if (id == null) return true
      if (hitSeen.has(id)) return false
      hitSeen.add(id)
      return true
    })
  return {
    // LOCAL PATCH (2026-11-23): m1.1 —— policy 常驻通道的结果附在主榜之后返回
    //（不占相似度排名的名次，只保证"返回"可观测；r.policyHits 为独立字段）
    hits: hitList,
    policyHits: policyHitsFused,
    injection,
    latencyMs,
    abstain,
    route: {
      views: views.join(''),
      zTop: r2(zTop),
      eTop: r2(eTop),
      w: r2(w),
      zThr: r2(thr),
      rhoStar: +rhoStar.toFixed(2),
      rho: +rho.toFixed(2),
      m, lexDim: chanA.kept.length,
      // 词面零分布的可诊断性：门槛为 Infinity 时应能看出是"条件层样本不足"还是"命中率太低"
      kA: null_.A.k, p0A: +null_.A.p0.toFixed(4), atomA: Number.isFinite(null_.A.atom) ? +null_.A.atom.toFixed(3) : null,
      level: eventMode ? 'event' : 'content',
      rEvent: +rEvent.toFixed(2), rContent: +rContent.toFixed(2),
      spanTop: spanBestKey,                 // 诊断用：E 判定的"是哪件事"（与 eventMode 无关）
      absEvent: { raw: Number.isFinite(licRaw) ? +licRaw.toFixed(3) : null, key: licKey, bar: ABS_EVENT_MATCH, licensed: absLicense },
      entLicense: entLicense ? { df: entLicense.ent, id: entLicense.id } : null,
      phraseLicense: phraseLicense ? { id: phraseLicense.id } : null,   // 诊断：这一格是不是靠"实体逐字"开的口
      // LOCAL PATCH (2026-11-23): m4 Rocchio 诊断（本轮扩了哪些词、第二轮是否参与、反馈集前 5）
      rocchio: extra.rocchio ? { terms: extra.rocchio.expTerms, round2: !!(rocA2 || rocChan2), fbTop5: extra.rocchio.fbIds?.slice(0, 5) } : null,
      // LOCAL PATCH (2026-11-25): A 路线诊断（语料共现扩展了哪些词、权重多少；关闭时 null）
      pmix: pmix ? { weight: PMIX_W, n: pmix.terms.size, terms: [...pmix.terms.keys()], src: pmix.detail } : null,
      // LOCAL PATCH (2026-11-25): Q 通道诊断（关闭时整块为 null）
      qview: QVIEW_ON ? {
        weight: Q_WEIGHT, scale: Q_SCALE,
        matched: chanQ.scores.length, top: chanQ.hits.length,
        best: chanQ.hits[0]?.fact?.id ?? null,
      } : null,
      // LOCAL PATCH (2026-11-25): RQ 通道诊断（真实问法；关闭或表缺失时整块为 null）
      realq: REALQ_ON ? {
        weight: RQ_WEIGHT, scale: RQ_SCALE,
        unavailable: !!chanRQ.unavailable,
        matched: chanRQ.scores.length, top: chanRQ.hits.length,
        best: chanRQ.hits[0]?.fact?.id ?? null,
      } : null,
    },
    channels,
    rerankable: typeof rerank === 'function' ? fused.slice(0, 20) : null,
  }
}

/* ── 漂移哨兵：目标剔除探针（可交换性保证，零分布假设）─────────────────────
 * 理论门槛 z*=Φ⁻¹(1-α/m·p0) 依赖"连续部分近似正态"这一尾部建模假设。真实分布可能更厚尾
 * （实测：α=5%、m=235 时理论门槛 3.52，而域外查询的实测最强 z 平均 3.83 —— 模型偏薄）。
 * 与其换一个同样会被证伪的模型，不如**直接测量**：
 *
 *   造 n 条"库内确实没有答案"的查询：随机取一张卡，用它的内容向量当查询
 *   （真意图、有语义集中度，比随机词沙拉更接近真实查询），然后把**答案剔除** ——
 *   该卡自身 + 同一 turn 的姐妹卡（G1 金标准认定的等价答案）+ 近似重复（sim≥0.90）。
 *   剩下候选里最强的 z，就是"似是而非"证据的强度样本。
 *
 *   取 n 条探针的最大值作门槛，则由**可交换性**（conformal/置换检验的基本性质）：
 *       新来一条同样"库内无答案"的查询，其最强 z 超过该门槛的概率 ≤ 1/(n+1)。
 *   这是**精确**的有限样本保证，不含任何分布假设。于是 α 由探针条数决定：
 *       n = ceil(1/α) - 1 = 19  ⇒  误注入率 ≤ 5%
 *   语料变大 / 换模型 / 换领域 → 探针重测 → 门槛自动跟随。这才是真正的零漂移。
 * 在线取 max(理论门槛, 实测上界)：探针没跑过时理论门槛兜底，跑过之后以实测为准。
 * 分通道记录：A 的零分布极紧、z 天然高一档，混成一个数会污染 S/E 的门槛。 */
/* 探针条数由**族系错误率**反解（v5 修正）：
 * ⚠ 漏洞（v5 实测）：此前每通道各取 n=19 ⇒ 单通道误注入率 ≤ 1/(19+1) = 5%，
 *   但注入条件是"**任一**通道通过"，3 个通道并起来族系错误率上界是 15%（并集界），
 *   实测 A1 弃权从 1.0 掉到 0.9 —— 承诺的是 5%，给的是 15%。
 * 正解：把 α 在各通道间做 Bonferroni 分摊，每通道目标 α/CH ⇒ n = ⌈CH/α⌉ - 1。
 *   这样并集界回到 α = 5%，与对外承诺一致。代价是探针条数变多（门槛取更多样本的最大值，
 *   会更严），但这是"说到做到"必须付的价 —— 而不是偷偷放宽标准。 */
export const PROBE_ALPHA = 0.05
/* 探针条数 = ⌈1/α⌉ - 1 = 19 ⇒ 可交换性保证 P(T_new > ρ*) ≤ 1/(19+1) = 5% = α。
 * ⚠ 曾写成 59（= ⌈nCh/α⌉ - 1，nCh=3 通道）：那是**逐通道** ρ* 时代的式子 —— 那时每个通道
 *   各要守 α/3，并集界才回到 α。v5.1 起被检验统计量是**单标量 T = max_c(z_c/z*_c)**，
 *   对它做一次 conformal 就是**族系**保证，不需要再按通道数分摊（分摊只会松 3 倍）。
 * ⚠ 忘记把 59 改回 19 的代价是**白送召回**：max over 59 > max over 19 ⇒ ρ* 被抬高，
 *   而保证强度从承诺的 5% 变成 1.67% —— 说到做到的反面是"过度交付"，它同样要付钱。 */
export const PROBE_N = Math.ceil(1 / PROBE_ALPHA) - 1   // = 19

/** 读回尾部校正因子 ρ*（meta probe_rho，JSON）。未测过时返回 1（只信理论门槛）。
 *
 *  ⚠ 两次实测把这个设计来回改了两次，两次都是同一个根因：**校正因子的量纲必须等于
 *  被检验的那个统计量的量纲**。
 *  ① v5 曾用**单标量**（取 max 通道的 r）。当时词面 A 的 r 高达 3.11（"涉及路径：
 *     <path>"这类模板化卡片共享 token 极廉价），把它乘到所有通道上 ⇒ 词面的失准
 *     连坐惩罚语义通道（E 只有 1.36）⇒ 综合分被打到 0.9345。
 *  ② 改成逐通道后又走到另一头：逐通道的 ρ* 会**扭曲通道之间的相对关系**。两级检索的
 *     路由判据是 rEvent > rContent，两边各除以自己的 ρ*；S 的 ρ*=1.22、E 的 ρ*=1.37
 *     ⇒ 事件级的证据被相对压低 ⇒ 该走事件级的查询走了内容级 ⇒ rank1 变差。
 *
 *  正解（v5.1）：**被检验的统计量只有一个** —— 决策规则是"任一通道通过则注入"，
 *  即 T = max_c (z_c / z*_c,理论)。ρ* 是 T 的 conformal 分位数，就该是**一个数**，
 *  并且**同一个数乘到所有通道上**（thr_c = z*_c · ρ* ⇔ 注入 ⟺ T ≥ ρ*）。
 *  ① 它不再连坐：ρ* = max over 探针 of T，而 T 只统计**门槛可测**的通道
 *     （门槛无穷 = 该通道尾部测不得、本来也不能单独支撑注入，不该进 T）；
 *  ② 它也不扭曲相对关系：同一个乘子不改变任何两个通道的比值。
 *  实测：逐通道 ⇒ 0.9768（A1 0.95）；单标量 ⇒ **0.991**（A1 1.0，且 G1 R@1 0.889→0.926）。 */
function readProbeRho(sys) {
  const raw = stmt(sys, 'readProbeRho', "SELECT value FROM meta WHERE key='probe_rho'").get()?.value
  if (!raw) return 1
  try {
    const o = JSON.parse(raw)
    if (o && typeof o === 'object') {
      if (Number.isFinite(+o.rho)) return Math.max(1, +o.rho)
      // 旧格式（逐通道）兼容：取可测通道的最大值 —— 那正是 T 的估计
      let mx = 1
      for (const k of ['A', ...VIEWS]) if (o[k] != null && Number.isFinite(+o[k])) mx = Math.max(mx, +o[k])
      return mx
    }
  } catch { /* 落到下面 */ }
  const v = Number(raw)
  return Number.isFinite(v) && v > 0 ? Math.max(1, v) : 1
}

export function probeDrift(sys, { n: nOverride } = {}) {
  /* 条数只由**承诺的误注入率**决定（见 PROBE_N）：被检验统计量是单标量 T，
   * 对它做一次 conformal 即得族系保证，与通道数无关 —— 通道多不需要更多探针。
   * （早先按通道数分摊是逐通道 ρ* 时代的遗留，已随单标量 T 作废。） */
  const n = nOverride || PROBE_N
  const pool = sys._pool
  const stat = getCorpusStats(sys)
  if (!pool || pool.n < 8) return 0
  const rng = mulberry32(hashStr(stat.key))
  const rows = poolRows(sys, stat)
  // 卡 → 同 turn 姐妹卡（同一 span 抽出的卡互为等价答案，剔除后才是"库内无答案"）
  const spanOf = new Map(), spanCards = new Map()
  for (const e of stmt(sys, 'probeFe', 'SELECT fact_id, session_id, start_seq FROM fact_evidence').all()) {
    const k = e.session_id + ':' + e.start_seq
    spanOf.set(e.fact_id, k)
    if (!spanCards.has(k)) spanCards.set(k, new Set())
    spanCards.get(k).add(e.fact_id)
  }
  const tags = ['A', ...VIEWS.filter((t) => sys[VIEW_POOL[t]] && sys[VIEW_POOL[t]].n)]
  // 探针测的是**最终决策统计量** T = max_c (z_c / z*_c,理论)，不是一个通道的 z。
  // ① T 是"任一通道通过则注入"这个决策规则的充分统计量 ⇒ 对它做 conformal 就是
  //    **族系**错误率保证，不需要按通道数做 Bonferroni（那会松 3 倍）；
  // ② T 无量纲（各通道已按自己的门槛折算）⇒ 可跨查询聚合，且不受 z 的 Z_CAP 截断影响。
  let rhoStar = 1
  const maxR = { A: 0 }
  for (const t of VIEWS) maxR[t] = 0
  for (let k = 0; k < n; k++) {
    const i = Math.floor(rng() * pool.n)
    const qv = pool.vecs.subarray(i * DIM, (i + 1) * DIM)
    const exclude = new Set(spanCards.get(spanOf.get(pool.ids[i])) || [pool.ids[i]])
    exclude.add(pool.ids[i])
    /* 剔除等价答案（v5 修正）：
     * ⚠ 此前只剔 sim ≥ 0.90 的近重复，实测漏网严重 —— 探针的"最强误报"是
     *   「涉及路径：<dir>\.tmp」对「涉及路径：<dir>\main.js」(0.899)，
     *   以及同一事实的两个版本（0.899）。它们**是合法答案**，却被当成误报计入门槛，
     *   于是探针对"库内无答案"给出了一个假的、过高的上界（ρ* = 3.11）。
     * 等价判据改用 Curator 自己的语义常量 SIM_UPDATE = 0.78 —— 它的含义正是
     *   "同谓词高相似 ⇒ 同一事实的另一个版本"，即**另一份合法答案**。
     *   复用既有语义常量，而不是为检索另调一个数。 */
    for (let j = 0; j < pool.n; j++) {
      const id = pool.ids[j]
      if (exclude.has(id)) continue
      if (cosine(qv, pool.vecs.subarray(j * DIM, (j + 1) * DIM)) >= SIM_UPDATE) exclude.add(id)
    }
    if (sys._anchorPool) {
      const a = sys._anchorPool
      if (a.keys) {
        // 事件级锚点：组内任一窗口相似度达标 ⇒ 该事件的**全部**卡都是等价答案，整组剔除
        for (let j = 0; j < a.spans; j++) {
          if (spanAnchorScore(a, j, qv) < SIM_UPDATE) continue
          for (const id of spanCards.get(a.keys[j]) || []) exclude.add(id)
        }
      } else {
        for (let j = 0; j < a.n; j++) {
          const id = a.ids[j]
          if (exclude.has(id)) continue
          if (cosine(qv, a.vecs.subarray(j * DIM, (j + 1) * DIM)) >= SIM_UPDATE) exclude.add(id)
        }
      }
    }
    const content = rows.get(pool.ids[i])?.content || ''
    /* 原话卡不进 ρ* 的零分布（v5.9 §4）。v6.0 试过"补了 b_j 就把 said 放回零分布"（臂 arm3）：
     * 结果是 ρ* 2.21、甲注入 60%→32.5%、丁 5%→2.5% —— 纪律只换来 2.5 个点，代价是三十个点的开口，
     * 判负收回。留在此处是为了下次再手痒时先看到账单。
     * 正确的收口不是"把两个总体合起来惩罚"，而是**分总体各定门槛**（assertion 与 said 各有一条
     * 零分布）—— 记在未收口清单。 */
    const saidIds = sys._saidIds || (sys._saidIds = new Set(stmt(sys, 'probeSaidIds', "SELECT id FROM facts WHERE predicate='said' AND status='active'").all().map((r) => Number(r.id))))
    for (const id of saidIds) exclude.add(id)
    const r = recallCore(sys, '', { topK: 8 }, qv, nowMs(), { probe: true, exclude, qTerms: terms(content) })
    // 只记录"零分布可测"的探针：样本不足时 z 是假值，不能用来定门槛
    for (const c of tags) {
      const th = r.probeThr?.[c]
      if ((r.probeK?.[c] ?? 0) < K_MIN || !(th > 0) || !Number.isFinite(th)) continue
      const t = (r.probeZ?.[c] || 0) / th
      if (t > (maxR[c] ?? 0)) maxR[c] = t
      if (t > rhoStar) rhoStar = t
    }
  }
  for (const c of tags) maxR[c] = +maxR[c].toFixed(2)
  // ρ* = 探针 T 的最大值（单标量）；per 只作诊断（看是哪个通道在驱动它）
  const v = { n, rho: +rhoStar.toFixed(2), per: maxR }
  sys.db.prepare("INSERT INTO meta(key,value) VALUES('probe_rho',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(JSON.stringify(v))
  return v
}

/* ── 实体逐字许可（臂：M2_ENTL=1）────────────────────────────────────────
 * 提问形状轴量出来的缺口（`bin/probe-question-shape.mjs`）：丙 实体指代（丢掉整段原话、只留一个
 * 拉丁/数字标识符去问）turn R@1 只有 6.3、开口率 7.8%，而抽看失败题的 `absEvent.raw` 是
 * 0.567~0.667 —— **够不着 0.68 那条同事件余弦线**。但这里根本不需要余弦：
 * 问句里出现了 `storage-v2.sqlite` 这种**逐字标识符**，库里那条记忆也逐字含它 ——
 * 这是比余弦更强的**身份级**证据（零模型、无拟合常数）。
 * 判据（三条全满足才许可）：
 *   ① 串长 3..24，形态是拉丁标识符或数字串（`[A-Za-z][A-Za-z0-9_.-]{2,}`／`\d[\d.,_-]{2,}`），
 *      **不含纯中文串**——中文双字是泛词高发区（「项目」「路径」），逐字相等不代表同一件事；
 *   ② 库内稀有：整串（或其分词组件）DF ≤ `ENT_MAX_DF`，且每个组件 DF 都 ≤ 阈值 ——
 *      「common」这种到处都有的词不给许可；
 *   ③ 候选卡的正文**逐字含该串**（不分词、不截断，小写比对）。
 * 域外风险与它的边界：域外问句若带一个库里**恰好也出现过**的标识符，这条会放行——
 * 所以采纳与否由「丁/丙 提升 × 门① 误注入 ≤5% × 20 轴不许掉」三个数一起判，不靠我说服自己。
 * 只许可、不改排序：许可的卡若不在榜上按 `absLicense` 同款做法取回榜首（否则注入里没有它＝白许可）。 */
const ENT_RE = /[A-Za-z][A-Za-z0-9_.+-]{2,}|\d[\d.,_-]{2,}/g
const ENT_MAX_DF = 8
/* 中文片段许可用的窗口表（臂 M2_PHRASE=1）：问句里 ≥4 字的中文连续段。
 * 为什么不能沿用"词面孤证不许开口"那条纪律去放 丁 这一格：那条正是域外 0.5% 的看门人
 * （`v6.0 原话卡判据`），放松它就等于用域外换召回。所以这里加的是**另一种证据类型**——
 * 一个 ≥4 字的连续中文段在库里**只出现在 ≤PHRASE_MAX_CARDS 张现行卡**里，
 * 且逐字出现在榜的那张卡里 ⇒ 这是"同一段话"的身份级重合，不是"共享了几个双字"的词面重合。
 * 代价：整库 instr 扫描，只在**本来要闭嘴**的查询上跑（`!direct.length && !absLicense`），
 * 已经会开口的查询一分不付。 */
/* 稀有度全部从**内存里的 stat.df** 取，不许碰 SQL：这条许可在每次 pre-step 的热路径上，
 * 第一版用 `LIKE '%实体%'` 现算 DF ⇒ p50 延迟 8→13ms（20 轴同窗配对，`bin/diff-scores.mjs`），
 * 一根省 token 的记忆杆不该让每回合慢 60%。改法：把整串按 `terms()` 的分词规则切成组件，
 * 每个组件都必须在 df 里且 DF≤阈值——语义不变（"这个词组在库里稀有"），代价从全表扫变成 Map 查。
 * 卡侧的逐字包含判定用候选行自带的 `content`（channelBM25 的 SELECT 里就有），同样零 SQL。 */
function queryEntities(sys, stat, query) {
  const out = []
  for (const m of String(query).matchAll(ENT_RE)) {
    const t = m[0].toLowerCase()
    if (t.length < 3 || t.length > 24) continue
    const parts = t.split(/[^a-z0-9]+/).filter((x) => x.length >= 2)
    let ok = true, df = 0
    for (const p of (parts.length ? parts : [t])) {
      const d = stat.df.get(p) || 0
      if (d === 0 || d > ENT_MAX_DF) { ok = false; break }
      df = Math.max(df, d)
    }
    if (ok) out.push({ t, df })
  }
  return out.slice(0, 4)
}

/* ── 片段逐字许可（第二条身份级证据，默认开；M2_PHRASE=0 关）────────────────
 * 来历：形状轴量出 丁（问句里只带一小段中文片段）排序基本对（宽松 top5 97.8）却不肯开口（注入含它 10.3），
 * 拦它的是"原话卡不得以词面孤证单独开口"这条守域外的纪律（放松=用误注入换召回，不做）。
 * 判别量是**扫出来的不是猜的**（`probe-identity-gate2.mjs`）：
 *   问句与榜前 5 的某张卡之间，存在一段**长度 ≥5 的连续片段逐字相同、且该片段在全库只被这一张现行卡含住**；
 *   门槛扫 L≥4 时域外 200 题里有 12.5% 凑得出来，L≥5 时 **0/200**（域外最长唯一片段实测只有 4 字）⇒ 线画在 5。
 * 与实体许可的分工：那条管拉丁/数字标识符（`storage-v2.sqlite`），这条管中文长片段（"之前说的那段…来着"）。
 * ⚠ 它救的是**用户自己复述了那段话**的提问；完全不沾词的换词（"我那个代号是啥来着"）按定义没有逐字片段，
 *   任何逐字判据都救不了——那一格要动的是语义嵌入或生成式改写，两者都已量过并判负，不假装能修。 */
const PHRASE_MIN_LEN = 5
const PHRASE_RUN = /[\u4e00-\u9fff]{5,}|[A-Za-z][A-Za-z0-9_.+-]{4,}|[\d.,_-]{5,}/g

/** 问句与候选卡之间是否存在"≥PHRASE_MIN_LEN 且全库唯一"的逐字公共片段（带进程内计数缓存） */
function phraseIdentityHit(sys, query, topCards) {
  // 进程内计数缓存：常驻插件会一直跑，缓存必须有上限（>2000 条就清一次），否则它就是缓慢泄漏
  const cache = (sys._phraseCnt ||= new Map())
  if (sys._phraseCnt.size > 2000) sys._phraseCnt.clear()
  const count = (g) => {
    const k = g.toLowerCase()
    if (!cache.has(k)) cache.set(k, Number(stmt(sys, 'phraseCnt', "SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL AND lower(content) LIKE ?").get('%' + k + '%').c))
    return cache.get(k)
  }
  /* LOCAL PATCH (2026-11-23): 检索修复第一期 —— 判定顺序对调，修 LIKE 风暴。
   * 原顺序先 count(g)（`LOWER(content) LIKE '%g%'` 全表扫，每片段 ~8ms）再找榜上卡；
   * m1 把 policy 退出检索池后，"A 命中全是 said 卡 → 被原话卡判据滤空 → direct 为空"
   * 成为常态，本函数随之每次查询都跑，几十个片段 × 全表扫 = 实测 +400~600ms/查询
   * （CPU profile: count @recall.js 自耗时 1.0s/1.8s）。两个条件本须同时成立，
   * 先做内存里的 topCards.includes 再 count，语义逐位等价，count 调用数从 ~60 降到 0~2。 */
  const inTop = (g) => {
    const low = g.toLowerCase()
    return topCards.some((h) => String(h?.fact?.content || '').toLowerCase().includes(low))
  }
  for (const run of String(query).matchAll(PHRASE_RUN)) {
    const r = run[0]
    for (let n = Math.min(r.length, 12); n >= PHRASE_MIN_LEN; n--) {
      for (let i = 0; i + n <= r.length; i++) {
        const g = r.slice(i, i + n)
        if (!inTop(g)) continue                    // 榜上没有任何卡含此片段 ⇒ 不可能命中，免 count
        if (count(g) !== 1) continue                // 全库唯一才算身份
        const hit = topCards.find((h) => String(h?.fact?.content || '').toLowerCase().includes(g.toLowerCase()))
        if (hit) return hit
      }
    }
  }
  return null
}

/* ── 通道 A：two-pass Okapi BM25 ──
   Pass1（召回）：FTS5 OR 查询拉候选池（topK×4）。查询词按库内 DF 升序取前 10 ——
   高区分度词优先；DF/N > 0.5 的词（虚词/数义词）被数学剔除，不进 MATCH，避免高频词霸榜。
   Pass2（打分）：候选池上重算 Okapi BM25（BM25+ 非负 IDF，杜绝负分）。
   语义：tf 饱和抑制关键词堆砌的卡；dl/avgdl 归一化抑制长卡天然优势。
   注意：**不做 min-max 归一化** —— 归一化会破坏与零分布同量纲这一前提（z 需要原始分）。
   FTS 不可用时整库兜底（功能不丢，只是慢）。 */
function channelBM25(sys, qTerms, topK, stat, exclude, useBias = true, weightOf = null, includePolicy = false, maxTok = 10) {
  const N = stat.N
  if (!N) return { hits: [], toks: [], kept: [] }

  const cand = [...qTerms].filter((t) => t.length >= 2)
  // 数学预算规则：
  //   ① DF=0 的词剔除 —— 它在 FTS 索引中匹配不到任何文档，零贡献却占预算
  //     （查询特有的长串与跨字噪声双字如"话库/存瓶"会被清掉，实词浮出）。
  //   ② 虚词阈值 df/N > 0.5 —— 严格过半才视为无区分度（IDF<1）；主题实体词
  //     （如小库里的项目代号）DF 偏高但区分度仍在，交给 BM25 的 IDF 加权自然压制。
  const kept = cand.filter((t) => {
    const d = stat.df.get(t) || 0
    return d > 0 && d / N <= 0.5
  })
  if (!kept.length) return { hits: [], toks: [], kept: [] }
  /* LOCAL PATCH (2026-11-25): A 路线 —— 有扩词时按「折算 df」排序（df/weight），
   * 与 channelToken 同一条规则：扩词是补充，不是替代；权重 0.4 的扩词必须稀有 2.5 倍
   * 才挤得掉原文查询词。weightOf 为空时逐位等价于原来的 df 升序。 */
  const wt = (t) => (weightOf ? weightOf(t) : 1)
  kept.sort((a, b) => ((stat.df.get(a) || 0) / wt(a)) - ((stat.df.get(b) || 0) / wt(b)))  // 高区分度优先
  const toks = kept.slice(0, maxTok)   // m4：第二轮传 ROCCHIO_A2_MAXTOK，原查询词与扩展词共存
  if (!toks.length) return { hits: [], toks: [], kept }

  let pool
  try {
    const match = toks.map((t) => '"' + t + '"').join(' OR ')
    pool = stmt(sys, includePolicy ? 'bm25FtsPol' : 'bm25Fts', `
      SELECT f.id, f.content, f.kind, f.scope, f.strength, f.event_time, f.last_touch, f.op, f.keywords, f.predicate,
             bm25(facts_fts) AS rank
      FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
      WHERE facts_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL
        ${includePolicy ? '' : "AND f.kind != 'policy'"}
      ORDER BY rank LIMIT ?
    `).all(match, topK * 4)
  } catch {
    pool = stmt(sys, includePolicy ? 'bm25FbPol' : 'bm25Fb', `SELECT id,content,kind,scope,strength,event_time,last_touch,op,keywords,predicate FROM facts WHERE status='active' AND superseded_by IS NULL ${includePolicy ? '' : "AND kind != 'policy'"} LIMIT 2000`).all()
  }
  if (!pool.length) return { hits: [], toks, kept }

  // Pass2：Okapi BM25 精确打分（候选池 ≤ topK×4 条，现算 tf 开销可忽略）
  const scored = []
  for (const r of pool) {
    if (exclude && exclude.has(r.id)) continue
    const tf = termFreq(r.content + ' ' + (r.keywords || ''))
    /* A 通道通用度偏置 b_j（v6.0，与 S/E 的双向中心化同族）：
     * BM25 只有 IDF 与长度归一，**没有"这张卡对任何问题都便宜地匹配"这一项**。
     * 长口语文档（原话卡）与任何提问都共享若干双字词，于是"有两个文档共享词"被放大成
     * "这是同一条记忆"。实测：补 217 张原话卡后，会话级判据甲 top1 77.5→84.2 反而升，
     * 而 turn 级 R@1 90.9→73.6 掉 —— 同一批卡把**邻近轮次**顶进了头名（"同会话不同轮"错配）。
     * b_j = 该卡在采样伪问题下的**期望词面分**（出现频次 × 分值，见 computeLexBias），
     * 减掉它之后剩下的才是"这一问 × 这一卡"的特异成分。零分布与候选分共用同一函数 ⇒ 同量纲。 */
    const s = bm25Score(tf, docLen(tf, r.id, stat), toks, stat, weightOf) - (useBias ? (sys._biasA?.get(r.id) ?? 0) : 0)
    if (s > 0) scored.push({ fact: r, score: s, channel: 'A', why: '词面命中' })
  }
  scored.sort((a, b) => b.score - a.score)
  return { hits: scored.slice(0, topK), toks, kept }
}

/** channelToken —— v8.0 Token 记忆内核：词面通道 A 的 token 空间实现（架构指挥功能）。
 *  查询 token 流 × fact_tokens 加权倒排（score = Σ weight*idf），FTS 降级为 fallback。
 *  由 MEMORY2_TOKEN_RECALL=1 开启（默认关，保持在线零回归；开启后为 A 通道主实现）。 */
/* token 词面通道的停用词表（v8.0 引入；m4 起提到模块级，扩词过滤复用同一份） */
const TOKEN_STOP = new Set(['修好', '看看', '试试', '帮我', '帮你', '你看', '你好', '请问', '麻烦', '怎么', '为什', '什么', '可以', '需要', '一下', '这个', '那个', '这样', '那样', '就是', '其实', '不过', '而且', '因为', '所以', '虽然', '但是', '然后', '咱们', '我们', '你们', '自己', '如果', '是不是', '有没有', '怎么办', '帮忙', '请教', '现在', '之前', '之后', '还是', '已经', '没有', '不要', '必须', '应该', '可能', '直接', '或者', '以及', '用户', '涉及', '使用', '切换', '记录', '给我', '原话', '故障', '瓶颈'])
function channelToken(sys, qTerms, topK, stat, exclude, useBias = true, expand = null) {
  const N = stat.N
  if (!N) return { hits: [], toks: [], kept: [] }
  /* LOCAL PATCH (2026-11-25): A 路线 —— 扩词入池。expand 是 pmixExpand() 给出的
   * Map<assoc, weight>；入池判据与原文查询词完全一致（长度/停用表/facts df>0），
   * 只是权重乘在查询侧 idf 上（默认 0.4），并按「折算 df」排序取 12 个名额：
   * df/weight 让扩词必须先足够稀有，才挤得掉原文查询词 —— 扩词是补充，不是替代。 */
  const ok = (t) => t.length >= 2 && !TOKEN_STOP.has(t) && (stat.df.get(t) || 0) > 0 && (stat.df.get(t) || 0) / N <= 0.5
  const cand = [...qTerms].filter(ok)
  if (expand) for (const t of expand.keys()) if (!qTerms.has(t) && ok(t)) cand.push(t)
  if (!cand.length) return { hits: [], toks: [], kept: [] }
  const wOf = (t) => (expand && expand.has(t) ? expand.get(t) : 1)
  // 高区分度优先（df 升序），与 channelBM25 同策略
  cand.sort((a, b) => ((stat.df.get(a) || 0) / wOf(a)) - ((stat.df.get(b) || 0) / wOf(b)))
  const toks = cand.slice(0, 12)
  // 查询侧 idf 加权（v8.1：专名 token 权重更高，提升准度）
  const qidf = (t) => { const d = stat.df.get(t) || 0; return d ? Math.log(1 + (stat.N - d + 0.5) / (d + 0.5)) : 0 }
  let pool = []
  try {
    const ph = toks.map(() => '(?,?)').join(',')
    const params = []
    for (const t of toks) params.push(t, qidf(t) * wOf(t))
    pool = stmt(sys, 'chanTok_' + toks.length, `
      WITH q(tok, qidf) AS (VALUES ${ph})
      SELECT f.id, f.content, f.kind, f.scope, f.strength, f.event_time, f.last_touch, f.op, f.keywords, f.predicate,
             SUM(ft.weight * ft.idf * q.qidf) / MAX(1, POWER(COALESCE(cl.len, 10), 0.3)) AS score
      FROM fact_tokens ft JOIN facts f ON f.id = ft.fact_id JOIN q ON q.tok = ft.token
      LEFT JOIN corpus_len cl ON cl.fact_id = f.id
      WHERE f.status='active' AND f.superseded_by IS NULL AND f.kind != 'policy'
      GROUP BY f.id
      ORDER BY score DESC LIMIT ?
    `).all(...params, topK * 4)
  } catch {
    pool = []
  }
  if (!pool.length) return { hits: [], toks, kept: toks }
  const scored = []
  for (const r of pool) {
    if (exclude && exclude.has(r.id)) continue
    const s = Number(r.score || 0) - (useBias ? (sys._biasA?.get(r.id) ?? 0) : 0)
    if (s > 0) scored.push({ fact: r, score: s, channel: 'A', why: 'token 空间命中' })
  }
  scored.sort((a, b) => b.score - a.score)
  return { hits: scored.slice(0, topK), toks, kept: toks }
}

/* ── LOCAL PATCH (2026-11-23): m1.1 policy 常驻通道 ──
 * policy 是规则卡（"禁止修改 main"这类），在向量空间跟什么都像（2026-11-23 实测：
 * 10 个不同问题的 top-3 反复是同一撮通用模板卡），留在检索池里只会制造 hubness。
 * 改为：整类退出 A/S/E/C 相似度竞争，由本通道按**词面**单独取 top-N 作为"常驻上下文"。
 * 主路径用 FTS bm25（覆盖全部 active 卡；不做零分布/显著性判定 —— 规则的携带不由相似度裁决）。 */
function channelPolicy(sys, qTerms, topK, stat) {
  const N = stat.N
  if (!N || topK <= 0) return []
  const cand = [...qTerms].filter((t) => t.length >= 2 && (stat.df.get(t) || 0) > 0)
  if (!cand.length) return []
  cand.sort((a, b) => (stat.df.get(a) || 0) - (stat.df.get(b) || 0))   // 高区分度优先
  const toks = cand.slice(0, 12)
  let rows = []
  try {
    /* LOCAL PATCH (2026-11-23): 主路径用 FTS bm25 —— 快照库实测 426 张 policy 里有 109 张
     * （25.6%）没有 fact_tokens 行（v8.0 token 内核未回填的存量卡），token 通道对它们完全
     * 失明（含评测目标 #7433/#7482/#7323：连卡原文 verbatim 查询都召不回）。facts_fts 对
     * 全部 active 卡都有行（fact_tokens ⊆ FTS 词集 ⇒ FTS 覆盖是 token 通道的超集），
     * 且 bm25 的稀有词优先与本通道"取常驻规则"的用途匹配。bm25 越负越相关 ⇒ 取负对齐
     * "分数大=更相关"的通道约定。 */
    const match = toks.map((t) => '"' + t + '"').join(' OR ')
    rows = stmt(sys, 'chanPolicy', `
      SELECT f.id, f.content, f.kind, f.scope, f.strength, f.event_time, f.last_touch, f.op, f.keywords, f.predicate,
             bm25(facts_fts) AS score
      FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
      WHERE facts_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL AND f.kind='policy'
      ORDER BY rank LIMIT ?
    `).all(match, topK)
    rows = rows.map((r) => ({ ...r, score: -Number(r.score || 0) }))
  } catch { rows = [] }
  return rows
    .map((r) => ({ fact: r, score: Number(r.score || 0), channel: 'P', channels: 'P', why: '规则常驻' }))
    .filter((h) => h.score > 0)
}

/* ── LOCAL PATCH (2026-11-25): Q 通道 —— fact_questions FTS5 ───────────────
 * 返回**每张卡最强的一个问题**的 BM25 分（同一张卡的多个问题不重复计分）。
 * MATCH 只取 qMatchTokens()：单字（的/我/你）、整段 CJK 串、问题模板词都不参与，
 * 否则 4,000+ 条问题里的模板会把这些卡抬成“看起来都命中”的 hubness。 */
function channelQ(sys, qTerms, topK, stat, exclude) {
  const toks = qMatchTokens(qTerms)
  if (!toks.length) return { hits: [], toks: [], kept: [], scores: [] }
  const match = toks.map((t) => '"' + String(t).replace(/["]/g, '') + '"').join(' OR ')
  let rows = []
  try {
    rows = stmt(sys, 'chanQ', `
      SELECT f.id AS id, f.content, f.kind, f.scope, f.strength, f.event_time,
             f.last_touch, f.op, f.keywords, f.predicate, f.superseded_by,
             bm25(fact_questions_fts) AS rank
      FROM fact_questions_fts JOIN facts f ON f.id = fact_questions_fts.fact_id
      WHERE fact_questions_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL
    `).all(match)
  } catch { return { hits: [], toks, kept: [], scores: [], unavailable: true } }
  const best = new Map()
  for (const r of rows) {
    if (exclude && exclude.has(r.id)) continue
    const score = -Number(r.rank || 0)
    const cur = best.get(r.id)
    if (!cur || score > cur.score) best.set(r.id, { fact: r, score, channel: 'Q', why: '生成式提问命中' })
  }
  const all = [...best.values()].sort((a, b) => b.score - a.score)
  return { hits: all.slice(0, Math.max(topK, Q_TOP_N)), toks, kept: toks, scores: all.map((h) => h.score) }
}

/* ── LOCAL PATCH (2026-11-25): RQ 通道 —— fact_realqueries FTS5（真实问法，零模型）──
 * 与 channelQ 逐行对应，只是表名不同、通道标记为 RQ。
 * 表不存在或为空 ⇒ unavailable，静默跳过（live 库在接线前没有这张表）。 */
function channelRealQ(sys, qTerms, topK, stat, exclude) {
  const toks = qMatchTokens(qTerms)
  if (!toks.length) return { hits: [], toks: [], kept: [], scores: [] }
  const match = toks.map((t) => '"' + String(t).replace(/["]/g, '') + '"').join(' OR ')
  let rows = []
  try {
    rows = stmt(sys, 'chanRealQ', `
      SELECT f.id AS id, f.content, f.kind, f.scope, f.strength, f.event_time,
             f.last_touch, f.op, f.keywords, f.predicate, f.superseded_by,
             bm25(fact_realqueries_fts) AS rank
      FROM fact_realqueries_fts JOIN facts f ON f.id = fact_realqueries_fts.fact_id
      WHERE fact_realqueries_fts MATCH ? AND f.status='active' AND f.superseded_by IS NULL
    `).all(match)
  } catch { return { hits: [], toks, kept: [], scores: [], unavailable: true } }
  const best = new Map()
  for (const r of rows) {
    if (exclude && exclude.has(r.id)) continue
    const score = -Number(r.rank || 0)
    const cur = best.get(r.id)
    if (!cur || score > cur.score) best.set(r.id, { fact: r, score, channel: 'RQ', why: '真实问法命中' })
  }
  const all = [...best.values()].sort((a, b) => b.score - a.score)
  return { hits: all.slice(0, Math.max(topK, RQ_TOP_N)), toks, kept: toks, scores: all.map((h) => h.score) }
}

/** Okapi BM25 单文档打分（BM25+ 非负 IDF）。零分布标定与候选打分共用同一实现 ——
 *  数学只写一遍，两处绝不可能算出不同的数（v3 教训：重复实现必然漂移）。
 *  m4：weightOf(t) 为查询词权重（扩展词 0.4×，其余 1×）；null 时全 1，原路径逐位不变。 */
function bm25Score(tf, dl, toks, stat, weightOf = null) {
  const N = stat.N
  let s = 0
  for (const q of toks) {
    const f = tf.get(q) || 0
    if (!f) continue
    const dfq = stat.df.get(q) || 0
    const idf = Math.log(1 + (N - dfq + 0.5) / (dfq + 0.5))
    s += (weightOf ? weightOf(q) : 1) * idf * (f * (BM25_K1 + 1)) / (f + BM25_K1 * (1 - BM25_B + BM25_B * dl / stat.avgdl))
  }
  return s
}

const docLen = (tf, id, stat) => stat.dl.get(id) || (tf ? [...tf.values()].reduce((a, b) => a + b, 0) : 0) || 1

/** A 通道通用度 b_j（v6.0）：**复用 channelBM25 本身**当量具，不另写一遍词面数学。
 *  做法：从有锚点的事件里采样 nQ 条**用户原话**当伪问题，逐条跑一遍词面通道（关掉 b_j 自身），
 *  把每张候选卡拿到的分累起来，最后除以 nQ —— 得到的是"这张卡平均每个问题挣多少词面分"，
 *  它同时含**出现频次**与**分值**两项，正是 hubness 的定义量（只在出现时取均值的估计量会把
 *  "每次都上榜"的便宜卡放过）。
 *  留一：伪问题所属事件自己的卡不计入（那是真匹配，不是通用度）。
 *  表里没有的卡 = 一次都没上榜 ⇒ bias 0（不罚）。 */
export function computeLexBias(sys, { nQ = 240, topK = 40 } = {}) {
  sys._ensurePool?.()
  const stat = getCorpusStats(sys)
  if (!stat.N) return new Map()
  const spans = sys.db.prepare(`
    SELECT s.session_id, s.start_seq, s.user_head FROM spans s
    WHERE COALESCE(s.informative,1)=1 AND LENGTH(s.user_head) >= 24 ORDER BY s.time
  `).all()
  if (!spans.length) return new Map()
  const spanCards = new Map()
  for (const e of sys.db.prepare('SELECT fact_id, session_id, start_seq FROM fact_evidence').all()) {
    const k = e.session_id + ':' + e.start_seq
    if (!spanCards.has(k)) spanCards.set(k, new Set())
    spanCards.get(k).add(Number(e.fact_id))
  }
  const rng = mulberry32(hashStr(stat.key))
  const sum = new Map()
  let used = 0
  for (let k = 0; k < nQ; k++) {
    const sp = spans[Math.floor(rng() * spans.length)]
    const key = sp.session_id + ':' + sp.start_seq
    const ex = spanCards.get(key) || new Set()
    const { hits } = channelBM25(sys, terms(sp.user_head), topK, stat, ex, false)
    for (const h of hits) {
      const id = Number(h.fact.id)
      sum.set(id, (sum.get(id) || 0) + h.score)
    }
    used++
  }
  const bias = new Map()
  for (const [id, s] of sum) bias.set(id, s / used)
  bias.nQ = used
  return bias
}

/** 事件（span）数 —— E 通道多重比较的次数。
 *  E 是事件级量：同一事件的姐妹卡共享同一条来源原话嵌入，235 张卡只有 54 个不同的 E 取值。
 *  对 235 做 Bonferroni 是把它当成 235 次独立检验 —— 实际只有 54 次，属于**过度校正**。
 *  用事件数才是对的；且事件数随语料增长得比卡数慢（一个 turn 抽多张卡），
 *  于是门槛随规模上升得更慢 ⇒ 召回对规模更不敏感。这是抗漂移的结构性一项。
 *  （A/S/Q 是卡级量，仍按卡数校正 —— 各通道用各自的检验单元，不混用。） */
/** 事件数 = E 通道的**检验单元数**（Bonferroni 的分母）。
 *  口径必须等于"实际参与检验的事件集"：有现行卡、且挂了锚点的事件。
 *  ⚠ 不能只数 fact_evidence 的 DISTINCT —— 那会把已归档/已被取代的卡所属事件也算进来，
 *  分母虚高 ⇒ 门槛虚高 ⇒ 漏报。 */
function spanCount(sys) {
  const r = stmt(sys, 'spanCount', `
    SELECT COUNT(DISTINCT fe.session_id || ':' || fe.start_seq) c FROM fact_evidence fe
    JOIN facts f ON f.id = fe.fact_id
    WHERE f.status='active' AND f.superseded_by IS NULL
  `).get()
  return Math.max(1, r?.c || 1)
}

/** 语料统计（DF/文档长度/均值）。v3 双路径：
 *  ① 进程内签名缓存命中 → 直接返回（评测/高频查询零成本）；
 *  ② meta corpus_sig 与活库签名一致 → corpus_df/corpus_len 增量表直读
 *     （Curator 已增量维护，免全量分词 —— 规模层：10 万卡冷启动从秒级降到毫秒级）；
 *  ③ 签名不一致（外部写入/半程 delta）→ 全量重算并写回表自愈。 */
function getCorpusStats(sys) {
  /* 2026-09-27 延迟优化：这条路径在 profiler 里占 **20.6% self time**，比预想高得多。
   * 原因不是 Map 重建（那是一次性的），而是**每次查询都要 prepare + 执行一条
   * `SELECT COUNT(*), MAX(id)` 签名查询**——语句准备本身就很贵，而它在缓存命中
   * 判定**之前**。在线路径是纯读的（写入只来自 Curator），所以语料代次只能由
   * Curator 推进：用一个内存里的 `_corpusGen` 计数器做快路径，写入方 bump 一下即可。
   * 没 bump 过就直接返回旧快照，省掉每查询一次的 SQL。
   * 失配仍会自愈：任何显式 bump 之外的入口（换库/外部写入）调用 bumpCorpusGen() 即可。
   * ⚠ 正确性前提：本优化假设**语料只由本进程的 Curator 写入**（隔离契约），
   *   写入路径统一走 markPoolDirty()（它会置 _corpusDirty）。若将来允许外部进程
   *   直写同一张 facts 表，必须在那个入口调 markPoolDirty()，否则 BM25 快照会过期。 */
  if (sys._bm25Stats && !sys._corpusDirty) return sys._bm25Stats
  // BM25 语料口径统一走 db.js 的 BM25_CORPUS_SQL（与 corpus_df / facts_fts / refreshCorpusSig 同源）
  const live = stmt(sys, 'bm25Corpus', BM25_CORPUS_SQL).get()
  const key = live.c + ':' + live.m
  if (sys._bm25Stats && sys._bm25Stats.key === key) { sys._corpusDirty = false; return sys._bm25Stats }
  const sig = stmt(sys, 'metaCorpusSig', "SELECT value FROM meta WHERE key='corpus_sig'").get()?.value
  if (sig === key && stmt(sys, 'corpusLenCnt', 'SELECT COUNT(*) c FROM corpus_len').get().c === live.c) {
    const df = new Map()
    for (const r of stmt(sys, 'corpusDfAll', 'SELECT term, df FROM corpus_df WHERE df > 0').all()) df.set(r.term, r.df)
    const dl = new Map(); let sumdl = 0
    for (const r of stmt(sys, 'corpusLenAll', 'SELECT fact_id, len FROM corpus_len').all()) { dl.set(r.fact_id, r.len || 1); sumdl += r.len || 1 }
    const st = { key, N: live.c, df, dl, avgdl: live.c ? sumdl / live.c : 1, spanN: spanCount(sys) }
    sys._bm25Stats = st
    sys._corpusDirty = false   // 快照已与库同步，走快路径
    return st
  }
  // 全量重算（首次 / 自愈）—— 与 BM25_CORPUS_SQL 同口径
  const rows = stmt(sys, 'factsActiveCK', "SELECT id, content, keywords FROM facts WHERE status='active' AND superseded_by IS NULL").all()
  const df = new Map(), dl = new Map()
  let sumdl = 0
  for (const r of rows) {
    const tf = termFreq(r.content + ' ' + (r.keywords || ''))
    let len = 0
    for (const [t, f] of tf) { len += f; df.set(t, (df.get(t) || 0) + 1) }
    dl.set(r.id, len || 1)
    sumdl += len || 1
  }
  const st = { key, N: rows.length, df, dl, avgdl: rows.length ? sumdl / rows.length : 1 }
  sys._bm25Stats = st
  // 写回增量表 + 签名（下次换进程走增量路径）
  // Phase 0 #1/#5：DELETE + 全部 INSERT + 签名在**同一个** withTxn 里（原先 DELETE 在事务外、BEGIN 在后，
  // 别的流程开着事务时 DELETE 会被并进去而自己的 BEGIN 抛错被吞 ⇒ 语料表被清空却没重填）。
  // 只读打开的库只算不写：内存里的快照照常返回，表留在原样。
  if (!isReadOnly(sys.db)) {
    try {
      const insDf = sys.db.prepare('INSERT INTO corpus_df(term,df) VALUES(?,?)')
      const insLen = sys.db.prepare('INSERT INTO corpus_len(fact_id,len) VALUES(?,?)')
      const setSig = sys.db.prepare("INSERT INTO meta(key,value) VALUES('corpus_sig',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value")
      withTxn(sys.db, () => {
        sys.db.exec('DELETE FROM corpus_df; DELETE FROM corpus_len;')
        for (const [t, d] of df) insDf.run(t, d)
        for (const [id, l] of dl) insLen.run(id, l)
        setSig.run(key)
      })
    } catch {} // 表写失败不影响本次结果（缓存已建），下次重试
  }
  return st
}

/** 池内卡的行缓存（id → row）：vecScan 与 calibrate 都要按 id 取 content，
 *  两池合并一次查询即可，按语料签名缓存（评测数百次查询只查一次库）。 */
function poolRows(sys, stat) {
  const p = sys._pool, a = sys._anchorPool
  const sig = stat.key + ':' + (p?.n || 0) + ':' + (a?.n || 0)
  if (sys._poolRows && sys._poolRows.sig === sig) return sys._poolRows.map
  const ids = new Set()
  if (p) for (let i = 0; i < p.n; i++) ids.add(p.ids[i])
  // 锚点池按**事件**存（无 ids），其卡组来自 _spanCards
  if (a?.keys) { for (const k of a.keys) for (const id of sys._spanCards?.get(k) || []) ids.add(id) }
  else if (a) for (let i = 0; i < a.n; i++) ids.add(a.ids[i])
  let map = new Map()
  if (ids.size) {
    const rows = stmt(sys, 'poolRowsByIds', `SELECT id, content, keywords, kind, scope, strength, event_time, last_touch, op, predicate
      FROM facts WHERE status='active' AND superseded_by IS NULL AND id IN (SELECT value FROM json_each(?))`)
      .all(JSON.stringify([...ids]))
    map = new Map(rows.map((r) => [r.id, r]))
  }
  sys._poolRows = { sig, map }
  return map
}

/** 池下标 → 行 的对齐数组（省掉 vecScan 每视图每卡一次 Map.get：2018×3 ≈ 6000 次/查询）。
 *  随 rows map 的对象身份失效（poolRows 换 map 时自然重建）。 */
function poolRowArr(sys, pool, rows) {
  const c = sys._poolRowArr || (sys._poolRowArr = new Map())
  let e = c.get(pool)
  if (e && e.rows === rows) return e.arr
  const arr = new Array(pool.n)
  for (let i = 0; i < pool.n; i++) arr[i] = rows.get(pool.ids[i]) || null
  c.set(pool, { rows, arr })
  return arr
}

/** 事件下标 → [{id, row}] 的对齐数组（E 视图每事件展开成卡组时用）。
 *  同上：把 spanCards.get(key) + rows.get(id) 两次哈希查找在池稳定期一次性做完。 */
function spanCardRows(sys, a, rows) {
  const cards = sys._spanCards
  const c = sys._spanCardRows
  if (c && c.anchor === a && c.cards === cards && c.rows === rows) return c.arr
  const arr = new Array(a.spans)
  for (let j = 0; j < a.spans; j++) {
    const ids = cards?.get(a.keys[j])
    const list = []
    if (ids) for (const id of ids) { const r = rows.get(id); if (r) list.push({ id, r }) }
    arr[j] = list
  }
  sys._spanCardRows = { anchor: a, cards, rows, arr }
  return arr
}

/** 稳定的"取前 k 大"候选表 —— 2026-09-27 延迟优化。
 *
 *  原实现是 `list.sort((a,b) => b.score - a.score).slice(0, topK)`：把 2018~5313 个
 *  候选**全部**物化成 {fact,score,...} 对象，再用 JS 比较器做一遍 O(n log n) 排序，
 *  最后丢掉除 topK(=12) 以外的全部 —— 99.4% 的对象生来就要被扔掉。
 *
 *  ⚠ 与原实现**逐项相同**的依据：Array.prototype.sort 是稳定排序（并列分数保持原序），
 *    这里的插入规则"新元素排在所有 score ≥ 它的元素之后"正是稳定降序的定义；
 *    而"score ≤ 当前第 k 名 ⇒ 必被丢弃"对稳定序同样成立（它会落在第 k 位之后）。
 *    ⇒ result() 的元素、顺序、分数与原版 slice 完全一致。
 *  这**不是**"提前 return"：每个候选都照常算分、照常参与竞争，只是没人为淘汰者分配对象。 */
class TopK {
  constructor(k) { this.k = k; this.a = [] }
  push(fact, score, channel, why) {
    const a = this.a, n = a.length
    if (n === this.k && !(score > a[n - 1].score)) return
    if (n === this.k) a.pop()
    /* LOCAL PATCH (2026-11-23): 检索修复第一期 —— 插入游标方向写反。原条件 `a[i-1].score >= score`
     * 从队尾向左走，维护出来的是**升序**数组；而淘汰端按"降序第 k 名 = a[n-1]"假设淘汰，
     * 两者组合的实际效果是"保留最先扫到的 k-1 项 + 全局最大 1 项"，第 2~k 名全部被拒。
     * 实测（快照库，查询「本地那个网页端口当时为啥要单独跑一个服务？」）：S 通道第 2 名
     * net 0.0849（fact #2059）被拒之门外，S/E 两通道各自只有 1 张真候选能进融合，
     * 且 zTop/routeWeights 读的 chan[t][0] 是最差卡 ⇒ 语义通道权重恒为 0。
     * 改为 `<` 恢复稳定降序：新元素排在所有 score ≥ 它的元素之后，a[n-1] 恒为第 k 名。 */
    let i = a.length
    while (i > 0 && a[i - 1].score < score) i--
    const it = { fact, score, channel, why }
    if (i === a.length) a.push(it); else a.splice(i, 0, it)
  }
  result() { return this.a }
}

/* ── 通道 S/E/Q：多视图语义检索（内容 / 原话锚点 / 生成式提问）──
   v3.1 教训：把两池结果 max 合并成"一票"会丢掉原话这一独立证据维度；拆成 RRF 双通道
   又会让"中等+中等"累积两票反超逐字命中（0.9497→0.8925）。v4 的正解是**每池各出一
   条独立列表**，在 z 空间按实测强度合并 —— 强度差被完整保留，不存在票数概念。
   v4.1 加第三个视图 Q（doc2query）：卡的措辞是断言式（"用户偏好 X"），查询是提问式
   （"我以前说过喜欢什么？"），同空间下余弦天然被措辞距离压低（实测目标卡内容 cos≈0.46、
   锚点 cos≈0.79）。Q 由 Curator 离线生成"用户会怎么问起这张卡"，把这层措辞差距**在
   索引侧消掉** —— 这是表示侧的结构性修复，不是融合侧的补丁。

   ⚠ v5.1 移除自适应 Rocchio 伪相关反馈（v2.1 引入）：
     它的前提（"首轮 top-k 是相关的"）在**无答案查询**上不成立，于是它把那几张"最不
     像的卡"的向量揉进查询 ⇒ 查询变得像自己挑出的反馈文档 ⇒ 这些文档必然高分。
     分数**自我实现**，而零分布却还是按**原查询**拟合的 ⇒ z 被凭空抬高（实测 A1 域外
     查询"周杰伦最新专辑"：全库口径 z_pop 仅 2.08，在线却报 10，撞上 Z_CAP）。
     关掉它：A1 弃权 0.80 → 0.95（20 条里恰好 1 条，正是 α=5% 的目标），
     而 G1/G2 的召回**一字未变**（0.833/1.0/0.897、0.971/1.0/0.979）—— 零收益、纯破坏。
     要在检索里补弱信号，正确的做法是在**索引侧**加视图（如 Q 通道），而不是让查询去
     贴近它自己挑出来的东西。 */
function channelVec(sys, qv, topK, null_, exclude, views) {
  const out = {}
  for (const t of VIEWS) out[t] = []
  if (!qv) return out
  const r0 = vecScan(sys, qv, topK, exclude, sys._spanOf)
  for (const t of views) out[t] = r0[t] || []
  out.spanMax = r0.spanMax      // 事件级锚点证据（两级检索的第一级输入）
  return out
}

/** 多视图向量扫描：每个可用视图池各出一条独立列表（纯内存乘加）。
 *  池全不可用时才退化到 SQL 全扫内容向量。 */
function vecScan(sys, qv, topK, exclude, spanOf) {
  const out = {}
  const rows = poolRows(sys, getCorpusStats(sys))
  const vs = vecScores(sys, qv)      // 全群分数与 calibrate 共用（见 vecScores）
  let any = false
  // 事件级证据（v5）：E 视图是"用户当时那句原话"的向量，姐妹卡共享同一条 ⇒ 它天然是
  // **事件级**量（同一事件内是常数）。边扫边记每个事件的最强锚点相似度。
  if (spanOf) out.spanMax = new Map()
  for (const tag of VIEWS) {
    const pool = sys[VIEW_POOL[tag]]
    out[tag] = []
    if (!pool || pool.n === 0) continue
    /* E 是**事件级**视图：扫的是事件（组内 max），再把事件的结论展开成该事件的卡列表。
     * 展开而不是只留事件：融合层按卡打分，事件结论必须先落到卡上才能参与竞争。
     * 同一事件的所有卡拿到同一个分数 —— 与"E 在事件内是常数"这一事实一致。 */
    if (tag === 'E' && pool.keys) {
      // 复用 calibrate 算好的逐事件分（见 vecScores）：同一查询内 E 视图只应算一遍。
      // 之前这里重扫 11392 个锚点向量，profiler 显示 vecScan+calibrate 合计 ~55% self time。
      const es = vs.e
      const cardRows = spanCardRows(sys, pool, rows)
      const topk = new TopK(topK)
      for (let j = 0; j < pool.spans; j++) {
        const s = es[j]
        /* ⚠ 原写作 `if (spanOf && !(out.spanMax.get(key) > s)) out.spanMax.set(key, s)`。
         *  锚点池的 keys 来自 Map 的键 ⇒ 事件键**唯一** ⇒ 这里的 get(key) 恒为 undefined
         *  （每个 j 只访问一次），条件恒真。去掉这次注定落空的哈希查找，语义不变。 */
        if (spanOf) out.spanMax.set(pool.keys[j], s)
        const ids = cardRows[j]
        if (!ids.length) continue
        for (let c = 0; c < ids.length; c++) {
          if (exclude && exclude.has(ids[c].id)) continue
          if (ids[c].r?.kind === 'policy') continue   // LOCAL PATCH (2026-11-23): m1.1 policy 退出检索池
          topk.push(ids[c].r, s, tag, VIEW_WHY[tag])
        }
      }
      out[tag] = topk.result()
      if (out[tag].length) any = true
      continue
    }
    const rowArr = poolRowArr(sys, pool, rows)
    const biasS = sys._biasS
    // 复用 calibrate 算好的逐槽位余弦（见 vecScores）：S/Q 两个视图的全群点积
    // 以前在这里要**再扫一遍**（profiler: vecScan 16.7% self time）。
    // ⚠ 旧版按卡锚点池（无 keys）走的正是这个分支，它属于 E 视图 ⇒ 必须取 vs.e 而不是 vs.s。
    const raw = (tag === 'E' ? vs.e : vs.s) || null
    const topk = new TopK(topK)
    for (let i = 0; i < pool.n; i++) {
      const r = rowArr[i]
      if (!r) continue
      if (exclude && exclude.has(pool.ids[i])) continue
      if (r.kind === 'policy') continue   // LOCAL PATCH (2026-11-23): m1.1 policy 退出检索池
      const s = raw[i] - (biasS?.[i] ?? 0)
      if (spanOf && tag === 'E') {
        const k = spanOf.get(pool.ids[i])
        if (k != null && !(out.spanMax.get(k) > s)) out.spanMax.set(k, s)
      }
      topk.push(r, s, tag, VIEW_WHY[tag])
    }
    out[tag] = topk.result()
    if (out[tag].length) any = true
  }
  if (!any) {
    // 退化路径（池不可用）：SQL 全扫内容向量
    const rs = stmt(sys, 'vecScanFb', "SELECT id,content,kind,scope,strength,event_time,last_touch,op,embedding FROM facts WHERE status='active' AND superseded_by IS NULL AND kind != 'policy' AND embedding IS NOT NULL LIMIT 3000").all()
    for (const r of rs) {
      if (exclude && exclude.has(r.id)) continue
      out.S.push({ fact: r, score: cosine(qv, decodeBlob(r.embedding)), channel: 'S', why: VIEW_WHY.S })
    }
    out.S.sort((a, b) => b.score - a.score)
    out.S = out.S.slice(0, topK)
  }
  return out
}

/* ── 通道 C：图扩散（种子=实体节点；衰减 0.5/跳；深度 2；节点≤300）──
   v2.0.1 修复：hub 节点逆频次降权。高频实体（如 <home>\.app、user）没有区分度，
   作为种子会把弱关联卡抬到直接命中之上 —— 激活值乘 1/log2(2+freq)。 */
function getGraphIndex(sys) {
  const nMeta = stmt(sys, 'gNodesMeta', 'SELECT COUNT(*) AS c, COALESCE(MAX(id),0) AS m FROM nodes').get()
  const eMeta = stmt(sys, 'gEdgesMeta', 'SELECT COUNT(*) AS c FROM edges').get()
  const sig = `${nMeta.c}:${nMeta.m}:${eMeta.c}`
  if (sys._graphCache && sys._graphCache.sig === sig) return sys._graphCache
  const freqOf = new Map()
  const nodeByCanon = new Map()
  for (const r of stmt(sys, 'gNodesAll', 'SELECT id, canonical, freq FROM nodes').all()) {
    freqOf.set(r.id, r.freq || 1)
    if (r.canonical != null) nodeByCanon.set(r.canonical, r.id)
  }
  const edgesByFact = new Map()
  const adjByNode = new Map()
  for (const e of stmt(sys, 'gEdgesAll', 'SELECT src, dst, fact_id FROM edges ORDER BY rowid').all()) {
    if (e.fact_id != null) {
      let fe = edgesByFact.get(e.fact_id)
      if (!fe) { fe = []; edgesByFact.set(e.fact_id, fe) }
      if (fe.length < 8) fe.push({ src: e.src, dst: e.dst })
    }
    let asrc = adjByNode.get(e.src)
    if (!asrc) { asrc = []; adjByNode.set(e.src, asrc) }
    asrc.push({ src: e.src, dst: e.dst, fact_id: e.fact_id })
    if (e.dst !== e.src) {
      let adst = adjByNode.get(e.dst)
      if (!adst) { adst = []; adjByNode.set(e.dst, adst) }
      adst.push({ src: e.src, dst: e.dst, fact_id: e.fact_id })
    }
  }
  return (sys._graphCache = { sig, freqOf, nodeByCanon, edgesByFact, adjByNode })
}

function channelGraph(sys, seedHits, topK, exclude) {
  if (!seedHits.length) return { hits: [] }
  const { freqOf, nodeByCanon, edgesByFact, adjByNode } = getGraphIndex(sys)
  const idf = (nid) => 1 / Math.log2(2 + (freqOf.get(nid) || 1))
  const seeds = new Map()
  for (const h of seedHits.slice(0, 8)) {
    for (const e of edgesByFact.get(h.fact.id) || []) {
      seeds.set(e.src, Math.max(seeds.get(e.src) || 0, h.score * idf(e.src)))
      seeds.set(e.dst, Math.max(seeds.get(e.dst) || 0, h.score * idf(e.dst)))
    }
    const sn = nodeByCanon.get(String(h.fact.subject).toLowerCase())
    if (sn) seeds.set(sn, Math.max(seeds.get(sn) || 0, h.score * idf(sn)))
  }
  if (!seeds.size) return { hits: [] }

  // 衰减 BFS
  const activation = new Map(seeds)
  let frontier = [...seeds.keys()]
  for (let depth = 1; depth <= 2 && activation.size < 300; depth++) {
    const next = []
    for (const id of frontier) {
      const base = activation.get(id) || 0
      const adj = adjByNode.get(id)
      if (!adj) continue
      for (let i = 0, lim = Math.min(adj.length, 24); i < lim; i++) {
        const e = adj[i]
        for (const nid of [e.src, e.dst]) {
          if (nid === id) continue
          const nv = base * 0.5 * (e.weight || 1)
          if ((activation.get(nid) || 0) < nv) { activation.set(nid, nv); next.push(nid) }
        }
      }
    }
    frontier = next.slice(0, 120)
  }

  // 激活节点 → 关联事实（经 edges.fact_id），批量单次查表消除 N+1
  const candFactIds = new Set()
  for (const [nid, act] of activation) {
    if (act < 0.1) continue
    const adj = adjByNode.get(nid)
    if (!adj) continue
    for (let i = 0; i < adj.length; i++) {
      if (adj[i].fact_id != null) candFactIds.add(adj[i].fact_id)
    }
  }
  if (!candFactIds.size) return { hits: [] }
  const factMap = new Map()
  for (const r of stmt(sys, 'graphFactsByIds', `
    SELECT f.* FROM facts f
    WHERE f.id IN (SELECT value FROM json_each(?)) AND f.status='active' AND f.superseded_by IS NULL AND f.kind != 'policy'
  `).all(JSON.stringify([...candFactIds]))) {
    factMap.set(r.id, r)
  }

  const hits = []
  const seen = new Set(seedHits.map((h) => h.fact.id))
  for (const [nid, act] of activation) {
    if (act < 0.1) continue
    const adj = adjByNode.get(nid)
    if (!adj) continue
    let taken = 0
    for (let i = 0; i < adj.length && taken < 6; i++) {
      const r = factMap.get(adj[i].fact_id)
      if (!r) continue
      taken++
      if (seen.has(r.id)) continue
      if (exclude && exclude.has(r.id)) continue
      seen.add(r.id)
      hits.push({ fact: r, score: act * 0.6, channel: 'C', why: '图扩散 act=' + act.toFixed(2) })
    }
  }
  hits.sort((a, b) => b.score - a.score)
  return { hits: hits.slice(0, topK) }
}

/** 技能卡相关性提取。
 *
 * 2026-09-27 修正：原实现只凭"词袋交集 ≥2"就带技能，**完全绕过显著性判定**。
 * 后果是实测抓到一次误注入：所有通道 z 都低于门槛（zTop E=3.51 < 6.66），
 * 注入却照样发生 —— 来自这条与事实卡无关的路径。也就是说，
 * α=5% 的误注入承诺**被技能分支单方面撕开了一个口子**。
 *
 * "程序性记忆独立于陈述性事实的弃权判定"这个设计意图保留（技能是"怎么做事"，
 * 不属于"发生过什么"的陈述），但**独立不等于无约束**：改为要求**归一化的证据强度**，
 * 即交集占查询词面的比例 ≥ SKILL_MIN_RATIO，取代原来的"绝对数 ≥2"。
 * 绝对数 2 在长查询上几乎必然满足（长查询词多），在短查询上又太松；
 * 比例判据对查询长度不敏感，且可用 A1 集直接测量误注入来裁决。
 */
const SKILL_MIN_RATIO = 0.34

function relevantSkills(sys, query, n = 3) {
  const qTf = termFreq(query)
  if (!qTf.size) return ''
  const strong = new Set()
  for (const [t] of qTf) if (t.length >= 2) strong.add(t)
  if (!strong.size) return ''
  const rows = stmt(sys, 'relevantSkills', 'SELECT * FROM skills ORDER BY id DESC LIMIT 40').all()
  const scored = []
  for (const s of rows) {
    const stf = termFreq(s.trigger + ' ' + s.steps + ' ' + s.pitfalls)
    let inter = 0
    for (const [t, f] of qTf) if (t.length >= 2 && stf.has(t)) inter += Math.min(f, stf.get(t))
    if (!inter) continue
    const ratio = inter / strong.size
    if (ratio >= SKILL_MIN_RATIO) scored.push({ s, inter, ratio })
  }
  scored.sort((a, b) => b.ratio - a.ratio || b.inter - a.inter)
  return scored.slice(0, n).map((x) => '- ' + x.s.trigger + '：' + clip(x.s.pitfalls, 80))
}

/* ── 分节注入（预算制；按变化频率升序排列 → prompt-cache 友好）──
   v2.0.1 修复预算语义：budget=单步上限(500)，sessionBudget=会话上限(2500)。
   此前把单步 500 当成会话总预算，第 4 条查询起注入被静默截断。 */
export function buildInjection(sys, fused, { budget = INJECT_BUDGET, sessionBudget = SESSION_BUDGET, sessionInjected = 0, query = '' } = {}) {
  const remain = Math.max(0, sessionBudget - sessionInjected)
  if (remain < 60) return ''
  const sections = { stable: [], temporal: [], episodes: [], said: [], skills: [] }
  /* 逐字孪生在**注入文本**里折叠（v6.4，开关 DEDUP_VERBATIM_TWIN）。放在这里而不是候选池里，是配对量出来的：
   *  折叠候选池 ⇒ @1 六条全升（甲 s1 +2.0／甲 t1 +2.7／乙 s1 +2.1／乙 t1 +2.7／G1 +2.6／G2 +0.5）
   *  但 @5 七条全降（甲 s5 −1.7／甲 t5 −3.1／乙 −1.8/−2.7／G1 r5 −6.0／G2 r5 −3.6／精确率 −2.9），
   *  而且 甲 会话级 top5 从 98.8(赢 v0.1 的 97.3) 掉到 97.1 ⇒ **把一条赢轴变成输轴** ⇒ 那个位置判死。
   *  机理也清楚：榜上留孪生等于给同一句话发 N 张彩票（任一张进前五就算命中），折叠只是把这张彩票换成别的会话的同类票。
   *  ⇒ 折叠只做一件不骗判据的事：**别让模型同一句读四遍**（省的是注入预算，不是名次）。 */
  const seenLine = new Set()
  for (const h of fused) {
    const f = h.fact
    const line = '- ' + f.content + (f.superseded_by ? '（已更新）' : '') + '  [' + h.channels + ']'
    if (DEDUP_VERBATIM_TWIN) {
      const k = String(f.content || '').replace(/\s+/g, '').slice(0, 120)
      if (k.length >= 24) { if (seenLine.has(k)) continue; seenLine.add(k) }
    }
    if (f.kind === 'preference' || f.kind === 'policy') sections.stable.push(line)
    else if (f.kind === 'environment' || f.kind === 'project') sections.temporal.push(line)
    // LOCAL PATCH (2026-10-03)：said 原话卡占 active 卡 76%，若任其进入 episodes，
    // 蒸馏出来的断言卡会被原话刷屏挤出注入。把 said 单独成节，输出时非 said 优先。
    else if (f.predicate === 'said') sections.said.push(line)
    else sections.episodes.push(line)
  }
  // 技能卡：与查询词面相关才带（relevantSkills），无重合不带技能节
  const skillLines = relevantSkills(sys, query, 3)
  let out = '【跨会话记忆（自动召回，可能不完整；若与当前问题无关请明说"记忆中无此信息"）】\n'
  const cap = Math.min(budget, remain)
  const parts = []
  if (sections.stable.length) parts.push('◆ 稳定画像\n' + sections.stable.slice(0, 6).join('\n'))
  if (sections.temporal.length) parts.push('◆ 环境与项目（含时间语义）\n' + sections.temporal.slice(0, 6).join('\n'))
  // LOCAL PATCH (2026-10-03)：相关经历里非 said 断言卡优先，said 原话最多补 2 条，总上限 4。
  {
    const epLines = [...sections.episodes.slice(0, 4), ...sections.said.slice(0, 2)].slice(0, 4)
    if (epLines.length) parts.push('◆ 相关经历\n' + epLines.join('\n'))
  }
  if (skillLines.length) parts.push('◆ 教训与技能\n' + skillLines.slice(0, 3).join('\n'))
  for (const p of parts) {
    if (estTokens(out + p) > cap) break
    out += (out.endsWith('\n') ? '' : '\n') + p + '\n'
  }
  return out.trim()
}

/* 2026-09-27 延迟优化：离线等价性比对的钩子。
 * 优化"只能改计算方式、不许改检索结果"是硬约束，而"结果没变"必须能被机器证明，不能靠嘴说。
 * 这里的做法是：把旧实现逐字抄一份到独立模块（ref-old.mjs），
 * 在**同一个进程**里对同一批查询跑新旧两套 calibrate，按 IEEE754 比特比较
 * {A,S,E,Q} 的 mu/sd/p0/atom/n/k 与 rho —— 只要有一处不逐位相同就红。
 * 这几个符号都是函数声明（已提升），放在文件末尾引用没有问题。
 * 在线路径完全不引用 __test，导出它不改变任何运行时行为。 */
export const __test = { calibrate, fitNull, biweightScale, medianSorted, pearson, pearsonMasked, channelBM25, channelToken, pmixExpand, getCorpusStats, vecScan, channelVec, spanAnchorScore, channelGraph, poolRows, calibScratch, cardSpanIdx, TopK, binaryEventScores, BINARY_POP, BINARY_E_THRESHOLD }
