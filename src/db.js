// db.js —— 存储层：单文件 SQLite 存储（memory.sqlite）
// 铁律#1：本库全部是可重建的物化视图，真源永远是宿主的会话存储（只读，经 SessionSource 适配器读）。
// 铁律#4：记忆最小单位=原子事实卡，必须挂证据链（fact_evidence）。
import { DatabaseSync } from 'node:sqlite'
import path from 'node:path'
import os from 'node:os'
import fs from 'node:fs'
import { markReadOnly, withTxn } from './txn.js'
import { reconcileAnchorStore, anchorStorePath } from './anchor-store.js'

export const SCHEMA_VERSION = 5

export const SCHEMA = `
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);

-- LOCAL PATCH (2026-10-11, steward): 记忆大管家冲突队列 —— 同 subject+同 action+同 object+方向相反的记忆对
CREATE TABLE IF NOT EXISTS conflicts(
  fact_id_a INTEGER NOT NULL,
  fact_id_b INTEGER NOT NULL,
  subject TEXT DEFAULT '',
  action TEXT DEFAULT '',
  object TEXT DEFAULT '',
  direction_a TEXT DEFAULT '',
  direction_b TEXT DEFAULT '',
  time INTEGER,
  status TEXT DEFAULT 'open',          -- open|resolved|ignored
  level TEXT DEFAULT 'file',           -- file|project（冲突粒度）
  PRIMARY KEY(fact_id_a, fact_id_b)
);
CREATE INDEX IF NOT EXISTS idx_conflicts_status ON conflicts(status);

-- LOCAL PATCH (2026-10-11, v8.0): 记忆 token 化底层索引 —— 每张卡的重要 token 集合（大管家状态机/冲突/遗忘/自省的数据源）
CREATE TABLE IF NOT EXISTS fact_tokens(
  fact_id INTEGER NOT NULL,
  token TEXT NOT NULL,
  weight REAL DEFAULT 1.0,
  idf REAL DEFAULT 0,
  tf INTEGER DEFAULT 1,
  PRIMARY KEY(fact_id, token)
);
CREATE INDEX IF NOT EXISTS idx_ft_token ON fact_tokens(token);

-- 多分辨率证据层（experiential）：由 user/message 事件切分的 turn span
CREATE TABLE IF NOT EXISTS spans(
  session_id TEXT NOT NULL,
  start_seq  INTEGER NOT NULL,
  end_seq    INTEGER NOT NULL,
  time       INTEGER NOT NULL,
  user_head  TEXT DEFAULT '',
  assistant_tail TEXT DEFAULT '',
  tools      TEXT DEFAULT '[]',
  errors     INTEGER DEFAULT 0,
  tokens     INTEGER DEFAULT 0,
  informative INTEGER DEFAULT 1,   -- 事件是否具备检索资格（v5.3 事件资格门，见下）
  PRIMARY KEY(session_id, start_seq)
);

-- ⚠ informative 的含义（2026-09-27 真实规模下才暴露）：
-- span 是**经历层**，每一条都是真实发生过的对话，不删。但**检索与判定的原子单元是事件**，
-- 事件靠 span_anchor 的原话向量被检索到 —— 而"用户说了什么"如果是零信息量的控制语
-- （"继续""试试""结束没""做"），它就不可能被当成查询命中，留在锚点池里只会制造 hubness。
-- 实测真实语料 6195 个 span 里：user_head="继续" 一个字符串就占 455 条（7.3%），
-- 长度≤3 且全库出现≥3 次的填充轮合计 783 条（12.6%）。
-- 这些轮**不删 span**（那是历史），只撤销它们的**检索资格**：informative=0 的 span
-- 不建锚点、不参与事件级打分、不产出事实候选。判据由 jobTriage 批量算，见 curator.js。

-- 原子事实卡（semantic/factual）：A-Mem 式结构化 + Mem0 算子 + Zep 双时态
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  scope TEXT NOT NULL DEFAULT 'global',      -- global | agent | session（Mem0 多作用域）
  subject TEXT NOT NULL,
  predicate TEXT NOT NULL,                   -- prefers|avoids|is|policy|uses|constraint|issue|project
  object TEXT NOT NULL,
  content TEXT NOT NULL,                     -- 注入用的一句话卡片
  keywords TEXT DEFAULT '',                  -- 事实增强键（LongMemEval 优化，空格分隔）
  kind TEXT DEFAULT 'preference',            -- preference|policy|environment|project|tool
  confidence REAL DEFAULT 0.5,
  strength REAL DEFAULT 1.0,                 -- 遗忘动力学变量（衰减×强化）
  last_touch INTEGER,
  op TEXT DEFAULT 'ADD',                     -- ADD|UPDATE|DELETE|NOOP（Mem0 算子）
  event_time INTEGER,                        -- 双时态：事实何时为真
  ingest_time INTEGER,                       -- 双时态：何时被观测
  superseded_by INTEGER,                     -- 版本链：被谁取代（不物理删，可回放）
  status TEXT DEFAULT 'pending',             -- pending|active|cold
  embedding BLOB,                            -- Float32Array(512)（可由 Curator 补齐）
  session_id TEXT,                           -- v3 溯源：产生此卡的会话（铁律#4 证据链的锚点）
  start_seq INTEGER,                         -- v3 溯源：turn span 起点
  end_seq INTEGER                            -- v3 溯源：turn span 终点
);
CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(status, scope);
CREATE INDEX IF NOT EXISTS idx_facts_sp ON facts(subject, predicate);
-- v8.1：写路径 qSame 归并查询（scope/predicate/object 等值）原为全表扫描，
-- 实测事务内 26 次查询 575ms（写回合卡顿根源之一）。此索引使其走等值查找。
CREATE INDEX IF NOT EXISTS idx_facts_scope_pred_obj ON facts(scope, predicate, object);

-- FTS5 词面通道：内容为分词后文本（英文词 + 中文双字），unicode61 即可正确切分。
-- 注意：必须是普通 FTS5 表（不带 content=''）。contentless 表不支持 DELETE，幂等重建做不了。
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(tok);

-- 证据链：事实卡 ↔ 对话原文（faithfulness 的硬约束）
CREATE TABLE IF NOT EXISTS fact_evidence(
  fact_id INTEGER NOT NULL,
  session_id TEXT NOT NULL,
  start_seq INTEGER NOT NULL,
  end_seq INTEGER NOT NULL,
  time INTEGER,
  PRIMARY KEY(fact_id, session_id, start_seq)
);
-- 出处的**反查**索引：verbatim 与 anchors 都是"每条 span 问一次这个事件有没有现行卡"的相关子查询
-- （curator.js 的 NOT EXISTS / EXISTS，按 session_id+start_seq 过滤）。
-- 主键 (fact_id, session_id, start_seq) 的自动索引以 fact_id 打头，服务不了这个前缀 ⇒ 每条 span 全表扫。
-- 实测（同一份活库副本）：没有它，稳态 verbatim 一拍 **10.7~12.5 秒**，而它返回 **candidates=0、一行都不写**
-- ＝"扫十二秒、什么也不做"，每 30 秒一拍 ⇒ 2026-09-28 工具计时日志里 207 条 / 30.0 分钟的主线程冻结。
-- 建上它：同一个查询 12 ms，返回行数一致（0 行）；EXPLAIN QUERY PLAN 从 "SCAN f2" 变 "SEARCH f2 USING INDEX"。
-- ⚠ 2026-10-01 补账：**上面那个绝对秒数不是常数** —— 无索引的全表扫随 fact_evidence 行数近似线性漂移，
--   10.7~12.5 秒对应的是**约 8 倍于当天语料**的放大实验（reports/red-triage.md d6：865 → 9415 ms 线性，
--   而带索引恒定 13 ms）。当天语料下无索引只有 0.84~1.63 秒（2026-10-01 连跑五遍）、带索引 15~19 ms ⇒ 56~86×。
--   ⚠ 更要紧的是：同一份语料、同一段代码，无索引那一格五遍读数 860／841／1627／1224／1182 ms **三遍在 1200 ms 那条产品预算线内、两遍在线外**
--   （860／841／1182 在内、1627／1224 在外）⇒ 拿绝对线当门，同一份输入都会时红时绿。能承重的只有比值。
--   （triage 的 84× 是查询耗时口径，不是主线程占用口径，别混用。）
--   活判据在 bin/verify-maintenance-cost.mjs 的 ④ 红对照：同副本先量带索引基线、再 DROP 索引，断言 ≥5×。
CREATE INDEX IF NOT EXISTS idx_fe_session_seq ON fact_evidence(session_id, start_seq);

-- 实体与双时态边（associative）：与 v0.1 关键差异 —— scope=global 全局唯一
CREATE TABLE IF NOT EXISTS nodes(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  canonical TEXT UNIQUE,
  aliases TEXT DEFAULT '[]',
  kind TEXT DEFAULT 'entity',
  freq INTEGER DEFAULT 1,
  summary TEXT DEFAULT '',
  updated_at INTEGER
);
CREATE TABLE IF NOT EXISTS edges(
  src INTEGER NOT NULL, dst INTEGER NOT NULL, kind TEXT NOT NULL,
  event_from INTEGER, event_to INTEGER,
  weight REAL DEFAULT 1,
  ingest_at INTEGER,
  fact_id INTEGER,
  PRIMARY KEY(src, dst, kind, event_from)
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_fact ON edges(fact_id);

-- 技能卡（procedural）：填补生产界空白的程序性记忆
CREATE TABLE IF NOT EXISTS skills(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  trigger TEXT NOT NULL,
  steps TEXT DEFAULT '',
  pitfalls TEXT DEFAULT '',
  success_rate REAL DEFAULT 1.0,
  uses INTEGER DEFAULT 0,
  last_used_at INTEGER,
  evidence TEXT DEFAULT ''
);

-- 投影水位（增量幂等的基石）
CREATE TABLE IF NOT EXISTS watermark(
  session_id TEXT PRIMARY KEY,
  projected_max_seq INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

-- Curator 作业账本（预算制 + 断点续跑）
CREATE TABLE IF NOT EXISTS curator_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job TEXT, started_at INTEGER, finished_at INTEGER,
  processed INTEGER DEFAULT 0, budget INTEGER, interrupted INTEGER DEFAULT 0, note TEXT
);

-- 注入决策轨迹（v7.0）：每次 pre-step 走到哪一步就记一行 —— 宿主日志没有可读落点，
-- 而"没注入"有五种原因（非 enter / 没 sessionId / step>1 / 预算满 / 检索弃权 / 异常被吞），
-- 只有磁盘上的行能分辨。由 bin/verify-live-turn.mjs 读，保留最近 800 行。
CREATE TABLE IF NOT EXISTS recall_trace(
  ts INTEGER, session_id TEXT, turn INTEGER, step INTEGER, outcome TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS recall_trace_ts ON recall_trace(ts DESC);

-- 【遗留 · v7.0 起不再写也不再读】生成式抽取时代的断点表（做过抽取的 span 不再重复调用）
CREATE TABLE IF NOT EXISTS llm_done(
  span_key TEXT PRIMARY KEY,
  at INTEGER NOT NULL
);

-- BM25 语料统计增量表（规模层）：DF/文档长度由 Curator 在状态迁移处增量维护，
-- 换进程/失效后免全量重算。meta corpus_sig 记录签名，不一致即全量自愈。
CREATE TABLE IF NOT EXISTS corpus_df(term TEXT PRIMARY KEY, df INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS corpus_len(fact_id INTEGER PRIMARY KEY, len INTEGER NOT NULL);

-- 来源原话锚点（v3.1 episodic anchor）：卡片内容向量之外的第二个索引 —— 该卡证据链
-- span.user_head 的嵌入。抽象语义（卡）+ 原话逐字痕迹（锚）双通道，G1 类"用户原话
-- 再提起"的召回直接受益。meta anchor_version 与嵌入器版本锁定（换模型即全量重建）。
-- ⚠ v5.1 起**废弃**：锚点是**事件级**量（姐妹卡共享同一条原话，存 235 行只有 59 个
-- 不同取值），且单向量装不下多尺度。改由 span_anchor 承接，本表仅为兼容保留。
CREATE TABLE IF NOT EXISTS fact_anchor(
  fact_id INTEGER PRIMARY KEY,
  embedding BLOB NOT NULL
);

-- 事件级多尺度锚点（v5.1）：**检索与判定的原子单元是事件，锚点就该按事件存**。
-- 一个事件 = span.user_head 的 ① 整段向量 + ② 覆盖式滑动窗口向量组（seq 0 = 整段，
-- seq ≥ 1 = 窗口）。召回时事件得分 = 其全部锚点向量的 max。
-- 为什么必须多尺度：单向量把整段原话压成一个点，用户只**引用其中一段**时，那段的语义
-- 被其余内容稀释（语义稀释）。稀释只在锚点视图成立 —— 卡内容是短断言，没有稀释余地，
-- 实测内容视图改多向量反而更差（0.981 → 0.963）。
-- 实测 G2 片段查询的事件识别准确率：整段锚点 0.600 → 窗口锚点 0.971（目标事件平均
-- 排名 2.40 → 1.00）。
CREATE TABLE IF NOT EXISTS span_anchor(
  span_key TEXT NOT NULL,
  seq INTEGER NOT NULL,
  embedding BLOB NOT NULL,
  PRIMARY KEY(span_key, seq)
);

-- 通用度偏置 b_j（v5.2 双向中心化）：每张卡 / 每个事件在**真实查询分布**上的平均得分。
-- 为什么需要它：同一查询下 z=(s-μ_q)/σ_q 是**单调变换** ⇒ 通道内排序完全由原始余弦
--   决定，零分布只影响门限与跨通道权重。于是排序直接暴露在 hubness 上 —— 模板卡
--   （"用户要求复核时只读…""你在执行任务图中的一个节点…"）对**任何**查询都偏高，
--   长期霸占 rank1。词面通道有 IDF 抑制高频词，语义通道此前没有任何对应机制。
-- 正解是双向中心化（two-way ANOVA 残差）：s(q,j) = a_q + b_j + ε_qj，
--   a_q = 查询难易（已有的 per-query 零分布）、b_j = 卡自身的通用度（本表）。
--   只有 ε_qj 是"这一问 × 这一卡"的**特异匹配**信号；b_j 是卡的属性、与查询无关，
--   必须从证据里扣掉。推荐系统的 baseline predictor、心理测量的题目难度、
--   IR 的 score normalization 都是同一件事。
-- ⚠ 伪查询集必须是**真实用户原话**，不能用卡自身代替（实测 bin/hubnull.mjs）：
--   卡自身版 b_j 与真实原话版的相关系数只有 0.520，且 R@5 增益**为零**（0.667→0.667）。
--   原因：用户原话是长指令、卡内容是短断言，两个分布不同 ⇒ "匹配很多别的卡"
--   不等于"匹配很多提问"。真实原话版实测 R@5 0.667 → 0.759。
-- ⚠ 计算时**排除该卡自己所属 span 的原话**（留一法）：否则 b_j 被"自己命中自己"抬高，
--   查询到来时反而把正确卡罚掉。
CREATE TABLE IF NOT EXISTS score_bias(
  view TEXT NOT NULL,          -- 'S' = 卡内容视图（key=fact_id）｜'E' = 事件锚点视图（key=span_key）
  key  TEXT NOT NULL,
  bias REAL NOT NULL,
  n    INTEGER NOT NULL,       -- 参与平均的伪查询条数（诊断用；条数过少时该值不可信）
  PRIMARY KEY(view, key)
);

-- 【遗留 · v7.0 起不再写也不再读】生成式检索视图（doc2query）：当年 M 路径用生成式模型给每张卡
-- 写"用户将来会怎么问起它"，嵌成第三个索引。表留着只为老库能按同一份 DDL 打开；
-- 新架构不产生它的数据，读侧也删了读者（留空壳比删掉更差，实测见 recall.js 的 VIEWS 注释）。
-- 动机（v3 诊断实证）：卡内容是裁剪过的**断言式**短句，用户查询是**提问式**口语，
-- 两者的语义距离远 —— G1 召回弱的根因不是"库里没有这张卡"，而是"卡的措辞不贴近原话"。
-- 融合层再怎么改也修不掉表示层的缺口；生成式视图把"答案式表述"翻译成"提问式表述"，
-- 直接缩短这段距离（Nogueira et al. doc2query 的思想，移植到记忆检索）。
CREATE TABLE IF NOT EXISTS fact_query(
  fact_id INTEGER PRIMARY KEY,
  text TEXT NOT NULL,
  embedding BLOB NOT NULL
);
`

export const estTokens = (s) => Math.ceil((String(s || '').length) / 2) // CJK 保守估计：2 字符 ≈ 1 token
export const clip = (s, n) => (String(s || '').length > n ? String(s).slice(0, n) + '…' : String(s || ''))
export const nowMs = () => Date.now()

/** 默认库路径：$WEAVE_HOME（缺省 ~/.weave）/memory.sqlite。
 *  这是"长驻进程独占的那个库"的路径 —— CLI 的写命令（ingest/curate）默认拒绝写它，
 *  要么显式 --db 指到别处，要么 --allow-live-write（Phase 0 #8）。 */
export function defaultDbPath() {
  const home = process.env.WEAVE_HOME && process.env.WEAVE_HOME.trim()
    ? path.resolve(process.env.WEAVE_HOME)
    : path.join(os.homedir(), '.weave')
  return path.join(home, 'memory.sqlite')
}

/**
 * 打开记忆库。
 * 读写模式：建表 + 记 schema 版本 + 迁移（与原行为一致，全部幂等）。
 * 只读模式（Phase 0 #5）：文件必须已存在；**不跑任何 DDL/迁移**，连接以 { readOnly: true } 打开 ——
 *  SQLite 自己就会拒绝一切写入，withTxn 另外加一层可读的错误（'Weave is open read-only'）。
 *  老库缺列/缺表时，只读模式不修补：查询会如实报 no such column，而不是悄悄改文件。
 * @param {string} [dbPath]
 * @param {{readOnly?: boolean}} [opts]
 */
export function openMemoryDb(dbPath = defaultDbPath(), { readOnly = false } = {}) {
  if (readOnly) {
    if (!fs.existsSync(dbPath)) throw new Error('Weave: database not found: ' + dbPath)
    const ro = new DatabaseSync(dbPath, { readOnly: true })
    markReadOnly(ro)
    ro.exec('PRAGMA busy_timeout=5000; PRAGMA mmap_size=0; PRAGMA temp_store=MEMORY;')
    return ro
  }
  fs.mkdirSync(path.dirname(dbPath), { recursive: true })
  const db = new DatabaseSync(dbPath)
  // v8.1：wal_autocheckpoint=250（~1MB）让 WAL checkpoint 更小更频繁，
  // 把原来 4MB 一次的长尖峰（实测可致主线程 >400ms 冻结）切成短尖峰。
  db.exec('PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000; PRAGMA journal_size_limit=33554432; PRAGMA wal_autocheckpoint=250; PRAGMA cache_size=-8192; PRAGMA mmap_size=0; PRAGMA temp_store=MEMORY;')
  db.exec(SCHEMA)
  db.prepare("INSERT INTO meta(key,value) VALUES('schema_version',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value")
    .run(String(SCHEMA_VERSION))
  migrateSchemaV3(db)
  migrateSpansInformative(db)
  migrateAnchorSidecarCols(db)
  migrateFts(db)
  // Phase 0 #7：上次全量重建若停在"元数据已提交、改名未完成"之间，在这里把改名补完。
  reconcileAnchorStore(db, anchorStorePath(dbPath))
  return db
}

/**
 * v5.3 迁移：spans 补 informative 列。CREATE TABLE IF NOT EXISTS 不会给已存在的表加列，
 * 老库必须显式 ALTER —— 否则 _ensureAnchors 的 WHERE informative=1 会直接报 no such column。
 */
function migrateSpansInformative(db) {
  try {
    const cols = db.prepare('PRAGMA table_info(spans)').all().map((c) => c.name)
    if (!cols.includes('informative')) db.exec('ALTER TABLE spans ADD COLUMN informative INTEGER DEFAULT 1')
  } catch (e) {
    // 迁移失败必须喊出来：静默降级会让"过滤没生效"看起来像"过滤没东西可滤"
    console.error('[memory2] spans.informative 迁移失败：' + String(e?.message || e))
  }
}

/**
 * LOCAL PATCH (2026-11-25, u5): span_anchor 补 off / len 两列（锚点 sidecar 化的元数据列）。
 * 必须在**打开库时**就保证存在：写路径（setAnchor / jobAnchors / _ensureAnchors）一上来就
 * 引用这两列，等不到一次性 BLOB 搬迁（migrateAnchorsToSidecar，由维护脚本显式跑）。
 * 幂等：列已在即跳过。失败要喊出来——静默会让锚点写入整批失败。
 */
function migrateAnchorSidecarCols(db) {
  try {
    const cols = db.prepare('PRAGMA table_info(span_anchor)').all().map((c) => c.name)
    if (!cols.includes('off')) db.exec('ALTER TABLE span_anchor ADD COLUMN off INTEGER')
    if (!cols.includes('len')) db.exec('ALTER TABLE span_anchor ADD COLUMN len INTEGER')
  } catch (e) {
    console.error('[memory2] span_anchor off/len 迁移失败：' + String(e?.message || e))
  }
}

/**
 * v3 迁移：facts 补溯源三列（v2 及更早的落库把候选上的 session_id/start_seq/end_seq
 * 丢了，导致证据链 fact_evidence 全空 —— 铁律#4 名存实亡）。旧库 ALTER 补列后，
 * 按 event_time=span.time + object 出现在 user_head 中反演回填证据链。
 */
function migrateSchemaV3(db) {
  const cols = db.prepare("PRAGMA table_info(facts)").all().map((c) => c.name)
  for (const col of ['session_id', 'start_seq', 'end_seq']) {
    if (!cols.includes(col)) db.exec('ALTER TABLE facts ADD COLUMN ' + col + (col === 'session_id' ? ' TEXT' : ' INTEGER'))
  }
  const done = db.prepare("SELECT value FROM meta WHERE key='evidence_backfill'").get()?.value
  if (done === '1') return
  const cards = db.prepare(`
    SELECT f.id, f.object, f.event_time FROM facts f
    WHERE f.session_id IS NULL AND f.event_time IS NOT NULL
  `).all()
  const spansByTime = db.prepare('SELECT session_id, start_seq, end_seq, user_head FROM spans WHERE time=?')
  const ins = db.prepare('INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time) VALUES(?,?,?,?,?)')
  const setSrc = db.prepare('UPDATE facts SET session_id=?, start_seq=?, end_seq=? WHERE id=?')
  let n = 0
  for (const c of cards) {
    const spans = spansByTime.all(c.event_time)
    if (!spans.length) continue
    const key = String(c.object || '').slice(0, 8)
    const hit = spans.find((s) => key && s.user_head.includes(key)) || (spans.length === 1 ? spans[0] : null)
    if (!hit) continue
    ins.run(c.id, hit.session_id, hit.start_seq, hit.end_seq, c.event_time)
    setSrc.run(hit.session_id, hit.start_seq, hit.end_seq, c.id)
    n++
  }
  db.prepare("INSERT INTO meta(key,value) VALUES('evidence_backfill','1') ON CONFLICT(key) DO UPDATE SET value=excluded.value").run()
  if (n) console.error('[memory2] v3 迁移：回填证据链 ' + n + ' 条')
}

/**
 * 索引迁移：fts_version 记录"分词规则 + 索引结构"版本。
 * v2=普通 FTS5 表；v3=分词规则升级（snake_case 分段）→ FTS 重建回填。
 * 注意：嵌入向量与 fts_version 无关 —— 全量重嵌由 MemorySystem.init() 按
 * embed_version 判定（异步，因为推理是异步的），此处不做。
 */
function migrateFts(db) {
  const ver = db.prepare("SELECT value FROM meta WHERE key='fts_version'").get()?.value
  if (ver === '3') return
  const ddl = db.prepare("SELECT sql FROM sqlite_master WHERE name='facts_fts'").get()?.sql || ''
  if (ddl.includes("content=''")) db.exec('DROP TABLE IF EXISTS facts_fts; ' + "CREATE VIRTUAL TABLE facts_fts USING fts5(tok);")
  backfillFts(db)
  db.prepare("INSERT INTO meta(key,value) VALUES('fts_version','3') ON CONFLICT(key) DO UPDATE SET value=excluded.value").run()
}

/** 全量回填 FTS：active 事实 → 分词文本入索引（幂等：先清空） */
export function backfillFts(db) {
  const rows = db.prepare("SELECT id, content, keywords FROM facts WHERE status='active'").all()
  db.exec('DELETE FROM facts_fts')
  const ins = db.prepare('INSERT INTO facts_fts(rowid, tok) VALUES(?, ?)')
  for (const r of rows) ins.run(r.id, indexableText(r.content + ' ' + (r.keywords || '')))
  return rows.length
}

/** 单条事实的 FTS 同步（转正为 active 时调用；rowid=facts.id 保证 JOIN 正确） */
export function syncFactFts(db, factId, content, keywords) {
  try {
    db.prepare('DELETE FROM facts_fts WHERE rowid=?').run(factId)
    db.prepare('INSERT INTO facts_fts(rowid, tok) VALUES(?, ?)')
      .run(factId, indexableText(content + ' ' + (keywords || '')))
  } catch {} // FTS 失败不阻断主流程（通道 B/C 兜底）
}

/**
 * LOCAL PATCH (2026-11-25, u5): FTS5 / fact_tokens 陈旧条目清理（维护函数，幂等）。
 *
 * 病（快照实测 2026-11-25）：facts 有 status 流转（maintain() 的 active→cold→archived
 * 时间衰减、forgetMatch() 的软归档、jobFinalize 的 REJECT→cold）与 superseded_by 版本链，
 * 但这些流转入口只改 facts 本身，**不清 FTS5 行、不清 fact_tokens 行**（dedup 退役路径
 * 的 dropFts 是唯一清 FTS 的地方，且它也不清 fact_tokens）⇒ 死记忆仍留在词面索引里：
 * 4,903 条 FTS 行中 1,097 条（22.4%）对应的 fact 已非 active/已被取代。
 * 读侧全部 facts_fts 查询都带 `status='active' AND superseded_by IS NULL` 过滤
 * （recall.js ftsMatch / entLicense / channelPolicy / 评测基线），所以这些死条目
 * 不改变检索结果，只是拖慢 MATCH 并让"索引里有死记忆"这件事无法审计。
 *
 * 修：一个维护函数把语料口径外（status != 'active' 或 superseded_by 非空或 facts 行
 * 已不存在）的条目从 facts_fts 与 fact_tokens 中移除。由 curator.js jobSteward 在
 * maintain()（状态流转发生的那一拍）之后调用；也可独立调用做一次性清理。
 *
 * 返回 { ftsPruned, tokensPruned, ftsAfter, tokensAfter }。
 */
export function pruneStaleFts(db) {
  const ftsBefore = db.prepare('SELECT COUNT(*) c FROM facts_fts').get().c
  const tokensBefore = db.prepare('SELECT COUNT(*) c FROM fact_tokens').get().c
  // Phase 0 #1：两条 DELETE 在同一个 withTxn 里（原先手写 BEGIN/COMMIT/ROLLBACK）。
  withTxn(db, () => {
    // ① FTS5：rowid = facts.id；语料口径 = active 且未被取代（与 BM25_CORPUS_SQL 同一口径）。
    //    facts 行已物理消失的（历史删除）也一并清。
    db.exec(`
      DELETE FROM facts_fts WHERE rowid IN (
        SELECT t.rowid FROM facts_fts t
        LEFT JOIN facts f ON f.id = t.rowid
        WHERE f.id IS NULL OR f.status != 'active' OR f.superseded_by IS NOT NULL
      )
    `)
    // ② fact_tokens：同一口径。token 内核的全量同步（syncFactTokens）只重写 active 卡、
    //    从不删离场卡的行，这里补上删除的一半。
    db.exec(`
      DELETE FROM fact_tokens WHERE fact_id NOT IN (
        SELECT id FROM facts WHERE status='active' AND superseded_by IS NULL
      )
    `)
  })
  const ftsAfter = db.prepare('SELECT COUNT(*) c FROM facts_fts').get().c
  const tokensAfter = db.prepare('SELECT COUNT(*) c FROM fact_tokens').get().c
  return { ftsPruned: ftsBefore - ftsAfter, tokensPruned: tokensBefore - tokensAfter, ftsAfter, tokensAfter }
}

/** v7.0：这里原先导出 defaultLlmHome()（生成式模型的凭证锚点）。
 *  本系统不持有任何模型凭证、不读 .credentials.yaml ⇒ 函数与其读取路径一并删除。 */

/** 分词：英文/数字词 + 中文双字（检索与哈希嵌入共用同一定义，数学只写一遍）。
 * v2.1：长 snake_case 词（>10 字符且含下划线，如 dev_mode_subagent）额外按段补充入集
 * —— 整词保留保住 max_tokens 类 API 精确匹配，分段补齐子词可查性。 */
export function terms(text) {
  const out = new Set()
  const s = String(text || '').toLowerCase()
  for (const w of s.split(/[^a-z0-9_\u4e00-\u9fff]+/)) {
    if (w.length >= 2) out.add(w)
    if (w.length > 10 && w.includes('_')) for (const seg of w.split('_')) if (seg.length >= 2) out.add(seg)
  }
  const cjk = s.replace(/[^\u4e00-\u9fff]/g, '')
  for (let i = 0; i + 1 < cjk.length; i++) out.add(cjk.slice(i, i + 2))
  // 中文单字也收（人名/短实体）
  for (const m of s.matchAll(/[\u4e00-\u9fff]/g)) out.add(m[0])
  return out
}

/** 词频表（与 terms 同源分词：英文词 + CJK 双字 + 单字 + snake_case 分段），供 BM25 与语料统计共用 */
export function termFreq(text) {
  const tf = new Map()
  const s = String(text || '').toLowerCase()
  const bump = (t, f = 1) => tf.set(t, (tf.get(t) || 0) + f)
  for (const w of s.split(/[^a-z0-9_\u4e00-\u9fff]+/)) {
    if (w.length >= 2) bump(w)
    if (w.length > 10 && w.includes('_')) for (const seg of w.split('_')) if (seg.length >= 2) bump(seg)
  }
  const cjk = s.replace(/[^\u4e00-\u9fff]/g, '')
  for (let i = 0; i + 1 < cjk.length; i++) bump(cjk.slice(i, i + 2))
  for (const m of s.matchAll(/[\u4e00-\u9fff]/g)) bump(m[0])
  return tf
}

/* ── BM25 语料统计增量维护（规模层）────────────────────────
 * corpus_df（词→文档频次）/ corpus_len（卡→词长度）由 Curator 在事实状态迁移处
 * 调 corpusDelta 增量加减；meta corpus_sig 存活库签名 (active数, maxId)。
 * 读侧：签名一致 → 增量表直读（O(行) 免全量分词）；不一致 → 全量重算自愈。 */

/* BM25 语料的口径（N / 签名）—— **必须与 corpus_df / corpus_len / facts_fts 三者一致**。
 * 单一事实源，避免"这里算 N、那里不算"的静默错位。 */
export const BM25_CORPUS_SQL =
  "SELECT COUNT(*) c, COALESCE(MAX(id),0) m FROM facts WHERE status='active' AND superseded_by IS NULL"

/** 单卡语料增量：sign=+1 卡入语料（ADD/UPDATE 新版），sign=-1 卡出语料（被取代/归档）。
 * 文本口径必须与全量重算一致：content + ' ' + keywords。 */
export function corpusDelta(db, factId, text, sign) {
  const tf = termFreq(text)
  let len = 0
  for (const [t, f] of tf) {
    len += f
    if (sign >= 0) db.prepare('INSERT INTO corpus_df(term,df) VALUES(?,1) ON CONFLICT(term) DO UPDATE SET df=df+1').run(t)
    else db.prepare('UPDATE corpus_df SET df=df-1 WHERE term=?').run(t)
  }
  if (sign >= 0) db.prepare('INSERT INTO corpus_len(fact_id,len) VALUES(?,?) ON CONFLICT(fact_id) DO UPDATE SET len=excluded.len').run(factId, len || 1)
  else db.prepare('DELETE FROM corpus_len WHERE fact_id=?').run(factId)
}

/** delta 批次结束后刷新签名（活库 active 现行卡 count/maxId）。
 * 崩溃留下半程 delta → 签名不匹配 → 读侧自动全量自愈，无需回滚日志。 */
export function refreshCorpusSig(db) {
  const sig = db.prepare(BM25_CORPUS_SQL).get()
  db.prepare("INSERT INTO meta(key,value) VALUES('corpus_sig',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value")
    .run(sig.c + ':' + sig.m)
}

/** 分词后的可索引文本（空格连接），喂给 FTS5 */
export function indexableText(text) {
  return [...terms(text)].join(' ')
}

/* ── LOCAL PATCH (2026-11-25): Q 视图（生成式提问）的专用分词口径 ─────────
 * terms() 会额外产出两类对“问题-查询”匹配无用的 token：
 *   ① 整段 CJK 串（长度 >2，例如整句问题本身）—— 查询几乎不可能逐字相同；
 *   ② 问题模板词（这件事/到底/当时/怎么/后来/关于…）—— 它们在数千条生成问题里
 *      高频重复，会把 BM25 变成“模板 hubness”，把目标卡挤出 Q 榜（第一版实测
 *      4133/194 的 Q 目标排名从 1 掉到 8~11）。
 * 读侧与写侧必须用**同一个函数**；否则索引与查询分词漂移，排名不可复现。 */
export const Q_STOP = new Set([
  '这件', '件事', '到底', '回事', '怎么', '当时', '说的', '时候', '后来', '处理',
  '问题', '出在', '哪里', '是不是', '说过', '关于', '记得', '还算', '算数', '该你',
  '你来', '我做', '还是', '现在', '之前', '之后', '可以', '需要', '一下', '这个',
  '那个', '这样', '那样', '就是', '其实', '不过', '而且', '因为', '所以', '虽然',
  '但是', '然后', '咱们', '我们', '你们', '自己', '如果', '有没有', '怎么办', '帮忙',
  '请教', '已经', '没有', '不要', '必须', '应该', '可能', '直接', '或者', '以及',
  '用户', '涉及', '使用', '切换', '记录', '给我', '原话', '故障', '瓶颈', '什么',
])
const Q_CJK = /^[\u4e00-\u9fff]+$/
export function qMatchTokens(input) {
  const set = input instanceof Set ? input : terms(input)
  return [...set].filter((t) => t.length >= 2 && !Q_STOP.has(t) && !(Q_CJK.test(t) && t.length > 2))
}
export function qIndexText(text) {
  /* 只索引问题里「」包住的**语义短语**，不索引包装模板。
   * 例：「安装依赖包」这件事，你当时是怎么说的？ → 安装 装依 依赖 赖包
   * 模板词本身已被 Q_STOP 挡掉，但跨模板边界的双字（包这/事你/你当/底是/是怎…）
   * 用停用表挡不住；只取引号内容才是干净、与库规模无关的 doc2query 索引。 */
  const q = String(text || '')
  const quoted = [...q.matchAll(/「([^」]+)」/g)].map((m) => m[1]).join(' ')
  return qMatchTokens(quoted || q).join(' ')
}
