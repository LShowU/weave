// engine.js —— Weave engine facade: createMemory(adapter, config) → a MemorySystem.
//
// The whole engine is Promise-based and carries no module-level state of its own: everything
// host-specific (clock, logger, paths, session store, hooks, tools, telemetry) enters through a
// HostAdapter (see host/adapter.js). The engine this project descends from was a plugin whose
// entry module read its host's env variables, opened the host's private session database and
// validated its config with a private schema library at import time; none of that survives here.
//
// Phase 0 invariants this facade is responsible for (the storage modules enforce the rest):
//   #5  readOnly: opened with { readOnly: true }, zero DDL/migrations, every write entry point
//       throws 'Weave is open read-only' before SQLite would.
//   #6  never poison: hash vectors are only ever written into an empty store (or a store that is
//       already hash). When the embedding model is unavailable and the store holds real vectors,
//       init() sets `degraded`, keeps every vector and the sidecar untouched, and recall runs
//       its lexical channels only. Jobs that would write or compare fresh vectors skip.
//   #7  anchor rebuilds are built in a temp file and swapped in atomically after the metadata
//       transaction commits (anchor-store.js); sidecar bytes are fsynced before that commit.
//   #8  a writer takes <db>.lock (lock.js) before opening; readers do not.
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { openMemoryDb, defaultDbPath, nowMs, estTokens, SCHEMA_VERSION } from './db.js'
import { projectSession, projectSessionAsync } from './write.js'
import { runCurator, topFacts, effectiveStrength, buildSpanAnchorVecs, ANCHOR_SCHEMA } from './curator.js'
import { recall, recallSync } from './recall.js'
import { dedupFacts as dedupFactsImpl } from './dedup.js'
import { initEmbedder, embedText, cosine, encodeBlob, decodeBlob, DIM, closeEmbedder, embedModelId, DEFAULT_MODEL_ID, DEFAULT_EMBED_MIRROR } from './embed.js'
import { dotEngine } from './bias-fast.js'
import { fuseRecall, buildSessionQuery, encodeCursor, decodeCursor } from './recall-fuse.js'
import { anchorStorePath, loadAnchorRows, appendAnchorBlob, resetAnchorStore, sealAnchorStore, swapAnchorStore, abortAnchorStore, detachAnchorRebuild, recordAnchorEpoch, completeAnchorEpoch, closeAnchorStore, migrateAnchorsToSidecar } from './anchor-store.js'
import { acquireLock } from './lock.js'
import { assertWritable, ReadOnlyError, withTxn } from './txn.js'
import { validate } from './json-schema.js'
import { makeAdapter, defaultInjectNote } from './host/adapter.js'
import { FileSessionSource, fileSessionQuery } from './host/file-session-source.js'
import { StorageClient } from './storage/client.js'

export { ReadOnlyError }
export { effectiveStrength, topFacts } from './curator.js'
export { recall, recallSync, buildInjection } from './recall.js'
export { withTxn, inTransaction, isReadOnly } from './txn.js'

const PKG_DIR = path.dirname(fileURLToPath(import.meta.url))

/** Maintenance jobs, in dependency order: anchors before verbatim, dedup before bias, bias before probe. */
export const DEFAULT_CURATE_JOBS = Object.freeze(['triage', 'anchors', 'verbatim', 'finalize', 'decay', 'reinforce', 'graph', 'dedup', 'bias', 'probe'])
export const ALL_CURATE_JOBS = Object.freeze([...DEFAULT_CURATE_JOBS, 'skills', 'steward'])

/** Configuration: JSON-Schema subset (validated by json-schema.js) with the defaults filled in by validate(). */
export const CONFIG_SCHEMA = Object.freeze({
  type: 'object',
  properties: {
    enabled: { type: 'boolean', default: true },
    autoRecall: { type: 'boolean', default: true },
    judgeGate: { type: 'boolean', default: true },
    autoWriteMs: { type: 'integer', minimum: 0, default: 20000 },
    sessionBudget: { type: 'integer', minimum: 0, default: 2500 },
    autoCurate: { type: 'boolean', default: true },
    curateIdleMs: { type: 'integer', minimum: 0, default: 60000 },
    curateDeepIdleMs: { type: 'integer', minimum: 0, default: 600000 },
    curateBudgetMs: { type: 'integer', minimum: 0, default: 6000 },
    curateDeepBudgetMs: { type: 'integer', minimum: 0, default: 45000 },
    ingestSinceDays: { type: 'integer', minimum: 0, default: 21 },
    ingestLimit: { type: 'integer', minimum: 1, default: 60 },
    ingestBudgetMs: { type: 'integer', minimum: 0, default: 1200 },
    maxRecallStep: { type: 'integer', minimum: 1, default: 1 },
    // ── standalone (non-host) options ──
    /** Open read-only: no DDL, no migrations, every write throws 'Weave is open read-only'. */
    readOnly: { type: 'boolean', default: false },
    /** SQLite store path; default adapter.paths.db or <WEAVE_HOME|~/.weave>/memory.sqlite. */
    db: { type: 'string' },
    /** Anchor sidecar path; default <db without .sqlite>-anchors.bin. */
    sidecar: { type: 'string' },
    /** Embedding-model cache directory. */
    models: { type: 'string' },
    /** Directory of <sessionId>.jsonl files → a FileSessionSource is created for it. */
    sessions: { type: 'string' },
    /** Embedding model id (see MODEL_REGISTRY in embed.js). */
    model: { type: 'string' },
    /** Model download mirror. */
    embedMirror: { type: 'string', default: DEFAULT_EMBED_MIRROR },
    /** Allow fetching model files that are not in the cache. Off by default: Weave never downloads unprompted. */
    allowDownload: { type: 'boolean', default: false },
    /** Give up on model init after this long (a crashed or stuck worker must not hang init()). */
    embedTimeoutMs: { type: 'integer', minimum: 0, default: 120000 },
    /** Take <db>.lock before opening for write. */
    lock: { type: 'boolean', default: true },
    lockStaleMs: { type: 'integer', minimum: 1000, default: 60000 },
    /** Run the heavy maintenance work (curate, anchor rebuild, bulk re-embed, ingest) in the
     *  single-owner storage worker thread instead of the calling thread. Off by default: the
     *  in-process path stays the default so existing callers see exactly the same behaviour. */
    storageWorker: { type: 'boolean', default: false },
  },
})
/** Config with defaults applied (does not mutate the input). Throws TypeError on a type mismatch. */
export function resolveConfig(config = {}) { return validate(CONFIG_SCHEMA, config) }

/** 装载指纹：把 src/ 下全部 .js 的字节合起来哈希一次，start() 时写进库里的 meta('loaded_code_md5')。
 * 用途：把"代码坏了"与"代码没重载"分开 —— 长驻进程不热重载，改完源码后跑的还是重启前那份，
 * 没有这个数时两种情况只能靠人猜。文件表必须问目录，不许写死（新模块自动进指纹）。 */
export function codeMarker() {
  const files = fs.readdirSync(PKG_DIR).filter((f) => f.endsWith('.js')).sort()
  const h = createHash('md5')
  for (const f of files) { try { h.update(fs.readFileSync(path.join(PKG_DIR, f))) } catch { /* unreadable file: skip */ } }
  h.update('\u0000files=' + files.join(','))
  return h.digest('hex')
}

/** 旧库只记 'bge' 不记模型 id：默认模型视作等同，避免一次无谓的全量重嵌；其它模型 id 严格比对。 */
function sameEmbedVersion(have, want) {
  if (have == null) return false
  if (have === want) return true
  return have === 'bge' && want === 'bge:' + DEFAULT_MODEL_ID
}
const versionOf = (mode, modelId) => (mode === 'bge' ? 'bge:' + modelId : 'hash')

/** The weight files of a model, if cached under `<models>/<modelId>/onnx/`. */
function cachedModelFiles(modelsDir, modelId) {
  if (!modelsDir || !modelId) return []
  const dir = path.join(modelsDir, ...String(modelId).split('/'), 'onnx')
  try { return fs.readdirSync(dir).filter((f) => f.endsWith('.onnx')) } catch { return [] }
}

function eventText(ev) {
  const data = ev?.data
  const msg = data?.message
  const blocks = Array.isArray(msg?.content) ? msg.content : Array.isArray(data?.content) ? data.content : null
  if (blocks) {
    const t = blocks.filter((b) => b?.type === 'text').map((b) => b.text || '').join('')
    if (t) return t
  }
  if (typeof data === 'string') return data
  try { return JSON.stringify(data ?? {}) } catch { return '' }
}

export const MEMORY_RECALL_TOOL = Object.freeze({
  name: 'memory_recall',
  description: '统一检索/直读：scope=memory 查记忆卡（语义），scope=sessions 查会话原文（全文），mode=recent/event/trace/lineage 走有界直读（最近会话、事件窗口、替换链、血缘）；'
    + 'scope=auto（默认）先查记忆，不足再用会话补。会话臂支持时间/类型/cwd/父会话过滤与 cursor 翻页。两臂各自容错，一臂失败返回另一臂并标 degraded。只读。',
  // JSON Schema (host-neutral): a host validates or renders it with any JSON-Schema tool it already has.
  parameters: {
    type: 'object',
    properties: {
      query: { type: 'string', description: '检索意图/关键词（mode=recent/event/trace/lineage 时可省）' },
      mode: { type: 'string', enum: ['search', 'recent', 'event', 'trace', 'lineage'], description: '默认 search；其余为有界直读：最近会话 / 事件窗口 / 事件替换链 / 会话血缘' },
      seq: { type: 'number', description: 'mode=event/trace 的目标事件序号' },
      before: { type: 'number', description: 'mode=event：向前取多少条，默认 0，上限 50' },
      after: { type: 'number', description: 'mode=event：向后取多少条，默认 0，上限 50' },
      context: { type: 'number', description: 'search 模式：给前 3 条命中各附前后各 N 条事件（上限 10）' },
      topK: { type: 'number', description: '返回条数,默认 8,上限 20' },
      scope: { type: 'string', enum: ['auto', 'memory', 'sessions'], description: '检索范围，默认 auto' },
      session_id: { type: 'string', description: 'scope=sessions 时可限定单个会话' },
      since: { type: 'number', description: 'scope=sessions：只搜该时间戳（ms）之后的事件' },
      until: { type: 'number', description: 'scope=sessions：只搜该时间戳（ms）之前的事件' },
      types: { type: 'array', items: { type: 'string' }, description: 'scope=sessions：事件类型过滤，如 ["user/message"]' },
      cwd: { type: 'string', description: 'scope=sessions：只看该工作目录下的会话' },
      parent_session_id: { type: 'string', description: 'scope=sessions：只看某会话的 fork 子会话' },
      cursor: { type: 'string', description: '翻页游标：把上次返回的 nextCursor 原样传回' },
      kind: { type: 'string', description: 'scope=memory：只返回该类型的记忆卡（如 episode）' },
      minScore: { type: 'number', description: 'scope=memory：最低相似度' },
      includeCold: { type: 'boolean', description: 'scope=memory：是否包含 cold 卡（默认 false；设为 true 才查归档卡）' },
      availability: { type: 'array', items: { type: 'string', enum: ['live', 'persisted'] }, description: 'scope=sessions：只看在线/持久化会话' },
      created_after: { type: 'number', description: 'scope=sessions：会话创建时间下限（ms）' },
      created_before: { type: 'number', description: 'scope=sessions：会话创建时间上限（ms）' },
    },
  },
})

/**
 * The memory engine over one SQLite store.
 * @param {object} [config]  see CONFIG_SCHEMA
 * @param {import('./host/adapter.js').HostAdapter} [adapter]
 */
export class MemorySystem {
  constructor(config = {}, adapter = {}) {
    this.config = resolveConfig(config)
    this.adapter = makeAdapter(adapter, this.config)
    if (!this.adapter.sessionSource && this.config.sessions) this.adapter.sessionSource = new FileSessionSource(this.config.sessions)
    this.readOnly = this.config.readOnly === true
    this.dbPath = this.config.db || this.adapter.paths.db || defaultDbPath()
    this.sidecarPath = this.config.sidecar || this.adapter.paths.sidecar || anchorStorePath(this.dbPath)
    this.modelsDir = this.config.models || this.adapter.paths.models || process.env.WEAVE_EMBED_MODEL_DIR || null
    this.embedMode = 'hash'      // init() 后更新：'bge' | 'hash'
    this.vectorReady = false     // 存量向量与当前嵌入器同一语义空间（查询/写入都可以用向量）
    this.degraded = false        // 嵌入器不可用且库里有真向量 ⇒ 向量通道弃权，词面通道照常（Phase 0 #6）
    this.degradedReason = null
    this.vecCache = null         // 评测台预计算的查询向量 Map<query, Float32Array>
    this._pool = null            // 向量内存池 {ids, vecs, index, n}（内容卡向量）
    this._anchorPool = null      // 锚点池（来源原话向量，v3.1 episodic anchor）
    this._spanOf = null          // 事实卡 → 事件键（session_id:start_seq）；两级检索的分组键
    this._spanCards = null       // 事件键 → 卡组（两级检索：事件级结论展开到卡）
    this._cardsDirty = true; this._anchorDirty = true; this._biasDirty = true
    this._poolIdleTimer = null
    this._poolIdleMs = Math.max(15000, Number(process.env.WEAVE_POOL_IDLE_MS) || 3 * 60 * 1000)
    // Phase 0 #8：先拿写锁再开库 —— 第二个写者（CLI、脚本）在开库之前就被挡住，而不是在 DDL 上撞锁
    this._lock = null
    this._lockTimer = null
    this._storage = null         // StorageClient: the worker that runs the heavy work (config.storageWorker)
    this._storageInit = null     // the worker's `init` job result (embedder + embed_version + anchors)
    if (!this.readOnly && this.config.lock) {
      this._lock = acquireLock(this.dbPath, { staleMs: this.config.lockStaleMs })
      // Heartbeat: a lock whose heartbeat is older than lockStaleMs counts as stale on another host
      // (shared filesystem — pid liveness cannot be checked there). Refresh it well before that.
      this._lockTimer = setInterval(() => { this._lock?.touch() }, Math.max(1000, Math.floor(this.config.lockStaleMs / 3)))
      this._lockTimer.unref?.()
    }
    try {
      this.db = openMemoryDb(this.dbPath, { readOnly: this.readOnly })
    } catch (e) { this._lock?.release(); this._lock = null; throw e }
    this._inited = false
    // 检索即复习的内存计数（R 路径纯读，维护轮写回）：Map<factId, {count, lastTs}>
    this._recalled = new Map()
    this._online = null
    this._warned = new Set()
  }

  /* ── small helpers ─────────────────────────────────────────────────────────── */

  _stmt(key, sql) {
    if (this._stmtDb !== this.db) { this._stmtDb = this.db; this._stmts = new Map() }
    let s = this._stmts.get(key)
    if (!s) { s = this.db.prepare(sql); this._stmts.set(key, s) }
    return s
  }
  _meta(key) { return this.db.prepare('SELECT value FROM meta WHERE key=?').get(key)?.value }
  _setMeta(key, value) { this.db.prepare('INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value').run(key, String(value)) }
  _warnOnce(key, msg) { if (this._warned.has(key)) return; this._warned.add(key); this.adapter.logger.warn?.(msg) }
  _assertWritable() { assertWritable(this.db) }
  get _source() {
    if (!this.adapter.sessionSource) throw new Error('Weave: no sessionSource configured (adapter.sessionSource or config.sessions)')
    return this.adapter.sessionSource
  }

  /* ── lifecycle ─────────────────────────────────────────────────────────────── */

  /**
   * 异步初始化（W/M/R 使用前必须 await）：
   * ① 加载嵌入模型（失败自动降级哈希）；
   * ② embed_version 对齐 —— 库内向量版本与当前嵌入器不符时全量重嵌（**只在不会污染时**，见文件头 #6）；
   * ③ 锚点版本对齐（同上）。
   * v4 起不再有任何"调"出来的参数：门限由在线零分布与显著性水平反解，权重由实测判别力定。
   * @returns {Promise<'bge'|'hash'>}
   */
  async init() {
    if (this._inited) return this.embedMode
    const cfg = this.config
    const modelId = cfg.model || DEFAULT_MODEL_ID
    // 离线守门：权重不在缓存里、又没明确允许下载 ⇒ 连 worker 都不起（原实现会直接去镜像站拉 500MB）。
    let r = 'hash:model files not cached (offline)'
    const cached = cachedModelFiles(this.modelsDir, modelId)
    if (cfg.allowDownload || cached.length) {
      r = await initEmbedder({ cacheDir: this.modelsDir, mirror: cfg.embedMirror, modelId, timeoutMs: cfg.embedTimeoutMs, allowRemote: cfg.allowDownload === true })
    }
    this.embedMode = r === 'bge' ? 'bge' : 'hash'
    const want = versionOf(this.embedMode, embedModelId())
    this.degraded = false
    this.degradedReason = null
    if (cfg.storageWorker === true && !this.readOnly) {
      /* storageWorker: the heavy half of init — the bulk re-embed and the anchor rebuild — runs
       * in the storage worker thread (storage/jobs.js `init`). The main thread only decides what
       * the store's vector state means for its own read path, from what the worker reports. */
      const w = await this._openStorage()
      this.vectorReady = w.vectorReady === true && w.embedMode === this.embedMode
      if (!this.vectorReady) {
        this.degraded = true
        this.degradedReason = w.degradedReason
          || `storage worker left the store at ${w.embedVersion ?? 'unversioned'} (worker=${w.embedMode}, main=${this.embedMode})`
      }
    } else {
      const have = this._meta('embed_version')
      if (sameEmbedVersion(have, want)) {
        this.vectorReady = true
      } else if (this.readOnly) {
        // 只读不能迁移：库里有别的版本的向量 ⇒ 向量通道弃权；空库无所谓（没有可冲突的东西）
        this.vectorReady = this._storeHasNoVectors()
        if (!this.vectorReady) { this.degraded = true; this.degradedReason = `read-only: store is ${have ?? 'unversioned'}, embedder is ${want}` }
      } else if (want === 'hash' && !this._storeHasNoVectors()) {
        // 模型没加载起来，库里却有真向量：绝不重嵌（哈希向量覆盖 bge 向量 = 全库污染），也绝不重建锚点。
        this.vectorReady = false
        this.degraded = true
        this.degradedReason = `embedding model unavailable (${String(r).replace(/^hash:/, '')}); store holds ${have} vectors`
      } else {
        // 首次建库（空库允许哈希）或升级（哈希 → 真模型 / 换模型）：原路径全量重嵌并盖章。
        await this._alignEmbedVersion(want)
        this.vectorReady = true
      }
    }
    if (this.degraded) {
      this._warnOnce('degraded', 'weave: embedding model unavailable — vector channels abstain, lexical channels keep working; existing vectors and the anchor sidecar are left untouched (' + this.degradedReason + ')')
    }
    // 存量 said 原话卡幂等补 embedding（**后台异步，不阻塞启动**）。
    // embed_version 已是最新时上面的全量重嵌不会跑，存量 said 卡会一直保持 NULL；
    // 推理每张约 50ms，同步补齐会阻塞启动，故放入后台分批执行（每批 10 张 + setImmediate 让出事件循环）。
    // 幂等可重入，只处理缺失的；嵌入器降级或只读时不排（降级期新写的原话卡留 NULL，下次模型在线时在这里补）。
    if (this.vectorReady && !this.readOnly) {
      const missing = this.db.prepare("SELECT id, content, object FROM facts WHERE predicate='said' AND embedding IS NULL").all()
      if (missing.length) {
        this._saidBackfillQueue = missing
        this.markCardsDirty()
        setImmediate(() => { this._runSaidBackfill().catch(() => {}) })
      }
    }
    // int8→float32 一次性迁移：完成后写 meta 标记，之后启动只读一个 key 即跳过；迁移幂等，标记写失败也不破坏正确性。
    if (!this.readOnly) {
      const already = this._meta('int8_to_f32_migrated') === '1'
      if (!already) {
        setImmediate(() => {
          try {
            let migrated = 0
            withTxn(this.db, () => {
              const int8rows = this.db.prepare('SELECT id, embedding FROM facts WHERE length(embedding)=516').all()
              if (int8rows.length) {
                const upd = this.db.prepare('UPDATE facts SET embedding=? WHERE id=?')
                for (const r of int8rows) {
                  const v = decodeBlob(r.embedding)
                  if (v && v.length === DIM) { upd.run(Buffer.from(encodeBlob(v)), r.id); migrated++ }
                }
              }
              const arows = this.db.prepare('SELECT span_key, seq, embedding FROM span_anchor WHERE length(embedding)=516').all()
              if (arows.length) {
                const upd = this.db.prepare('UPDATE span_anchor SET embedding=? WHERE span_key=? AND seq=?')
                for (const r of arows) {
                  const v = decodeBlob(r.embedding)
                  if (v && v.length === DIM) { upd.run(Buffer.from(encodeBlob(v)), r.span_key, r.seq); migrated++ }
                }
              }
              this._setMeta('int8_to_f32_migrated', '1')
            })
            if (migrated) this.markPoolDirty()
          } catch { /* 迁移失败不影响使用；下次启动重试 */ }
        })
      }
    }
    // 锚点版本 = 嵌入器版本 | 锚点索引结构版本：任一变化都触发全量重建（两者都改变向量语义）
    if (!this._storage) await this._ensureAnchors(want + '|' + ANCHOR_SCHEMA)
    this._inited = true
    return this.embedMode
  }

  /**
   * Open the storage worker (once) and let it do the heavy half of init.
   * The worker owns its own connection to the store; the main engine keeps its own for the
   * read path (WAL readers never block), and the worker never takes `<db>.lock` — the main
   * engine already holds it for this store path.
   * @returns {Promise<object>} the worker's `init` job result
   */
  async _openStorage() {
    if (this._storageInit) return this._storageInit
    const client = await StorageClient.open({ path: this.dbPath, lock: false })
    this._storage = client
    this._storageInit = await client.job('init', {
      db: this.dbPath,
      sidecar: this.sidecarPath,
      models: this.modelsDir,
      model: this.config.model,
      embedMirror: this.config.embedMirror,
      allowDownload: this.config.allowDownload === true,
      embedTimeoutMs: this.config.embedTimeoutMs,
      sessions: this.config.sessions,
    })
    for (const line of this._storageInit.logs || []) this.adapter.logger.info?.(line)
    return this._storageInit
  }

  /** 库里一个向量都没有（facts.embedding 全空且 span_anchor 为空）—— 只有这时才允许写哈希向量。 */
  _storeHasNoVectors() {
    const f = Number(this.db.prepare('SELECT COUNT(*) c FROM facts WHERE embedding IS NOT NULL').get().c)
    if (f > 0) return false
    return Number(this.db.prepare('SELECT COUNT(*) c FROM span_anchor').get().c) === 0
  }

  /** 把 facts 的向量全部换成当前嵌入器的输出并写 embed_version（原 init() 的全量重嵌）。
   *  Phase 0 #1：嵌入在事务外分批算，每批一个 withTxn 应用 —— 原实现每张卡一个隐式事务且夹着 await。 */
  async _alignEmbedVersion(want) {
    const rows = this.db.prepare("SELECT id, content, keywords FROM facts WHERE status IN ('active','pending')").all()
    const BATCH = 200
    for (let i = 0; i < rows.length; i += BATCH) {
      const done = []
      for (const row of rows.slice(i, i + BATCH)) done.push([encodeBlob(await embedText(row.content + ' ' + (row.keywords || ''))), row.id])
      withTxn(this.db, () => { const upd = this.db.prepare('UPDATE facts SET embedding=? WHERE id=?'); for (const [blob, id] of done) upd.run(blob, id) })
      await new Promise((resolve) => setImmediate(resolve))
    }
    withTxn(this.db, () => this._setMeta('embed_version', want))
    this.markPoolDirty()
  }

  /** 事件级多尺度锚点全量对齐：anchor_version 与嵌入器版本不符时重建。
   * 锚点是**事件**的属性（同一 turn 的姐妹卡共享同一条原话），所以按 span 存一次，
   * 而不是按卡存 N 遍；且每个事件存一组**多尺度**向量（整段 + 覆盖式滑动窗口）。
   * Phase 0 #6/#7：嵌入器降级或只读 ⇒ 不碰（原实现在这里**先截断活 sidecar、再删 span_anchor** ——
   * 模型一缺就清空整库锚点）；重建 = 临时文件 + 一个元数据事务 + 原子换入。 */
  async _ensureAnchors(embedVer) {
    const have = this._meta('anchor_version')
    if (have === embedVer) return
    if (this.readOnly) { this._warnOnce('anchors-ro', 'weave: anchor index is out of date (' + have + ' → ' + embedVer + '); open the store read-write to rebuild it'); return }
    if (!this.vectorReady) { this._warnOnce('anchors-degraded', 'weave: anchor index not rebuilt while the embedding model is unavailable'); return }
    const spans = this.db.prepare('SELECT session_id, start_seq, user_head FROM spans WHERE COALESCE(informative,1)=1').all()
    const aPath = this.sidecarPath
    // 阶段 A（事务外）：逐事件算向量，算完一个就追加进**临时**文件；内存里只留元数据行
    const { epoch } = resetAnchorStore(aPath)
    let n = 0
    let committed = false
    try {
      const rows = []
      const up = this.db.prepare('INSERT OR REPLACE INTO span_anchor(span_key, seq, off, len, embedding) VALUES(?,?,?,?,X\'\')')
      for (const sp of spans) {
        if (!sp.user_head) continue
        const k = sp.session_id + ':' + sp.start_seq
        const vecs = await buildSpanAnchorVecs(sp.user_head)
        for (let i = 0; i < vecs.length; i++) {
          const { off, len } = appendAnchorBlob(aPath, encodeBlob(vecs[i]))
          rows.push([k, i, off, len]); n++
        }
      }
      const { bytes } = sealAnchorStore(aPath)            // 临时文件 fsync 落盘
      // 阶段 B：一个事务：清表 + 元数据 + 版本 + epoch（pending）
      withTxn(this.db, () => {
        this.db.prepare('DELETE FROM span_anchor').run()
        for (const r of rows) up.run(r[0], r[1], r[2], r[3])
        this._setMeta('anchor_version', embedVer)
        recordAnchorEpoch(this.db, epoch, bytes)
        committed = true
      })
      // 阶段 C：原子换入，然后记 done（中途崩溃由 reconcileAnchorStore 在下次打开时收口）
      try { swapAnchorStore(aPath) } catch (e) { detachAnchorRebuild(aPath); throw e }
      completeAnchorEpoch(this.db)
    } catch (e) {
      if (!committed) abortAnchorStore(aPath)   // 提交前失败：临时文件没有意义，删掉
      throw e
    }
    if (n) this.adapter.logger.info?.(`[weave] 事件锚点重建：${spans.length} 个事件 → ${n} 个多尺度锚点向量`)
    this._anchorPool = null   // 整表已删重建 ⇒ 强制全量
    this.markAnchorDirty()
  }

  /** 向量内存池：active 卡向量一次性进内存（Float32Array 矩阵），扫描变纯乘加。
   * v3.1 双池：内容池 + 来源原话锚点池（召回取 max）。写入后置 dirty 懒重建。
   * LOCAL PATCH (2026-10-18)：dirty 拆成 cards / anchors / bias 三只标志。
   * 事实卡写入（ingest/curator 写卡）只置 _cardsDirty，不再触发 span_anchor 全表扫描。
   * 2026-10-24：锚点写入（只增不改）也改成"先读 (span_key,seq) 对账、只追加新增键"；
   * 全表读 38MB 实测 541–935ms，是 EVENTLOOP-LAG 里反复出现的 worst。任何缺失/改写/
   * 数量变化退回全量重建。 */
  _evictPools() {
    this._poolIdleTimer = null
    this._pool = null
    this._anchorPool = null
    this._spanOf = null
    this._spanCards = null
    this._biasS = null
    this._biasE = null
    this._biasA = null
    this._vecScores = null
    this._anchorBinary = null
    this._cardsDirty = true
    this._anchorDirty = true
    this._biasDirty = true
  }

  _touchPoolIdle() {
    if (this._poolIdleTimer !== null) {
      clearTimeout(this._poolIdleTimer)
      this._poolIdleTimer = null
    }
    this._poolIdleTimer = setTimeout(() => this._evictPools(), this._poolIdleMs)
    this._poolIdleTimer.unref?.()
  }

  _ensurePool() {
    this._touchPoolIdle()
    const cardsNeed = this._cardsDirty || !this._pool
    const anchorsNeed = this._anchorDirty || !this._anchorPool
    const biasNeed = this._biasDirty || !this._biasS || !this._biasE || !this._biasA
    if (!cardsNeed && !anchorsNeed && !biasNeed) return
    let poolChanged = false
    if (cardsNeed) {
      const prev = this._pool
      let reused = false
      if (prev && prev.n && prev.ids) {
        const liveIds = this._stmt('liveFactIds', "SELECT id FROM facts WHERE status='active' AND superseded_by IS NULL AND embedding IS NOT NULL ORDER BY id").all()
        const prevN = prev.n
        let prefixMatch = liveIds.length >= prevN
        if (prefixMatch) {
          for (let i = 0; i < prevN; i++) {
            if (liveIds[i].id !== prev.ids[i]) { prefixMatch = false; break }
          }
        }
        if (prefixMatch && liveIds.length === prevN) {
          reused = true
        } else if (prefixMatch && liveIds.length - prevN <= 500) {
          const addIds = []
          for (let i = prevN; i < liveIds.length; i++) addIds.push(liveIds[i].id)
          const addRows = this._stmt('factsEmbedByIds', 'SELECT id, embedding FROM facts WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id')
            .all(JSON.stringify(addIds))
          if (addRows.length === addIds.length) {
            const n2 = prevN + addRows.length
            const ids = new Int32Array(n2)
            ids.set(prev.ids)
            const vecs = new Float32Array(n2 * DIM)
            vecs.set(prev.vecs.subarray(0, prevN * DIM))
            const index = new Map(prev.index)
            for (let j = 0; j < addRows.length; j++) {
              const r = addRows[j]
              const idx = prevN + j
              ids[idx] = r.id
              const v = decodeBlob(r.embedding)
              if (v && v.length === DIM) { vecs.set(v, idx * DIM); index.set(r.id, idx) }
            }
            this._pool = { ids, vecs, index, n: n2 }
            poolChanged = true
            reused = true
          }
        }
      }
      if (!reused) {
        const rows = this._stmt('allFactEmbeds', "SELECT id, embedding FROM facts WHERE status='active' AND superseded_by IS NULL AND embedding IS NOT NULL ORDER BY id").all()
        const ids = new Int32Array(rows.length)
        const vecs = new Float32Array(rows.length * DIM)
        const index = new Map()
        rows.forEach((r, i) => {
          ids[i] = r.id
          const v = decodeBlob(r.embedding)
          if (v && v.length === DIM) { vecs.set(v, i * DIM); index.set(r.id, i) }
        })
        this._pool = { ids, vecs, index, n: rows.length }
        poolChanged = true
      }
      const evCount = Number(this._stmt('feCount', 'SELECT COUNT(*) AS c FROM fact_evidence').get()?.c ?? 0)
      if (!this._spanOf || !this._spanCards || this._feCount !== evCount || poolChanged) {
        const spanOf = new Map(), spanCards = new Map()
        for (const r of this._stmt('allFe', 'SELECT fact_id, session_id, start_seq, time FROM fact_evidence ORDER BY time').all()) {
          const k = r.session_id + ':' + r.start_seq
          spanOf.set(r.fact_id, k)
          if (!spanCards.has(k)) spanCards.set(k, [])
          spanCards.get(k).push(r.fact_id)
        }
        this._spanOf = spanOf
        this._spanCards = spanCards
        this._feCount = evCount
      }
      this._cardsDirty = false
    }
    /* 锚点池（v5.1 改为**事件级多尺度**）：一个事件占连续的一段向量（整段 + 窗口），
     * 事件得分 = 段内 max。不再按卡存 —— 锚点是事件的属性，按卡存只是把同一条向量复制
     * N 遍（235 行里只有 59 个不同取值），既浪费存储与扫描，也让"检验单元（事件）"
     * 与"索引单元（卡）"错位。 */
    if (anchorsNeed) {
      /* 增量追加：setAnchor / jobAnchors 对锚点只补缺失键、不改已有键，整表重写（版本迁移、
       * embed 变更）走 markPoolDirty ⇒ _anchorPool 置空 ⇒ 下面 prev 为空 ⇒ 全量重建。
       * 因此这里先用 (span_key,seq) 对账：旧池每个键的向量数都对得上 ⇒ 只读新增键的
       * embedding 追加；任何键缺失、数量变化、取值异常一律退回全量。
       * 不变式：vecs.length === n * DIM（bias 用 vecs.length / n 反推 DIM）。 */
      const prev = this._anchorPool
      let reused = false
      if (prev && prev.n && prev.keys.length) {
        const meta = this._stmt('anchorMeta', 'SELECT span_key, seq FROM span_anchor ORDER BY span_key, seq').all()
        const cnt = new Map()
        for (const r of meta) cnt.set(r.span_key, (cnt.get(r.span_key) || 0) + 1)
        let ok = cnt.size >= prev.keys.length
        if (ok) {
          for (let i = 0; i < prev.keys.length; i++) {
            if (cnt.get(prev.keys[i]) !== prev.off[i + 1] - prev.off[i]) { ok = false; break }
          }
        }
        if (ok) {
          const addKeys = []
          let addN = 0
          for (const [k, c] of cnt) if (!prev.idx.has(k)) { addKeys.push(k); addN += c }
          if (addKeys.length === 0) {
            reused = true
          } else if (addKeys.length <= 500) {   // SQLite 变量上限内；更大批量直接全量更省
            // LOCAL PATCH (2026-11-25, u5): 新键的向量从 sidecar（或旧格式 BLOB）读
            const arows = loadAnchorRows(this.db, this.sidecarPath, addKeys)
            if (arows.length === addN) {
              const n2 = prev.n + addN
              const vecs = new Float32Array(n2 * DIM)
              vecs.set(prev.vecs.subarray(0, prev.n * DIM))
              const keys = prev.keys.concat(addKeys)
              const off = new Int32Array(keys.length + 1)
              off.set(prev.off)
              const idx = new Map(prev.idx)
              let w = prev.n, ai = 0, bad = false
              for (let j = 0; j < addKeys.length && !bad; j++) {
                const k = addKeys[j]
                while (ai < arows.length && arows[ai].span_key === k) {
                  const v = arows[ai].vec
                  if (!v || v.length !== DIM) { bad = true; break }
                  vecs.set(v, w * DIM)
                  w++; ai++
                }
                off[prev.keys.length + j + 1] = w
                idx.set(k, prev.keys.length + j)
              }
              if (!bad && w === n2 && ai === arows.length) {
                this._anchorPool = { keys, off, vecs, n: n2, spans: keys.length, idx }
                reused = true
              }
            }
          }
        }
      }
      if (!reused) {
        // LOCAL PATCH (2026-11-25, u5): 自愈——库里还有 BLOB 没搬进 sidecar（老库首次被新代码
        // 打开、或库被复制到新路径而 sidecar 没跟上）时，先就地迁移再读。幂等：已迁移时
        // pending=0，只剩一次 COUNT 查询。只读连接不迁（Phase 0 #5）：旧格式行本来就回退 decodeBlob。
        if (!this.readOnly) {
          try {
            const pending = this._stmt('anchorPending', 'SELECT COUNT(*) c FROM span_anchor WHERE off IS NULL AND length(embedding)>0').get().c
            if (pending > 0) migrateAnchorsToSidecar(this.db, this.sidecarPath)
          } catch { /* 迁移失败不阻断：下行 loadAnchorRows 对旧格式行走 decodeBlob 回退 */ }
        }
        // 锚点向量从 sidecar 读（off/len 元数据在主表；迁移前的旧格式行回退 decodeBlob）。
        // 行序与旧的 ORDER BY span_key, seq 完全一致。
        const arows = loadAnchorRows(this.db, this.sidecarPath)
        const groups = new Map()   // spanKey → [Float32Array]
        for (const r of arows) {
          const v = r.vec
          if (!v || v.length !== DIM) continue
          if (!groups.has(r.span_key)) groups.set(r.span_key, [])
          groups.get(r.span_key).push(v)
        }
        const akeys = [...groups.keys()]
        const aoff = new Int32Array(akeys.length + 1)
        let tot = 0
        for (let i = 0; i < akeys.length; i++) { aoff[i] = tot; tot += groups.get(akeys[i]).length }
        aoff[akeys.length] = tot
        const avecs = new Float32Array(tot * DIM)
        for (let i = 0; i < akeys.length; i++) {
          const vs = groups.get(akeys[i])
          for (let j = 0; j < vs.length; j++) avecs.set(vs[j], (aoff[i] + j) * DIM)
        }
        const aidx = new Map()
        for (let i = 0; i < akeys.length; i++) aidx.set(akeys[i], i)
        this._anchorPool = { keys: akeys, off: aoff, vecs: avecs, n: tot, spans: akeys.length, idx: aidx }
      }
      this._anchorDirty = false
    }
    /* 通用度偏置 b_j（v5.2 双向中心化）：与 _pool.ids / _anchorPool.keys **同序**的
     * Float64Array。打分时扣掉，使分数只剩"这一问 × 这一卡"的特异匹配成分。
     * 未计算过时全 0（优雅降级：等于退回 v5.1 行为，不会崩）。 */
    if (biasNeed) {
      const pool = this._pool, ap = this._anchorPool
      const rowsLength = pool?.n ?? 0
      const sRows = []
      const bmapE = new Map()
      const bA = new Map()
      let maxS = 0, maxE = 0
      for (const r of this._stmt('scoreBiasAll', "SELECT view, key, bias FROM score_bias WHERE view IN ('S','E','A')").all()) {
        if (r.view === 'S') {
          sRows.push(r)
          if (r.bias > maxS) maxS = r.bias
        } else if (r.view === 'E') {
          bmapE.set(r.key, r.bias)
          if (r.bias > maxE) maxE = r.bias
        } else {
          bA.set(Number(r.key), r.bias)
        }
      }
      /* ⚠ 缺行不等于偏置 0（2026-09-27 实测）：jobAnchors 补了新锚点，而 bias 是深度作业（600s 空闲才跑），
       *  这个窗口里新锚点/新卡的余弦**没被扣过** ⇒ 模板锚点（同一句任务书在几十个会话里逐字重复）z 虚高，
       *  域外面板从 1.5% 涨到 100%（arm7 取证：bin/diag-template-license.mjs 显示「许可放行 0 条」⇒ 漏的是 E 打分本身）。
       *  ⇒ 缺行按已算出的最大偏置计：宁可低估特异性，绝不虚高；整张表为空时 max=0 ⇒ 仍退回未标定行为。 */
      const bS = new Float64Array(rowsLength).fill(maxS)
      for (const r of sRows) { const i = pool?.index.get(Number(r.key)); if (i != null) bS[i] = r.bias }
      const bE = new Float64Array(ap?.keys.length ?? 0).fill(maxE)   // 同 bS：缺行按最大偏置保守计
      for (let i = 0; i < (ap?.keys.length ?? 0); i++) { const v = bmapE.get(ap.keys[i]); if (v !== undefined) bE[i] = v }
      this._biasS = bS
      this._biasE = bE
      /* A 通道（词面 BM25）的通用度 b_j：卡级量，直接按 fact id 存 Map（A 的候选是 SQL 现查的，
       * 没有与 _pool 同序的定长数组可索引）。表里没有 view='A' 行时为空 Map ⇒ 减 0 ⇒ 退回 v5.9 行为。 */
      this._biasA = bA
      this._biasDirty = false
    }
    /* LOCAL PATCH (2026-10-03)：wasm f32x4 全群扫描加速（复用 bias-fast 内核）。
     * 池重建时把 S/E 向量上传到独立 wasm 实例（fresh，与 bias 的临时上传互不干扰），
     * vecScores 用 eng.dots 替代 JS cosinesAt。wasm 不可用/内存不足时置 null，回退 JS。 */
    if (!this._wasmPool || this._wasmPool.pool !== this._pool || this._wasmPool.anchor !== this._anchorPool) {
      this._wasmPool = null
      try {
        const eng = dotEngine(DIM, { fresh: true })
        if (eng.mode === 'wasm' && this._pool?.n && this._anchorPool?.n) {
          const cardsPtr = eng.upload(this._pool.vecs)
          const anchorsPtr = eng.upload(this._anchorPool.vecs)
          eng.scratch(DIM, Math.max(this._pool.n, this._anchorPool.n))
          this._wasmPool = { eng, cardsPtr, anchorsPtr, pool: this._pool, anchor: this._anchorPool }
        }
      } catch { this._wasmPool = null }
    }
    /* LOCAL PATCH (2026-10-03)：二值粗排签名池改为**懒构建**（ensureAnchorBinary），
     * 不在 _ensurePool 里强制重建 —— 默认路径（汉明不启用）完全不需要它，
     * 强制构建会让维护轮单轮超预算（ingest-budget 红）。见 recall.js 阈值说明。
     * markPoolDirty / markAnchorDirty 已负责把 _anchorBinary 置 null。 */
  }

  // 2026-09-27 延迟优化：_eScoreCache 更名为 _vecScores（原先只缓存 E 视图的逐事件分，
  // 现在 S/E/Q 三个视图的全群分数都走它，见 recall.js 的 vecScores）。失效条件不变。
  // LOCAL PATCH (2026-10-18)：dirty 拆成 cards / anchors / bias 三只标志。
  markPoolDirty() {
    this._cardsDirty = true
    this._anchorDirty = true
    this._pool = null
    this._anchorPool = null   // 向量可能整表重写（版本/迁移）⇒ 禁止增量对账
    this._biasDirty = true
    this._corpusDirty = true
    this._vecScores = null
    this._wasmPool = null
    this._anchorBinary = null
    this._saidIds = null
  }
  /** 事实卡/证据写入后调用：只重建 cards 池与 S/A 偏置，保留锚点池（span_anchor 未变）。 */
  markCardsDirty() {
    this._cardsDirty = true
    this._biasDirty = true
    this._corpusDirty = true
    this._vecScores = null
    this._saidIds = null
  }
  /** span_anchor 写入后调用：重建锚点池与 E 偏置。 */
  markAnchorDirty() {
    this._anchorDirty = true
    this._biasDirty = true
    this._vecScores = null
    this._anchorBinary = null
  }
  /** score_bias 写入后调用：只重建偏置数组，不扫描任何数据池。 */
  markBiasDirty() {
    this._biasDirty = true
    this._vecScores = null
  }

  /** LOCAL PATCH (2026-10-03)：后台分批补 said embedding（bge 推理，每批 10 张，
   *  批间 setImmediate 让出事件循环，避免阻塞启动/交互；幂等可重入）。
   *  Phase 0 #1/#6：嵌入在事务外算、每批一个 withTxn；嵌入器降级时不排不跑。 */
  async _runSaidBackfill() {
    if (!this.vectorReady || this.readOnly) { this._saidBackfillQueue = null; return }
    while (this._saidBackfillQueue?.length) {
      const batch = this._saidBackfillQueue.splice(0, 10)
      const done = []
      for (const row of batch) {
        try {
          const text = (row.object && row.object.trim()) ? row.object : (row.content || '')
          done.push([encodeBlob(await embedText(String(text))), row.id])
        } catch { /* 单卡失败跳过，幂等重跑补缺 */ }
      }
      try {
        withTxn(this.db, () => { const upd = this.db.prepare('UPDATE facts SET embedding=? WHERE id=?'); for (const [blob, id] of done) upd.run(blob, id) })
      } catch { /* 只读/关闭中：下一轮再补 */ }
      await new Promise((resolve) => setImmediate(resolve))
    }
    this._saidBackfillQueue = null
    this.markCardsDirty()
  }

  /** LOCAL PATCH (2026-10-03)：懒构建二值粗排签名池（默认路径不调用）。
   *  仅在汉明降级模式被触发时由 vecScores 调用一次并缓存；数据变更后随
   *  markPoolDirty 置 null，下次再建。 */
  ensureAnchorBinary() {
    if (this._anchorBinary) return this._anchorBinary
    // LOCAL PATCH (2026-11-25, u5): 向量从 sidecar 读（同 _ensurePool 全量分支）
    const rows = loadAnchorRows(this.db, this.sidecarPath)
    const groups = new Map()
    for (const r of rows) {
      const v = r.vec
      if (!v || v.length !== DIM) continue
      if (!groups.has(r.span_key)) groups.set(r.span_key, [])
      groups.get(r.span_key).push(v)
    }
    const keys = [...groups.keys()]
    const off = new Int32Array(keys.length + 1)
    let tot = 0
    for (let i = 0; i < keys.length; i++) { off[i] = tot; tot += groups.get(keys[i]).length }
    off[keys.length] = tot
    const vecs = new Uint8Array(tot * 64)
    for (let i = 0; i < keys.length; i++) {
      const vs = groups.get(keys[i])
      for (let j = 0; j < vs.length; j++) {
        const v = vs[j]
        const base = (off[i] + j) * 64
        for (let d = 0; d < DIM; d++) {
          if (v[d] >= 0) vecs[base + (d >> 3)] |= (1 << (d & 7))
        }
      }
    }
    this._anchorBinary = { vecs, n: tot, spans: keys.length, off, keys }
    return this._anchorBinary
  }

  /** 评测台用：批量预计算查询向量（供 recallSync 同步评测）；嵌入器降级时全部为 null。 */
  async precomputeQueries(queries) {
    this.vecCache = new Map()
    for (const q of queries) this.vecCache.set(q, this.vectorReady ? await embedText(q, { isQuery: true }) : null)
    return this.vecCache.size
  }

  /* ── W：write path ─────────────────────────────────────────────────────────── */

  /** W：批量投影（增量幂等）。sel = { sinceDays, limit, maxEvents, maxPass, rebuild, budgetMs }
   *
   * ⚠ 2026-09-27：必须**多趟跑到水位追平**。单趟的 seq 窗口是 maxEvents（默认 20000），
   * 而有的会话 seq 上限超过它。只跑一趟的后果不是报错，是这些会话的后半段**静默漏掉**——
   * 水位停在窗口边界，报告照样显示"成功"。别再退回单趟。 */
  async ingest(opts = {}) {
    this._assertWritable()
    const { sinceDays = 14, limit = 50, maxEvents = 20000, maxPass = 64, rebuild = false, budgetMs = 0 } = opts
    if (this.config.storageWorker === true && !this.readOnly) {
      const viaWorker = await this._ingestInWorker({ sinceDays, limit, maxEvents, maxPass, rebuild, budgetMs })
      if (viaWorker) return viaWorker
    }
    const since = nowMs() - sinceDays * 86400e3
    if (rebuild) {
      // 水位清零 = 重投。spans 是 INSERT OR REPLACE，可重复；候选靠 evidence 主键去重也不回退（Phase 0 #4）。
      withTxn(this.db, () => this.db.exec('DELETE FROM watermark'))
    }
    const source = this._source
    const sessions = source.listSessions(since, limit)
    const t0 = Date.now()
    const report = { sessions: 0, spans: 0, candidates: 0, passes: 0, caughtUp: 0, interrupted: false, budgetMs }
    const qWm = this.db.prepare('SELECT projected_max_seq FROM watermark WHERE session_id=?')
    for (const s of sessions) {
      /* 预算在两个地方认：①要不要开下一卷；②同一卷要不要开下一趟。趟与趟之间水位是完整的
       * （每趟把 projected_max_seq 推到刚读到的位置），所以这里中断**不会**把半卷丢在中间。
       * ⚠ 2026-09-28 被自己的三臂测试抓到一件事：**只做①会尾部饿死**。每轮都从最新那卷开始，
       *   已投完的卷也要各走一遍读取；预算 30ms 时 11 卷重扫就把整轮吃光，第 12 卷 400 轮都没轮到。
       *   所以加了下面那条"没有新事件就跳过"的便宜判定：一次 nextSeq 查询替代整卷读。 */
      if (budgetMs && report.sessions > 0 && Date.now() - t0 >= budgetMs) { report.interrupted = true; break }
      const wm = qWm.get(s.sessionId)
      if (wm && Number(wm.projected_max_seq) >= Number(s.nextSeq) - 1) { report.caughtUp++; continue }
      try {
        for (let pass = 0; pass < maxPass; pass++) {
          if (budgetMs && pass > 0 && Date.now() - t0 >= budgetMs) { report.interrupted = true; break }
          const r = await projectSessionAsync(this.db, source, s.sessionId, { maxEvents })
          report.passes++
          report.spans += r.spans
          report.candidates += r.candidates
          if (r.toSeq <= r.fromSeq) break // 水位不再前进 = 这一卷读完了
        }
        report.sessions++
      } catch (e) {
        (report.errors ||= []).push(s.sessionId + ': ' + String(e?.message || e))
      }
      await new Promise((resolve) => setImmediate(resolve))
    }
    report.skipped = sessions.length - report.sessions - report.caughtUp - (report.errors ? report.errors.length : 0)
    report.elapsedMs = Date.now() - t0
    return report
  }

  /** W：在 storage worker 里投影（storageWorker 模式）。
   *  会话源是宿主对象、跨不了线程 ⇒ 只有目录型会话源（config.sessions → FileSessionSource）
   *  才能走 worker；其余情况返回 null，由主线程按原路径投影（行为不变，只多一行 warn）。 */
  async _ingestInWorker(args) {
    try {
      await this._openStorage()
      const out = await this._storage.job('ingest', args)
      for (const line of out.logs || []) this.adapter.logger.info?.(line)
      if (out.report?.candidates) this.markCardsDirty()
      return out.report
    } catch (e) {
      this._warnOnce('worker-ingest', 'weave: storage-worker ingest unavailable (' + String(e?.message || e) + '); falling back to the in-process write path')
      return null
    }
  }

  /** W：只投影一个会话（在线写回用）。
   * 与 ingest() 的区别：后者是"扫描最近 N 天的很多会话"，这里只处理指定的一个，
   * 供回合结束钩子调用 —— 下一轮/下一会话才能立刻检索到本回合内容。
   * 走 projectSessionAsync（循环分批让出），避免写回大会话时主线程长冻结。 */
  async ingestSession(sessionId) {
    this._assertWritable()
    const r = await projectSessionAsync(this.db, this._source, sessionId, { maxEvents: 20000 })
    if (r.candidates > 0) this.markCardsDirty?.()
    return r
  }

  /* ── M / R ─────────────────────────────────────────────────────────────────── */

  /** M：Curator 作业包（默认 DEFAULT_CURATE_JOBS；opts.jobs 可覆盖）
   *  storageWorker 模式下整包在 storage worker 线程里跑（主线程只等结果）。 */
  async curate(opts = {}) {
    this._assertWritable()
    if (this.config.storageWorker === true && !this.readOnly) {
      await this._openStorage()
      const out = await this._storage.job('curate', {
        jobs: opts.jobs ?? DEFAULT_CURATE_JOBS,
        budgetMs: opts.budgetMs ?? 15000,
        force: opts.force === true,
        dedup: opts.dedup || {},
      })
      for (const line of out.logs || []) this.adapter.logger.info?.(line)
      this.markCardsDirty()
      this.markAnchorDirty()
      return out.results
    }
    return runCurator(this, { jobs: DEFAULT_CURATE_JOBS, ...opts })
  }

  /** R：召回（异步主入口）。嵌入器降级时不给查询向量：S/E 弃权，A/C 照常（Phase 0 #6）。 */
  async recall(query, opts = {}) {
    this._ensurePool()
    const r = await recall(this, query, this.vectorReady ? opts : { ...opts, embedQuery: false })
    return this.degraded ? { ...r, degraded: true, degradedReason: this.degradedReason } : r
  }

  /** 工具：memory_recall —— 统一检索入口。
   *  scope: auto（默认，记忆优先、不足补会话）| memory | sessions。
   *  两臂各自隔离失败：一臂挂了返回另一臂结果 + degraded 标记。
   *  会话臂透传 sessionQuery 的过滤与游标：时间/类型/序号/cwd/父会话/可翻页。 */
  async recallTool(args = {}) {
    const mode = ['search', 'recent', 'event', 'trace', 'lineage'].includes(args?.mode) ? args.mode : 'search'
    if (mode !== 'search') return this._directMode(mode, args)
    const query = String(args?.query ?? '').trim()
    if (!query) return { error: 'query 必填' }
    const topK = Math.min(Math.max(Math.floor(Number(args?.topK) || 8), 1), 20)
    const scope = ['auto', 'memory', 'sessions'].includes(args?.scope) ? args.scope : 'auto'
    const sessionId = typeof args?.session_id === 'string' && args.session_id.trim() ? args.session_id.trim() : undefined
    const degraded = []
    const memoryOpts = {
      kind: typeof args?.kind === 'string' && args.kind.trim() ? args.kind.trim() : undefined,
      minScore: Number.isFinite(Number(args?.minScore)) ? Number(args.minScore) : undefined,
      includeCold: args?.includeCold === true,
    }
    const memoryOnly = Boolean(memoryOpts.kind || memoryOpts.minScore !== undefined)
    const cursor = decodeCursor(args?.cursor)
    const cursorMode = Boolean(cursor)

    let memoryHits = []
    let memoryAbstain = true
    if (scope !== 'sessions' && !cursorMode) {
      try {
        const arm = await this._memoryHits(query, topK, memoryOpts)
        memoryHits = arm.hits
        memoryAbstain = arm.abstain
      } catch (e) { degraded.push('memory:' + String(e?.message || e).slice(0, 80)) }
    }
    const wantsSessionFilters = Boolean(
      sessionId || args?.since !== undefined || args?.until !== undefined || args?.types ||
      args?.cwd || args?.parent_session_id || args?.availability ||
      args?.created_after !== undefined || args?.created_before !== undefined,
    )
    const activeMemoryCount = memoryHits.filter((h) => !h.cold && h.confidence === 'high').length
    // 2026-10-21：auto 恒跑两臂。实测 20 题里旧门只触发 5 次会话臂，并集 16/20；
    // 恒跑后并集 20/20（延迟 p50 19ms → 见基准）。记忆臂单独覆盖不足时不再靠猜。
    const needSessions = !memoryOnly && (cursorMode || scope === 'sessions' || scope === 'auto')
    let sessionHits = []
    let nextCursor = null
    if (needSessions) {
      try {
        const qOpts = buildSessionQuery(args)
        if (cursor) { qOpts.event.cursor = cursor.inner; qOpts.session.cursor = cursor.inner }
        const r = await this._sessionHits(query, topK, sessionId, qOpts)
        sessionHits = r.hits
        nextCursor = r.nextCursor ? encodeCursor('sessions', r.nextCursor) : null
      } catch (e) { degraded.push('sessions:' + String(e?.message || e).slice(0, 120)) }
    } else if (scope !== 'memory' && !memoryOnly) {
      // auto 跳过了会话臂：给出"下一站＝会话臂开头"的哨兵，别谎称已经翻完。
      nextCursor = encodeCursor('sessions', undefined)
    }
    const hits = fuseRecall(memoryHits, sessionHits, topK)
    const contextN = Math.min(Math.max(Math.floor(Number(args?.context) || 0), 0), 10)
    if (contextN > 0 && hits.length) {
      try {
        const sq = this._queryService()
        for (const h of hits.slice(0, 3)) {
          if (!h.source?.sessionId || h.source.seq === null || h.source.seq === undefined) continue
          const w = await sq.readEvent({ sessionId: h.source.sessionId, seq: h.source.seq, before: contextN, after: contextN })
          h.context = (w?.events || []).map((ev) => ({
            seq: ev.seq,
            type: ev.type,
            time: ev.time ?? null,
            surface: ev.surface ?? null,
            text: eventText(ev).slice(0, 400),
          }))
        }
      } catch (e) { degraded.push('context:' + String(e?.message || e).slice(0, 80)) }
    }
    const confident = memoryHits.some((h) => h.confidence === 'high') || sessionHits.length > 0
    return { embedMode: this.embedMode, scope, degraded, nextCursor, abstain: !confident, hits }
  }

  /** 有界的直读模式：event / trace / lineage / recent。无上限的 readSession/listEvents/filterEvents 不接。 */
  async _directMode(mode, args = {}) {
    const degraded = []
    const sessionId = typeof args?.session_id === 'string' && args.session_id.trim() ? args.session_id.trim() : undefined
    const seq = Number(args?.seq ?? args?.event_seq)
    const clamp = (v, lo, hi) => Math.min(Math.max(Math.floor(Number(v) || 0), lo), hi)
    const topK = clamp(args?.topK || 10, 1, 50)
    try {
      const sq = this._queryService()
      if (mode === 'recent') {
        const filters = []
        if (typeof args?.cwd === 'string' && args.cwd.trim()) filters.push({ kind: 'cwd', values: [args.cwd.trim()] })
        if (typeof args?.parent_session_id === 'string' && args.parent_session_id.trim()) filters.push({ kind: 'parent', values: [args.parent_session_id.trim()] })
        if (Array.isArray(args?.availability)) {
          const values = args.availability.filter((v) => v === 'live' || v === 'persisted')
          if (values.length) filters.push({ kind: 'availability', values })
        }
        const rows = filters.length ? await sq.filterSessions(filters) : await sq.listSessions()
        return {
          mode, degraded, count: rows.length,
          sessions: rows.slice(0, topK).map((r) => ({
            id: r?.header?.id ?? r?.header?.sessionId ?? null,
            createdAt: r?.header?.createdAt ?? null,
            cwd: r?.header?.cwd ?? null,
            parent: r?.header?.parentSession ?? null,
            live: r?.live ?? null,
            persisted: r?.persisted ?? null,
          })),
        }
      }
      if (!sessionId) return { error: 'session_id 必填', mode }
      if (mode === 'lineage') return { mode, degraded, ...(await sq.traceSession(sessionId)) }
      if (!Number.isInteger(seq)) return { error: 'seq 必填（整数）', mode }
      if (mode === 'trace') return { mode, degraded, ...(await sq.traceEvent({ sessionId, seq })) }
      const before = clamp(args?.before ?? 0, 0, 50)
      const after = clamp(args?.after ?? 0, 0, 50)
      const w = await sq.readEvent({ sessionId, seq, before, after })
      return {
        mode, degraded, sessionId, startSeq: w?.startSeq ?? null, endSeq: w?.endSeq ?? null,
        target: w?.target ?? null,
        events: (w?.events || []).map((ev) => ({
          seq: ev.seq, type: ev.type, time: ev.time ?? null, surface: ev.surface ?? null,
          text: eventText(ev).slice(0, 800),
        })),
      }
    } catch (e) {
      return { mode, degraded: [mode], error: String(e?.message || e) }
    }
  }

  _queryService() {
    const sq = this.adapter.sessionQuery
    if (!sq || typeof sq.searchSessions !== 'function') throw new Error('sessionQuery service unavailable')
    return sq
  }

  /** 记忆臂：现有 recall + 冷卡旁路。 */
  async _memoryHits(query, topK, opts = {}) {
    // 有后置过滤（kind/minScore）时多取一些再筛，避免"库里 394 张 policy 却返回 0"。
    const fetchK = (opts.kind || opts.minScore !== undefined) ? Math.min(80, topK * 4) : topK
    const r = await this.recall(query, { topK: fetchK })
    const coldHits = opts.includeCold === true ? await this.recallCold(query, fetchK) : []
    const seen = new Set(r.hits?.map((h) => h.fact?.id) ?? [])
    const hits = [...(r.hits || [])]
    for (const c of coldHits) {
      if (seen.has(c.fact?.id)) continue
      seen.add(c.fact?.id)
      hits.push(c)
      if (this._recalled && c.fact?.id) {
        const rec = this._recalled.get(c.fact.id)
        if (rec) { rec.count++; rec.lastTs = nowMs() }
        else this._recalled.set(c.fact.id, { count: 1, lastTs: nowMs() })
      }
      if (hits.length >= fetchK + 4) break
    }
    hits.sort((a, b) => b.score - a.score)
    const filtered = hits.filter((h) => {
      if (opts.kind && String(h.fact?.kind ?? '') !== opts.kind) return false
      if (opts.minScore !== undefined && !(Number(h.score) >= opts.minScore)) return false
      return true
    })
    // 召回池里的 fact 是投影（无 provenance），这里补一次批量查询，让每条结果都能追溯原文。
    const picked = filtered.slice(0, topK)
    const ids = picked.map((h) => Number(h.fact?.id)).filter((n) => Number.isFinite(n))
    const prov = new Map()
    const evidence = new Map()
    if (ids.length) {
      const marks = ids.map(() => '?').join(',')
      for (const r of this.db.prepare('SELECT id,session_id,start_seq,end_seq,kind FROM facts WHERE id IN (' + marks + ')').all(...ids)) prov.set(Number(r.id), r)
      const evq = 'SELECT fact_id,start_seq,end_seq FROM fact_evidence WHERE fact_id IN (' + marks + ') ORDER BY start_seq'
      for (const r of this.db.prepare(evq).all(...ids)) {
        const list = evidence.get(Number(r.fact_id)) || []
        list.push([Number(r.start_seq), Number(r.end_seq)])
        evidence.set(Number(r.fact_id), list)
      }
    }
    const mapped = picked.map((h) => {
      const raw = Number(h.score)
      const id = Number(h.fact?.id)
      const p = prov.get(id)
      return {
        score: Number.isFinite(raw) ? +raw.toFixed(4) : 0,
        kind: h.fact?.kind ?? p?.kind ?? null,
        text: String(h.fact?.content ?? h.fact?.object ?? ''),
        id: Number.isFinite(id) ? id : null,
        cold: !!h.cold,
        confidence: r.abstain === false && !h.cold ? 'high' : 'low',
        evidence: evidence.get(id) ?? null,
        source: {
          sessionId: h.fact?.session_id ?? p?.session_id ?? null,
          seq: Number.isFinite(Number(h.fact?.start_seq ?? p?.start_seq)) ? Number(h.fact?.start_seq ?? p?.start_seq) : null,
          endSeq: Number.isFinite(Number(h.fact?.end_seq ?? p?.end_seq)) ? Number(h.fact?.end_seq ?? p?.end_seq) : null,
        },
        via: ['memory'],
      }
    })
    return { hits: mapped, abstain: r.abstain !== false }
  }

  /** 会话臂：adapter.sessionQuery 服务；不可用或抛错由调用方降级。 */
  async _sessionHits(query, topK, sessionId, queryOptions = {}) {
    const sq = this._queryService()
    if (typeof sq.searchEvents !== 'function') throw new Error('sessionQuery service incomplete')
    const page = sessionId
      ? await sq.searchEvents({ sessionId, query, limit: topK, ...queryOptions.event })
      : await sq.searchSessions({ query, limit: topK, ...queryOptions.session })
    const items = Array.isArray(page?.items) ? page.items : []
    const hits = items.slice(0, topK).map((it) => {
      const m = it?.bestMatch ?? it
      return {
        score: 0,
        kind: 'session',
        text: String(m?.snippet ?? ''),
        id: null,
        cold: false,
        eventType: m?.type ?? null,
        eventTime: Number.isFinite(Number(m?.time)) ? Number(m.time) : null,
        surface: m?.surface ?? null,
        source: {
          sessionId: String(it?.header?.id ?? m?.sessionId ?? sessionId ?? ''),
          seq: Number.isFinite(Number(m?.seq)) ? Number(m.seq) : null,
          endSeq: Number.isFinite(Number(m?.seq)) ? Number(m.seq) : null,
        },
        via: ['sessions'],
      }
    })
    return { hits, nextCursor: typeof page?.nextCursor === 'string' ? page.nextCursor : null }
  }

  /** LOCAL PATCH (2026-10-03)：冷卡旁路检索（只读，供 memory_recall 用）。
   *  对 status='cold' 且未被取代的卡做余弦扫描，返回分数最高的若干条。嵌入器降级时返回空（Phase 0 #6）。 */
  async recallCold(query, topK) {
    if (!this.vectorReady) return []
    const qv = await embedText(query, { isQuery: true })
    const rows = this.db.prepare("SELECT id, content, object, kind, strength, confidence, embedding FROM facts WHERE status='cold' AND superseded_by IS NULL AND embedding IS NOT NULL").all()
    const scored = []
    for (const r of rows) {
      const v = decodeBlob(r.embedding)
      if (!v || v.length !== DIM) continue
      const score = cosine(qv, v)
      if (!Number.isFinite(score) || score <= 0) continue
      scored.push({ score, fact: r, cold: true })
    }
    scored.sort((a, b) => b.score - a.score)
    return scored.slice(0, topK).map((h) => ({ ...h, score: h.score }))
  }
  /** R：同步召回（评测台；需先 precomputeQueries 预计算查询向量） */
  recallSync(query, opts = {}) {
    this._ensurePool()
    return recallSync(this, query, opts)
  }

  /** LOCAL PATCH (2026-11-23): 检索修复第一期 m2 —— 全库余弦去重，驱动现成的 superseded_by。
   *  详见 src/dedup.js：>0.95 自动判重（写法与 jobDedup 同语义），0.85–0.95 只报告。
   *  dryRun=true（默认）只算不写，先出报告、确认后再应用；应用（dryRun=false）在只读库上抛 ReadOnlyError。 */
  async dedupFacts(opts = {}) {
    if (opts.dryRun === false) this._assertWritable()
    return dedupFactsImpl(this, opts)
  }

  /** Health and counters. In storageWorker mode the counts are read through the worker's
   *  read-only connection (`client.query`), so even these scans leave the main thread. */
  async stats() {
    const one = async (sql) => (this._storage ? ((await this._storage.query(sql))[0] || {}) : this.db.prepare(sql).get())
    const all = async (sql) => (this._storage ? await this._storage.query(sql) : this.db.prepare(sql).all())
    // FTS 健康体检：索引行数必须 ≥ 现行事实数（v2.0.1 教训——索引"建了没人写"会让
    // 通道 A 全零而库存快照一切正常，必须显式体检）
    const ftsRows = Number((await one('SELECT COUNT(*) c FROM facts_fts')).c)
    const actRows = Number((await one("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL")).c)
    const ftsHealth = { ftsRows, actRows, ok: ftsRows >= actRows }
    return {
      ftsHealth,
      embedMode: this.embedMode,
      embedVersion: (await one("SELECT value FROM meta WHERE key='embed_version'"))?.value ?? null,
      degraded: this.degraded,
      degradedReason: this.degradedReason,
      vectorReady: this.vectorReady,
      readOnly: this.readOnly,
      spans: Number((await one('SELECT COUNT(*) c FROM spans')).c),
      factsPending: Number((await one("SELECT COUNT(*) c FROM facts WHERE status='pending'")).c),
      factsActive: Number((await one("SELECT COUNT(*) c FROM facts WHERE status='active'")).c),
      factsCold: Number((await one("SELECT COUNT(*) c FROM facts WHERE status='cold'")).c),
      ops: await all('SELECT op, COUNT(*) c FROM facts GROUP BY op'),
      nodes: Number((await one('SELECT COUNT(*) c FROM nodes')).c),
      edges: Number((await one('SELECT COUNT(*) c FROM edges')).c),
      skills: Number((await one('SELECT COUNT(*) c FROM skills')).c),
      topFacts: topFacts(this, 10).map((f) => ({
        content: f.content.slice(0, 60), kind: f.kind, op: f.op,
        strength: +f.strength.toFixed(2), effective: +f.effective.toFixed(2),
      })),
    }
  }

  /** Close the store, the embedder and the lock. Returns a Promise; the work itself is synchronous,
   *  so callers that fire-and-forget (a `finally` block) are still safe. Idempotent.
   *  (storageWorker mode is the one case that must be awaited: the worker thread has to be
   *  joined before its handles — and the store's lock — can go away.) */
  async close() {
    this.stop()
    if (this._poolIdleTimer !== null) {
      clearTimeout(this._poolIdleTimer)
      this._poolIdleTimer = null
    }
    try { closeEmbedder() } catch {} // 终止嵌入 worker，否则无头进程不退出
    try { this.adapter.sessionSource?.close?.() } catch {}
    if (this._storage) { // storage worker: its own handles first, then the thread
      try { await this._storage.close() } catch {}
      this._storage = null
      this._storageInit = null
    }
    try { this.db.close() } catch {}
    try { closeAnchorStore() } catch {}
    if (this._lockTimer !== null) { clearInterval(this._lockTimer); this._lockTimer = null }
    if (this._lock) { this._lock.release(); this._lock = null }
    this._inited = false
  }

  /* ── online mode: hooks + write-back + idle maintenance (only when the adapter has hooks) ── */

  /** The tool definition handed to adapter.tools.register when start() runs:
   *  `{ name, description, parameters (JSON Schema), execute(args) }`. Read-only by construction. */
  toolDefinition() {
    return { name: MEMORY_RECALL_TOOL.name, description: MEMORY_RECALL_TOOL.description, parameters: structuredClone(MEMORY_RECALL_TOOL.parameters), execute: (args) => this.recallTool(args) }
  }

  /**
   * Wire the engine into a live agent loop — the online half of the system. Without it the memory
   * only grows when someone runs ingest by hand. Requires adapter.hooks; a host without hooks gets
   * write-back and maintenance only (if autoWriteMs / autoCurate ask for them).
   *
   * Hook protocol (the shape the engine this project descends from verified against its host):
   *   ① the pre-step handler awaits next() first and only then augments the decision it was handed;
   *   ② the injected note is **appended** to the messages, never prepended — the request prefix
   *      stays byte-identical so prompt caches still hit;
   *   ③ the note is role 'user' with a non-user source kind, so the write path does not later
   *      re-split the injected text as if the user had said it.
   * @returns {{ stop(): void }}
   */
  start() {
    if (this._online) return this._online
    const adapter = this.adapter, cfg = this.config, log = adapter.logger
    const hooks = adapter.hooks || {}
    const offs = []
    const timers = new Map()
    let tick = null
    const autoRecall = cfg.autoRecall !== false
    const autoWriteMs = cfg.autoWriteMs ?? 20000
    const sessionBudget = cfg.sessionBudget ?? 2500 // tokens/会话
    // 召回步数上限可配置——默认 maxRecallStep=1（每回合只在第一步查记忆）；设 2 可开第二步补查（成本有界）。
    const maxRecallStep = Number(cfg.maxRecallStep ?? 1)
    const now = () => (adapter.clock?.now?.() ?? nowMs())
    let lastActiveAt = now()

    /* ── 在线写回：回合结束（或请求出错）后延迟投影，让下一轮能立刻检索到本回合 ──
     * 没有它，记忆只在手动 ingest 时增长：接上去也是个永远学不到东西的死库。 */
    const writeTimers = new Map()
    const scheduleWrite = (sessionId) => {
      if (!sessionId || !autoWriteMs) return
      lastActiveAt = now()          // 回合活跃 ⇒ 空闲计时重置，维护轮不会在人干活时抢 CPU
      const prev = writeTimers.get(sessionId)
      if (prev) clearTimeout(prev)
      const timer = setTimeout(() => {
        writeTimers.delete(sessionId)
        void this.ingestSession(sessionId).catch((e) => log.warn?.('weave: 在线写回失败 :: ' + String(e?.message || e)))
      }, autoWriteMs)
      timer?.unref?.()
      writeTimers.set(sessionId, timer)
    }
    if (autoWriteMs && typeof hooks.onTurnStopping === 'function') {
      offs.push(hooks.onTurnStopping((payload) => { const id = String(payload?.agent?.id ?? ''); if (id) scheduleWrite(id) }))
      // 请求失败也要尽快落盘：这类片段正是"历史教训"的来源
      if (typeof hooks.onRequestError === 'function') {
        offs.push(hooks.onRequestError(async (payload, next) => { const id = String(payload?.agent?.id ?? ''); if (id) scheduleWrite(id); return next?.(payload) }))
      }
    }

    /* ── M：空闲维护 ──
     * 没有这一条，这是一个"只在人手动跑脚本时长记性"的死库：回合结束只投影出 pending，
     * 没人 finalize / 补锚点 / 物化原话卡 ⇒ 新会话几天内就查不到。
     * 三条纪律：
     *  ① 轻作业（增量、幂等：anchors→verbatim→finalize→triage→decay）预算 curateBudgetMs，
     *     空闲 ≥ curateIdleMs 才开跑；重作业（skills/graph/dedup/bias/probe）要空闲
     *     ≥ curateDeepIdleMs 才跑，且单独一份预算 —— bias 实测单轮 26~28s，不能按秒级预算算。
     *  ② 一次只有一个维护在跑（curating 标志）；回合活跃时间戳一刷新就不再起新一轮。
     *  ③ 停 = stop() 一次做完，不留尾巴。
     * ⚠ 预算都是**上限**不是目标：runCurator 在作业之间检查余量，超了就标 interrupted。 */
    const curateIdleMs = cfg.curateIdleMs ?? 60000
    const curateDeepIdleMs = cfg.curateDeepIdleMs ?? 600000
    const curateBudgetMs = cfg.curateBudgetMs ?? 6000
    const curateDeepBudgetMs = cfg.curateDeepBudgetMs ?? 45000
    const LIGHT_JOBS = ['triage', 'anchors', 'verbatim', 'finalize', 'decay', 'reinforce']
    // 深作业：只放"跑得起在睡眠长窗里"的那些（技能蒸馏/图/去重/偏置标定/漂移探针）。
    const DEEP_JOBS = ['skills', 'graph', 'dedup', 'bias', 'probe']
    let curating = false
    let deepDoneAt = 0
    const maintenanceRound = async () => {
      if (curating || this.readOnly) return
      if (now() - lastActiveAt < curateIdleMs) return
      curating = true
      try {
        const holdMs = cfg.ingestBudgetMs ?? 1200
        const ing = await this.ingest({ sinceDays: cfg.ingestSinceDays ?? 21, limit: cfg.ingestLimit ?? 60, budgetMs: holdMs })
        // 投完一批就让出一拍：curate 有自己的秒级预算，但两段连着跑就是"一次同步块"。
        await new Promise((resolve) => setTimeout(resolve, 0))
        const wantDeep = now() - lastActiveAt >= curateDeepIdleMs && now() - deepDoneAt >= curateDeepIdleMs
        const jobs = wantDeep ? [...LIGHT_JOBS, ...DEEP_JOBS] : LIGHT_JOBS
        const res = await this.curate({ budgetMs: wantDeep ? curateDeepBudgetMs : curateBudgetMs, jobs })
        if (wantDeep) deepDoneAt = now()
        const bad = Object.entries(res).filter(([, v]) => v && v.error).map(([k, v]) => k + ':' + v.error)
        log.info?.(`weave: 空闲维护 投会话=${ing.sessions} 趟=${ing.passes} 作业=${jobs.join(',')} ` +
          `主线程占用=${ing.elapsedMs}ms 上限=${holdMs}ms 未投完=${ing.skipped}${ing.interrupted ? '(下轮续)' : ''}` +
          `${bad.length ? ' 错误=' + bad.join('|') : ''}` +
          ` active=${(await this.stats()).factsActive}`)
      } catch (e) {
        log.warn?.('weave: 空闲维护失败（下轮重试） :: ' + String(e?.message || e))
      } finally {
        curating = false
      }
    }
    if (cfg.autoCurate !== false && this.adapter.sessionSource && !this.readOnly) {
      tick = setInterval(() => { maintenanceRound() }, Math.max(5000, Math.floor(curateIdleMs / 2)))
      if (typeof tick.unref === 'function') tick.unref()
      timers.set('tick', tick)
    }

    // Tool registration: memory_recall (the model can query memory itself). Failure only degrades.
    if (this.adapter.tools?.register) {
      try { const off = this.adapter.tools.register(this.toolDefinition()); if (typeof off === 'function') offs.push(off) }
      catch (e) { log.warn?.('weave: memory_recall 注册降级 :: ' + String(e?.message || e)) }
    }

    /* 证据行：日志里必须出现这一行，且几个数都对得上，才算"真装载"而不是"预飞离线绿"。 */
    try {
      const marker = codeMarker()
      if (!this.readOnly) {
        withTxn(this.db, () => { this._setMeta('loaded_code_md5', marker); this._setMeta('loaded_at', String(Date.now())) })
      }
      const c = (q) => Number(this.db.prepare(q).get().c)
      log.info?.('weave: 已启用（零生成式模型）嵌入=' + this.embedMode + (this.degraded ? '(降级)' : '') +
        ' 现行卡=' + c("SELECT COUNT(*) c FROM facts WHERE status='active' AND superseded_by IS NULL") +
        ' 锚点事件=' + c('SELECT COUNT(DISTINCT span_key) c FROM span_anchor') +
        ' 代码指纹=' + marker.slice(0, 8) + (this.readOnly ? ' 只读' : ''))
    } catch (e) { log.warn?.('weave: 启用证据行没打出来 :: ' + String(e?.message || e)) }

    if (autoRecall && typeof hooks.onPreStep === 'function') {
      const injected = new Set()   // sessionId:turn —— 每回合只注一次
      const spent = new Map()      // sessionId -> 已花 token
      const seenIds = new Map()    // sessionId -> 已推过的卡
      // 注入决策轨迹：没有可读落点时，"没注入"的几种原因只有靠磁盘上的行才能分辨。只读库不记。
      const trace = (sessionId, turn, step, outcome, detail) => {
        if (this.readOnly) return
        const raw = String(detail ?? '')
        const digest = createHash('sha256').update(raw).digest('hex').slice(0, 16)
        const row = [nowMs(), String(sessionId ?? '').slice(0, 60), Number(turn ?? 0), Number(step ?? 0), outcome, `len=${raw.length} hash=${digest}`]
        const ins = () => this._stmt('traceIns', 'INSERT INTO recall_trace(ts,session_id,turn,step,outcome,detail) VALUES(?,?,?,?,?,?)').run(...row)
        try {
          try { ins() } catch {
            // 表可能是这个进程打开之前就定好的旧 schema ⇒ 自己补一次 DDL 再试（只读库到不了这里）
            this.db.exec('CREATE TABLE IF NOT EXISTS recall_trace(ts INTEGER, session_id TEXT, turn INTEGER, step INTEGER, outcome TEXT, detail TEXT)')
            this._stmts?.delete('traceIns')
            ins()
          }
          if (this._stmt('traceCnt', 'SELECT COUNT(*) c FROM recall_trace').get().c > 800) {
            this._stmt('tracePrune', 'DELETE FROM recall_trace WHERE ts < (SELECT MIN(ts) FROM (SELECT ts FROM recall_trace ORDER BY ts DESC LIMIT 800))').run()
          }
        } catch { /* 轨迹坏了绝不拖累回合 */ }
      }
      offs.push(hooks.onPreStep(async (payload, next) => {
        lastActiveAt = now()
        const decision = await next()
        try {
          if (!decision || decision.kind !== 'enter') { trace(payload?.agent?.id, payload?.turn, payload?.step, 'not-enter', 'kind=' + decision?.kind); return decision }
          const sessionId = String(payload?.agent?.id ?? '')
          const turn = Number(payload?.turn ?? 0)
          const step = Number(payload?.step ?? 0)
          if (!sessionId || step > maxRecallStep) { trace(sessionId, turn, step, 'skip-gate', 'sessionId空=' + (!sessionId) + ' step=' + step); return decision }
          const key = sessionId + ':' + turn
          if (injected.has(key)) { trace(sessionId, turn, step, 'once-per-turn', key); return decision }
          if ((spent.get(sessionId) ?? 0) >= sessionBudget) { trace(sessionId, turn, step, 'budget', 'spent=' + spent.get(sessionId)); return decision }
          const query = extractQuery(payload)
          if (!query) { trace(sessionId, turn, step, 'no-query', 'messages=' + (payload?.messages?.length ?? '?')); return decision }

          let seen = seenIds.get(sessionId)
          if (!seen) {
            if (seenIds.size > 500) { seenIds.clear(); spent.clear() }
            seenIds.set(sessionId, (seen = new Set()))
          }
          const r = await this.recall(query, { sessionInjected: spent.get(sessionId) ?? 0 })
          if (!r.injection) { trace(sessionId, turn, step, 'abstain', 'q=' + query.slice(0, 60) + ' hits=' + (r.hits?.length ?? 0) + ' embed=' + this.embedMode); return decision }
          const fresh = (r.hits || []).filter((h) => h?.fact && !seen.has(h.fact.id))
          if (!fresh.length) { trace(sessionId, turn, step, 'all-seen', 'hits=' + r.hits.length); return decision }
          for (const h of fresh) seen.add(h.fact.id)
          // 检索即复习 —— 只记录内存计数（零写库），jobReinforce 在空闲维护轮批量写回（strength/last_touch 强化）。
          for (const h of fresh) {
            const id = h?.fact?.id
            if (!id) continue
            const rec = this._recalled.get(id)
            if (rec) { rec.count++; rec.lastTs = nowMs() }
            else this._recalled.set(id, { count: 1, lastTs: nowMs() })
          }
          const note = this.adapter.injectNote ? this.adapter.injectNote(r.injection) : defaultInjectNote(r.injection)
          spent.set(sessionId, (spent.get(sessionId) ?? 0) + estTokens(r.injection))
          if (injected.size > 4000) injected.clear()
          // ⚠ Set 的 API 是 add()：写成 set(key,true) 会抛，而外面套着"注入失败绝不阻断回合"的 catch ⇒ 自动注入静默失败。
          injected.add(key)
          trace(sessionId, turn, step, 'injected', 'tokens=' + estTokens(r.injection) + ' hits=' + fresh.length)
          return { ...decision, messages: [...(decision.messages || []), note] }
        } catch (error) {
          // 注入失败绝不阻断回合：记忆是增强，不是依赖
          trace(payload?.agent?.id, payload?.turn, payload?.step, 'error', String(error?.message || error))
          log.warn?.('weave: 自动注入跳过 :: ' + String(error?.message || error))
          return decision
        }
      }))
    }

    this._online = {
      stop: () => {
        for (const t of writeTimers.values()) clearTimeout(t)
        writeTimers.clear()
        for (const t of timers.values()) clearInterval(t)
        timers.clear()
        for (const off of offs.splice(0)) { try { off?.() } catch { /* unsubscribe failures are not fatal */ } }
        this._online = null
      },
    }
    return this._online
  }

  /** Undo start(): unsubscribe hooks, clear timers. Safe to call when not started. */
  stop() { this._online?.stop() }
}

function extractQuery(payload) {
  const msgs = payload?.messages || []
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i]
    if (m?.role === 'user') {
      if (Array.isArray(m.content)) return m.content.filter((c) => c?.type === 'text').map((c) => c.text).join(' ')
      return String(m.content || '')
    }
  }
  return ''
}

/**
 * Create a memory engine bound to a host adapter.
 * @param {import('./host/adapter.js').HostAdapter} [adapter]
 * @param {object} [config]  see CONFIG_SCHEMA
 * @returns {MemorySystem}   init(), recall(), recallTool(), ingest(), ingestSession(), curate(), stats(), close(), start()/stop(), `degraded`
 */
export function createMemory(adapter = {}, config = {}) { return new MemorySystem(config, adapter) }

export default createMemory
