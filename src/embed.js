// embed.js —— 嵌入层：双模式（hash 词面回退 / 本地模型），推理在 worker 线程内。
//   主模式：bge-m3（BAAI XLM-R 24 层多语模型，1024 维，CLS 池化 + L2 归一化），
//           经 transformers.js 本地 ONNX 推理（q8 量化，~543MB）—— v8.1 起在
//           **独立 worker 线程**执行（src/embed-worker.js），主线程零阻塞。
//   回退模式：哈希技巧（零依赖零网络），模型不可用时自动降级，功能不瘫。
// LOCAL PATCH (2026-11-23): 换装 bge-m3（512 维 → 1024 维）。
//   - 模型登记表 MODEL_REGISTRY 是唯一事实源：模型 id / 期望维度 / 池化 / 查询前缀
//     都在这里声明，init 时下发给 worker；worker 用探针推理**实测**维度回报，
//     DIM 随实测值改写（export let + ESM 活绑定，全插件读到的一律是当前维度）。
//   - bge-m3 查询侧**不加**检索指令前缀（前缀是 bge-small-zh-v1.5 的约定；
//     bge-m3 官方用法短查询无需前缀），queryPrefix 置空。
// 数学口径：
//   - 文档向量 = embedText(text)；查询向量 = embedText(query, { isQuery: true })。
//   - 向量已归一化 → cosine 即点积，几何意义为夹角余弦。
//   - 两种模式维度同为 DIM，接口一致；但语义空间不同，混用即失真 ——
//     由 MemorySystem.init() 的 embed_version 对齐机制保证（版本不符自动全量重嵌）。
//
// Phase 0 #6（独立版）：
//   · 模型镜像地址由调用方传入（mirror：URL 字符串；false 表示不覆盖默认源）；
//   · worker 在 init 期间崩溃 / 退出 / 超时，initEmbedder 一律以 {ok:false} 收口 ——
//     原实现只挂 'error' 却不 resolve 等待者，一次崩溃就让 init() 永远悬着；
//   · offline=true 时 worker 禁止远程取模型（没有缓存就失败，绝不联网下载）；
//   · onEmbedCall(fn)：诊断钩子，每次 embedText 入口同步调用（测试用它断言"嵌入从不在事务里"）。

import { Worker } from 'node:worker_threads'

/** 模型登记表：dim 是**期望值**（模型未加载时的回退维度）；init 成功后以实测为准。 */
export const DEFAULT_MODEL_ID = 'Xenova/bge-m3'
export const DEFAULT_EMBED_MIRROR = 'https://hf-mirror.com'
const MODEL_REGISTRY = {
  'Xenova/bge-small-zh-v1.5': { dim: 512, pooling: 'cls', queryPrefix: '为这个句子生成表示以用于检索相关文章：' },
  'Xenova/bge-m3': { dim: 1024, pooling: 'cls', queryPrefix: '' },
}
/** 任意模型 id 的推理配置：登记表有的用登记表，没有的按 bge 系约定（CLS、无前缀），维度以 worker 实测为准。 */
export function modelConfig(modelId = DEFAULT_MODEL_ID) {
  const id = String(modelId || DEFAULT_MODEL_ID)
  return { id, ...(MODEL_REGISTRY[id] || { dim: 1024, pooling: 'cls', queryPrefix: '' }) }
}
let MODEL_ID = DEFAULT_MODEL_ID
let MODEL_CFG = MODEL_REGISTRY[DEFAULT_MODEL_ID]

/** 当前嵌入维度。let：initEmbedder 成功后按 worker 实测维度改写（ESM 活绑定对全部 importer 生效）。 */
export let DIM = MODEL_CFG.dim
export function embedModelId() { return MODEL_ID }

let _worker = null           // worker 线程（bge 推理专用）
let _mode = 'hash'           // 'bge' | 'hash'
let _bgeEnabled = false      // bge 初始化成功后保持 true，允许空闲卸载后按需懒唤醒
let _lastInitOpts = { cacheDir: null, mirror: DEFAULT_EMBED_MIRROR, modelId: DEFAULT_MODEL_ID, pooling: 'cls', queryPrefix: '', allowRemote: true }
let _idleTimer = null        // 空闲卸载定时器（释放 ~543MB ONNX worker 内存）
let _wakePromise = null      // 懒唤醒并发去重
let _initError = ''
let _nextId = 1
let _initWaiter = null       // initEmbedder 等待 init-result 的 resolve
let _batchWaiter = new Map() // embed-batch 请求 id -> {resolve, reject}
const _pending = new Map()   // embed 请求 id -> {resolve, reject}
let _observer = null         // onEmbedCall 诊断钩子

const EMBED_IDLE_TTL_MS = Math.max(15000, Number(process.env.WEAVE_EMBED_IDLE_MS) || 3 * 60 * 1000)

/** 诊断钩子：每次 embedText 入口同步调用 fn(text, opts)。传 null 卸下。不影响任何嵌入结果。 */
export function onEmbedCall(fn) { _observer = typeof fn === 'function' ? fn : null }

function resolveInit(msg) {
  const r = _initWaiter
  _initWaiter = null
  r?.(msg)
}

function clearIdleTimer() {
  if (_idleTimer !== null) {
    clearTimeout(_idleTimer)
    _idleTimer = null
  }
}

function unloadIdleWorker() {
  _idleTimer = null
  if (!_worker || _pending.size > 0 || _batchWaiter.size > 0) return
  const w = _worker
  _worker = null
  try { w.terminate() } catch {}
}

function touchEmbedWorker() {
  clearIdleTimer()
  if (!_worker || !_bgeEnabled) return
  _idleTimer = setTimeout(unloadIdleWorker, EMBED_IDLE_TTL_MS)
  _idleTimer.unref?.()
}

async function ensureWorkerReady() {
  if (_worker && _mode === 'bge') {
    touchEmbedWorker()
    return true
  }
  if (!_bgeEnabled) return false
  if (_wakePromise) return _wakePromise
  _wakePromise = (async () => {
    try {
      _worker = makeWorker(_lastInitOpts)
      const r = await new Promise((resolve) => { _initWaiter = resolve })
      if (r?.ok) {
        _mode = 'bge'
        if (Number.isFinite(r.dim) && r.dim > 0) DIM = r.dim
        touchEmbedWorker()
        return true
      }
      _worker?.terminate?.()
      _worker = null
      return false
    } catch {
      _worker?.terminate?.()
      _worker = null
      return false
    } finally {
      _wakePromise = null
    }
  })()
  return _wakePromise
}

/** 创建并初始化嵌入 worker（不 await，init 结果经消息回传）。 */
function makeWorker({ cacheDir, mirror, modelId, pooling, queryPrefix, allowRemote }) {
  const w = new Worker(new URL('./embed-worker.js', import.meta.url), { type: 'module' })
  w.on('message', (msg) => {
    if (msg.type === 'init-result') {
      resolveInit(msg)
    } else if (msg.type === 'embed-result') {
      const p = _pending.get(msg.id)
      if (p) { _pending.delete(msg.id); p.resolve(msg.vec) }
    } else if (msg.type === 'embed-batch-result') {
      const p = _batchWaiter.get(msg.id)
      if (p) { _batchWaiter.delete(msg.id); p.resolve(msg.vecs) }
    } else if (msg.type === 'embed-error') {
      const p = _pending.get(msg.id)
      if (p) { _pending.delete(msg.id); p.reject(new Error(msg.error)) }
      const b = _batchWaiter.get(msg.id)
      if (b) { _batchWaiter.delete(msg.id); b.reject(new Error(msg.error)) }
    }
  })
  const fail = (why) => {
    _mode = 'hash'
    _initError = String(why || 'worker failure').slice(0, 200)
    // init 期间崩溃：把等待者放出来（否则 init() 永远悬着）
    resolveInit({ ok: false, error: _initError })
    for (const [, p] of _pending) p.reject(new Error(_initError))
    _pending.clear()
    for (const [, b] of _batchWaiter) b.reject(new Error(_initError))
    _batchWaiter.clear()
    if (_worker === w) { _worker = null; _bgeEnabled = false }
  }
  w.on('error', (e) => fail(e?.message || e))
  w.on('exit', (code) => { if (_worker === w && _bgeEnabled) fail('worker exited with code ' + code) })
  // LOCAL PATCH (2026-11-23): 模型配置（id/池化/查询前缀）由登记表统一下发
  w.postMessage({ type: 'init', cacheDir, mirror, modelId, pooling, queryPrefix, allowRemote: allowRemote !== false })
  return w
}

/** 初始化嵌入器：成功 → 'bge'；失败 → 'hash:<原因>'（调用方据此降级）。
 * LOCAL PATCH (2026-11-23): 成功后按 worker 探针**实测维度**改写 DIM（不硬编码）。
 * @param {{cacheDir?: string|null, mirror?: string|false|null, modelId?: string, timeoutMs?: number, allowRemote?: boolean}} [opts]
 */
export async function initEmbedder({ cacheDir = null, mirror = null, modelId = null, timeoutMs = 120000, allowRemote = true } = {}) {
  try {
    clearIdleTimer()
    const cfg = modelConfig(modelId)
    MODEL_ID = cfg.id
    MODEL_CFG = cfg
    if (_mode !== 'bge') DIM = cfg.dim
    const mirrorUrl = (mirror === false || mirror === '' || mirror === null) ? (mirror === null ? DEFAULT_EMBED_MIRROR : '') : (mirror === true ? DEFAULT_EMBED_MIRROR : String(mirror))
    _lastInitOpts = { cacheDir, mirror: mirrorUrl, modelId: cfg.id, pooling: cfg.pooling, queryPrefix: cfg.queryPrefix, allowRemote }
    _worker?.terminate?.()
    _batchWaiter = new Map()
    _worker = makeWorker(_lastInitOpts)
    let timer = null
    const r = await new Promise((resolve) => {
      _initWaiter = resolve
      if (timeoutMs > 0) {
        timer = setTimeout(() => resolveInit({ ok: false, error: 'init timed out after ' + timeoutMs + 'ms' }), timeoutMs)
        timer.unref?.()
      }
    })
    if (timer) clearTimeout(timer)
    if (r?.ok) {
      _mode = 'bge'
      _bgeEnabled = true
      if (Number.isFinite(r.dim) && r.dim > 0) DIM = r.dim
      touchEmbedWorker()
      return 'bge'
    }
    _mode = 'hash'
    _bgeEnabled = false
    _initError = r?.error || 'worker init failed'
    _worker?.terminate?.()
    _worker = null
    return 'hash:' + _initError
  } catch (e) {
    _mode = 'hash'
    _bgeEnabled = false
    _initError = String(e?.message || e).slice(0, 200)
    _worker?.terminate?.()
    _worker = null
    return 'hash:' + _initError
  }
}

export function embedMode() { return _mode }
export function embedInitError() { return _initError }
export function embedWorkerAlive() { return _worker !== null }

/** v8.1：终止嵌入 worker（MemorySystem.close() 调用）。
 * 不终止的话 worker 线程会作为活跃句柄阻止 node 进程自然退出，
 * verify-hooks / verify-all 等无头验证会在全绿后卡住不退出。 */
export function closeEmbedder() {
  clearIdleTimer()
  _bgeEnabled = false
  const w = _worker
  _worker = null
  _mode = 'hash'
  if (w) {
    try {
      for (const [, p] of _pending) p.resolve(null) // 挂起的请求降级返回
      _pending.clear()
      for (const [, b] of _batchWaiter) b.resolve(null)
      _batchWaiter = new Map()
      w.terminate()
    } catch { /* 终止失败不阻断关闭 */ }
  }
}

/* ── 回退模式：哈希技巧（原实现，同步、零依赖）── */

function h32(str, seed = 0x811c9dc5) {
  let h = seed >>> 0
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h >>> 0
}

/** 文本 → 稀疏词袋（英文词 + CJK双字 + 单字 + snake_case 分段），与 db.terms 同源 */
function bag(text) {
  const s = String(text || '').toLowerCase()
  const tf = new Map()
  const bump = (t) => tf.set(t, (tf.get(t) || 0) + 1)
  for (const w of s.split(/[^a-z0-9_\u4e00-\u9fff]+/)) {
    if (w.length >= 2) bump(w)
    if (w.length > 10 && w.includes('_')) for (const seg of w.split('_')) if (seg.length >= 2) bump(seg)
  }
  const cjk = s.replace(/[^\u4e00-\u9fff]/g, '')
  for (let i = 0; i + 1 < cjk.length; i++) bump(cjk.slice(i, i + 2))
  for (const m of s.matchAll(/[\u4e00-\u9fff]/g)) bump(m[0])
  return tf
}

function embedHash(text) {
  const v = new Float32Array(DIM)
  const tf = bag(text)
  for (const [t, f] of tf) {
    const hv = h32(t)
    const idx = hv % DIM
    const sign = (hv >>> 31) & 1 ? -1 : 1
    v[idx] += sign * (1 + Math.log(f))
  }
  let norm = 0
  for (let i = 0; i < DIM; i++) norm += v[i] * v[i]
  norm = Math.sqrt(norm) || 1
  for (let i = 0; i < DIM; i++) v[i] /= norm
  return v
}

/* ── 主接口 ── */

/**
 * 嵌入主入口（异步，v8.1 起推理在 worker 线程）。
 * @param {string} text
 * @param {{isQuery?: boolean}} opts 查询侧加检索指令前缀（按模型登记表；bge-m3 为空）
 * @returns {Promise<Float32Array>} L2 归一化后的向量（维度 = 当前 DIM，由模型实测决定）
 */
export async function embedText(text, { isQuery = false } = {}) {
  if (_observer) { try { _observer(text, { isQuery }) } catch { /* 诊断钩子不许影响嵌入 */ } }
  if (_mode === 'bge' && (await ensureWorkerReady()) && _worker) {
    const id = _nextId++
    return new Promise((resolve, reject) => {
      _pending.set(id, { resolve, reject })
      try {
        _worker.postMessage({ type: 'embed', id, text: String(text || ''), isQuery: Boolean(isQuery) })
      } catch (e) {
        _pending.delete(id)
        reject(e)
      }
    }).then((vec) => {
      touchEmbedWorker()
      return vec && vec.length === DIM ? vec : embedHash(text)
    })
  }
  return embedHash(text)
}

/** 同步哈希嵌入（仅供确需同步的旧路径/测试使用；主链路一律 embedText） */
export function embed(text) { return embedHash(text) }

/**
 * 批量嵌入（LOCAL PATCH 2026-11-23）：一次 worker 往返嵌入 N 条文本。
 * 全量重嵌脚本用；语义与逐条 embedText 一致（同一 extractor、同一池化/归一化）。
 * @param {string[]} texts
 * @param {{isQuery?: boolean}} opts
 * @returns {Promise<(Float32Array|null)[]>} 与入参等长的向量数组（降级时元素为 null）
 */
export async function embedBatch(texts, { isQuery = false } = {}) {
  const arr = Array.isArray(texts) ? texts : [...texts]
  if (!arr.length) return []
  if (_mode === 'bge' && (await ensureWorkerReady()) && _worker) {
    const id = _nextId++
    return new Promise((resolve, reject) => {
      _batchWaiter.set(id, { resolve, reject })
      try {
        _worker.postMessage({ type: 'embed-batch', id, texts: arr.map((t) => String(t || '')), isQuery: Boolean(isQuery) })
      } catch (e) {
        _batchWaiter.delete(id)
        reject(e)
      }
    }).then((vecs) => {
      touchEmbedWorker()
      if (!Array.isArray(vecs)) return arr.map(() => null)
      return vecs.map((v) => (v && v.length === DIM ? v : null))
    })
  }
  return arr.map(() => null)
}
export function cosine(a, b) {
  let dot = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) dot += a[i] * b[i]
  return dot
}

/** cosine 的"池内第 i 个向量"版本 —— 2026-09-27 延迟优化。 */
export function cosineAt(vecs, i, qv) {
  const o = i * DIM
  const n = qv.length < DIM ? qv.length : DIM
  let dot = 0
  for (let k = 0; k < n; k++) dot += qv[k] * vecs[o + k]
  return dot
}

/** 批量点积：把 vecs 前 n 个向量各自对 qv 的余弦写进 out（纯内存，无分配）。 */
export function cosinesAt(vecs, n, qv, out) {
  const d = qv.length < DIM ? qv.length : DIM
  let i = 0
  for (; i + 3 < n; i += 4) {
    const o0 = i * DIM, o1 = o0 + DIM, o2 = o1 + DIM, o3 = o2 + DIM
    let d0 = 0, d1 = 0, d2 = 0, d3 = 0
    for (let k = 0; k < d; k++) {
      const a = qv[k]
      d0 += a * vecs[o0 + k]
      d1 += a * vecs[o1 + k]
      d2 += a * vecs[o2 + k]
      d3 += a * vecs[o3 + k]
    }
    out[i] = d0; out[i + 1] = d1; out[i + 2] = d2; out[i + 3] = d3
  }
  for (; i < n; i++) {
    const o = i * DIM
    let s = 0
    for (let k = 0; k < d; k++) s += qv[k] * vecs[o + k]
    out[i] = s
  }
  return out
}

/**
 * 编码嵌入向量为 BLOB（float32 原样，2048B）。
 */
export function encodeBlob(v) {
  return Buffer.from(v.buffer, v.byteOffset, v.byteLength)
}

/**
 * 解码嵌入向量 BLOB（float32 原样；兼容旧 int8 格式）。
 * LOCAL PATCH (2026-11-23): 严格格式校验 —— 只认 float32(DIM*4) 与 int8+scale(DIM+4)
 * 两种**本维度**格式，其它长度一律返回 null。旧实现的兜底 int8 分支会把换模型后
 * 遗留的旧维度 float32 BLOB（如 512 维的 2048B）读成**垃圾向量**并通过长度检查
 * 混进向量池污染排序（比"跳过"更糟）；现在按"无嵌入"跳过。
 */
export function decodeBlob(buf) {
  if (!buf) return null
  const b = Buffer.from(buf.buffer ?? buf, buf.byteOffset ?? 0, buf.length)
  if (b.length === DIM * 4) {
    return new Float32Array(b.buffer, b.byteOffset, DIM)
  }
  if (b.length !== DIM + 4) return null
  const out = new Float32Array(DIM)
  const scale = b.readFloatLE(DIM) || 127
  for (let i = 0; i < DIM; i++) {
    out[i] = b.readInt8(i) / scale
  }
  let norm = 0
  for (let i = 0; i < DIM; i++) norm += out[i] * out[i]
  norm = Math.sqrt(norm)
  if (norm > 1e-9) {
    const inv = 1 / norm
    for (let i = 0; i < DIM; i++) out[i] *= inv
  }
  return out
}