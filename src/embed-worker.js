/**
 * embed-worker.js —— 嵌入 worker：在独立 worker 线程内加载嵌入模型并执行推理。
 *
 * 为什么：嵌入推理（@huggingface/transformers ONNX/WASM）在主线程执行会阻塞
 * 宿主主进程（每回合查询 + 每批维护都会触发）。v8.1 把推理搬进 worker_threads，
 * 主线程只发消息、拿结果（Float32Array 走 transferable 零拷贝），零阻塞。
 *
 * LOCAL PATCH (2026-11-23): 换装 bge-m3（XLM-R 24 层，1024 维）。
 *   - 模型 id / 池化方式 / 查询前缀改由 init 消息传入（登记表在 embed.js，单一事实源）；
 *   - init 末尾跑一条探针推理：验证链路可用 + 实测输出维度（DIM 不再硬编码 512）；
 *   - 新增 embed-batch 批量协议（全量重嵌用；单条 embed 协议不变）。
 *   池化：bge-m3 官方用法为 CLS 池化（XLMRobertaModel，取 [CLS] 隐状态），
 *   与 bge-small 相同；查询侧 bge-m3 官方明确"短查询→短/常规文本检索无需指令前缀"
 *   （前缀是 bge-small-zh-v1.5 的约定），故 queryPrefix 置空。
 *
 * 消息协议：
 *   请求 { type:'init', cacheDir, mirror, modelId, pooling, queryPrefix }
 *     -> { type:'init-result', ok, mode, model, dim, ms, error }
 *   请求 { type:'embed', id, text, isQuery }
 *     -> { type:'embed-result', id, vec } | { type:'embed-error', id, error }
 *   请求 { type:'embed-batch', id, texts, isQuery }
 *     -> { type:'embed-batch-result', id, vecs } | { type:'embed-error', id, error }
 */
import { parentPort } from 'node:worker_threads'

let _extractor = null
let _mode = 'hash'
let _pooling = 'cls'
let _queryPrefix = ''

async function init({ cacheDir = null, mirror = '', modelId = 'Xenova/bge-m3', pooling = 'cls', queryPrefix = '', allowRemote = true } = {}) {
  try {
    const tf = await import('@huggingface/transformers')
    // mirror：模型下载源的镜像地址（字符串）；空串 = 不覆盖库的默认源。只有真正去取文件时才会用到。
    if (typeof mirror === 'string' && mirror) tf.env.remoteHost = mirror
    if (cacheDir) tf.env.cacheDir = cacheDir
    // allowRemote=false：离线模式 —— 只认缓存目录里已有的权重，缺文件就失败，绝不联网下载。
    tf.env.allowRemoteModels = allowRemote !== false
    tf.env.allowLocalModels = false
    const t0 = Date.now()
    _extractor = await tf.pipeline('feature-extraction', modelId, { dtype: 'q8' })
    _pooling = pooling
    _queryPrefix = queryPrefix || ''
    // 探针：验证推理链路端到端可用，并**实测**输出维度（以模型为准，主线程据此更新 DIM）
    const probe = await _extractor('初始化探针', { pooling: _pooling, normalize: true })
    const dim = probe.data.length
    _mode = 'bge'
    return { ok: true, mode: 'bge', model: modelId, dim, ms: Date.now() - t0, error: '' }
  } catch (e) {
    _mode = 'hash'
    return { ok: false, mode: 'hash', model: modelId, dim: 0, ms: 0, error: String(e?.message || e).slice(0, 200) }
  }
}

parentPort.on('message', async (msg) => {
  try {
    if (msg.type === 'init') {
      const r = await init(msg)
      parentPort.postMessage({ type: 'init-result', ...r })
      return
    }
    if (msg.type === 'embed') {
      if (_mode === 'bge' && _extractor) {
        const input = msg.isQuery ? _queryPrefix + String(msg.text || '') : String(msg.text || '')
        const out = await _extractor(input, { pooling: _pooling, normalize: true })
        const vec = new Float32Array(out.data) // 维度由模型决定（bge-m3=1024），已 L2 归一化
        parentPort.postMessage({ type: 'embed-result', id: msg.id, vec }, [vec.buffer])
      } else {
        // worker 侧降级（理论上 init 失败后主线程已切 hash，不会发 embed 请求；兜底）
        parentPort.postMessage({ type: 'embed-result', id: msg.id, vec: null })
      }
    }
    if (msg.type === 'embed-batch') {
      // LOCAL PATCH (2026-11-23): 批量嵌入（全量重嵌脚本用）。一次 tokenizer+forward 处理
      // N 条，吞吐远高于逐条；padding+attention_mask 下逐行 CLS 与单条语义一致。
      if (_mode === 'bge' && _extractor) {
        const texts = (msg.texts || []).map((t) => (msg.isQuery ? _queryPrefix + String(t || '') : String(t || '')))
        const out = await _extractor(texts, { pooling: _pooling, normalize: true })
        const D = out.dims[out.dims.length - 1]
        const n = out.dims[0]
        const vecs = []
        const bufs = []
        for (let i = 0; i < n; i++) {
          const copy = new Float32Array(out.data.subarray(i * D, (i + 1) * D)) // 拷出独立 buffer 再 transfer
          vecs.push(copy)
          bufs.push(copy.buffer)
        }
        parentPort.postMessage({ type: 'embed-batch-result', id: msg.id, vecs }, bufs)
      } else {
        parentPort.postMessage({ type: 'embed-batch-result', id: msg.id, vecs: null })
      }
    }
  } catch (e) {
    parentPort.postMessage({ type: 'embed-error', id: msg?.id ?? -1, error: String(e?.message || e).slice(0, 300) })
  }
})
