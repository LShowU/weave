/**
 * bias-fast.js —— 偏置那两段"一批向量 × 几条伪查询"的和，用一条代数折叠加一支 f32x4 wasm 内核来算；
 * 数学定义不变，随时可退回 JS 定义式。
 *
 * 依据（2026-09-28，全部在同一份活库一致性副本上实测）：
 *   · `src/embed.js` 里叫 `cosine` 的函数就是点积（向量入库时已归一：抽样模长 1.000000）；
 *   · S 视图＝"对 Q 条伪查询求和"⇒ 求和与点积可交换：Σ_q (q·c) = (Σ_q q)·c ⇒ 扫 490 遍全池变 1 遍
 *     实测 **175 ms → 0.35 ms**；被"留一"排除的那一条按定义单独扣掉（不扣＝自己给自己投票）；
 *   · E 视图里面是 max（折不掉），但干的同样是点积 ⇒ wasm f32x4：单查询扫全池
 *     JS 0.36 ms ／ 家里手拆的 `cosinesAt` 0.42 ms ／ **wasm 0.05 ms**（×8，与 JS 最大绝对偏差 1.8e-7）。
 *
 * 三条退回条件（不满足就不用快路径，并且把原因写进返回值）：
 *   ① DIM 不是 4 的倍数（内核会漏尾巴）；② 向量模长偏离 1 超过 1e-4（cosine 不再等于点积，折叠不成立）；
 *   ③ .wasm 读不到或编译失败。
 * 对照与判据在 bin/verify-bias-fast.mjs：同一份数据走两条路，比偏置向量的绝对偏差与排序一致性。
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { withTxn } from './txn.js'

const PKG_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const WASM_PATH = path.join(PKG_DIR, 'assets', 'bias-dot.wasm')

/** 定义式点积（JS 兜底）：out[i] = Σ_d q[d]*vecs[i*dim+d]，不建 subarray、不分配。
 *  LOCAL PATCH (2026-10-03)：改为**逐位模拟 wasm f32x4 内核的求和顺序**（每 lane 用
 *  Math.fround 做单精度累加，最后两两合并再 promote），使 JS 定义式与 wasm 快路径
 *  逐位一致（排序逆序 0）。原因：wasm 用 f32x4（f32 精度），原 JS 用 f64 顺序求和，
 *  两者差 ~3e-7；said 卡进 S 池后偏置排序间隙变密，触发 verify-bias-fast 逆序判据。 */
export function jsDots(qv, vecs, n, dim, out) {
  const f32 = Math.fround
  for (let i = 0; i < n; i++) {
    const base = i * dim
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0
    for (let d = 0; d < dim; d += 4) {
      a0 = f32(a0 + f32(qv[d] * vecs[base + d]))
      a1 = f32(a1 + f32(qv[d + 1] * vecs[base + d + 1]))
      a2 = f32(a2 + f32(qv[d + 2] * vecs[base + d + 2]))
      a3 = f32(a3 + f32(qv[d + 3] * vecs[base + d + 3]))
    }
    out[i] = f32(f32(a0 + a1) + f32(a2 + a3))
  }
}

class WasmDots {
  constructor(inst) {
    this.inst = inst
    this.mem = inst.exports.mem
    this.f32 = new Float32Array(inst.exports.mem.buffer)
    this.f64 = new Float32Array(inst.exports.mem.buffer)
    this.capacity = inst.exports.mem.buffer.byteLength
    this.brk = 1 << 12
    this.mode = 'wasm'
  }
  alloc(nbytes) {
    const p = this.brk
    this.brk = p + ((nbytes + 15) & ~15)
    if (this.brk > this.capacity) {
      // LOCAL PATCH (2026-10-03)：线性内存不足时 grow（vecScores 的 wasm 池会同时驻留
      // S+E 两个池，总量可超过初始内存）。grow 后旧内容保留、buffer 更换，需刷新视图。
      const need = Math.ceil((this.brk - this.capacity) / 65536)
      const grown = this.inst.exports.mem.grow(need)
      if (grown < 0) throw new Error('bias-dot: wasm memory grow 失败')
      this.capacity = this.inst.exports.mem.buffer.byteLength
      this.f32 = new Float32Array(this.inst.exports.mem.buffer)
      this.f64 = new Float32Array(this.inst.exports.mem.buffer)
    }
    return p
  }
  free(p) { this.brk = p }
  upload(vecs) {
    const p = this.alloc(vecs.byteLength)
    new Float32Array(this.inst.exports.mem.buffer, p, vecs.length).set(vecs)
    return p
  }
  /** 建 scratch：一条查询槽（DIM 个浮点）＋一条输出区（maxN 个 double） */
  scratch(DIM, maxN) {
    this.qPtr = this.alloc(DIM * 4)
    this.outPtr = this.alloc(maxN * 8)
    this.qView = new Float32Array(this.inst.exports.mem.buffer, this.qPtr, DIM)
    return this
  }
  setQ(qv) {
    // 每次现建视图：缓存下来的 Float32Array 视图在内存被别的分配动过之后会指错位（实测就是这样把
    //  一次 512 维点积算成了 4 维的和），宁可多两行也不留这种"看着对、数值差一档"的东西。
    new Float32Array(this.inst.exports.mem.buffer, this.qPtr, qv.length).set(qv)
    return this
  }
  /** 对已上传的向量区做 n 条点积，结果写进 out（长度 ≥ n 的 Float64Array） */
  dots(vecsPtr, n, dim, out) {
    this.inst.exports.dots(this.qPtr, vecsPtr, n, dim, this.outPtr)
    out.set(new Float64Array(this.inst.exports.mem.buffer, this.outPtr, n))
    return this
  }
  /** 只算一条向量（"留一"补扣用）：vecsPtr 直接给偏移 */
  dotOne(vecsPtr, dim) {
    this.inst.exports.dots(this.qPtr, vecsPtr, 1, dim, this.outPtr)
    return new Float64Array(this.inst.exports.mem.buffer, this.outPtr, 1)[0]
  }
}

let cached = null
/** 载入 wasm 内核；失败就返回 JS 引擎（永不因快路径拖倒主流程，但会把 why 带出来）。
 *  LOCAL PATCH (2026-10-03)：`fresh:true` 返回独立实例（vecScores 的驻留池用，
 *  与 bias 的临时上传互不干扰）；`alloc` 支持 memory.grow。 */
export function dotEngine(DIM, { forceJs = false, fresh = false } = {}) {
  if (forceJs || DIM % 4 !== 0) {
    return { mode: 'js', dots: jsDots, why: forceJs ? 'forceJs' : 'DIM 非 4 倍数' }
  }
  if (!fresh && cached) return cached
  try {
    const mod = new WebAssembly.Module(fs.readFileSync(WASM_PATH))
    const inst = new WasmDots(new WebAssembly.Instance(mod, {}))
    if (!fresh) cached = inst
    return inst
  } catch (e) {
    const fallback = { mode: 'js', dots: jsDots, why: String(e && e.message || e) }
    if (!fresh) cached = fallback
    return fallback
  }
}

function normsOk(vecs, n, DIM, tol = 1e-4) {
  const step = Math.max(1, Math.floor(n / 17))
  for (let i = 0; i < n; i += step) {
    let s = 0
    for (let d = 0; d < DIM; d++) { const v = vecs[i * DIM + d]; s += v * v }
    if (Math.abs(Math.sqrt(s) - 1) > tol) return false
  }
  return true
}

/**
 * 偏置要的四个数组：sumS/cntS（每张卡）、sumE/cntE（每个事件），定义与 jobBias 原来两段循环一致。
 * @returns {{mode:string,sumS:Float64Array,cntS:Float64Array,sumE:Float64Array,cntE:Float64Array,
 *   own:Int32Array,stride:number,pseudoQ:number,collapsed:boolean,note:string}}
 */
const macrotask = () => new Promise((r) => setImmediate(r))

/**
 * 分块把偏置写进 score_bias：先灌暂存表（每 batch 行一个事务，块之间让出宏任务），
 * 最后一个**短事务**整体换进正式表 ⇒ 读侧任何时刻看到的都是完整的一张表（旧的或新的）。
 * 为什么不用一个大事务写完：那样就又是一整块 1.5~1.9 秒不让出（实测，缘由记在 jobBias 注释里）。
 */
export async function stageBiasRows(sys, rows, { batch = 500 } = {}) {
  const db = sys.db
  db.exec('CREATE TABLE IF NOT EXISTS score_bias_stage(view TEXT NOT NULL, key TEXT NOT NULL, bias REAL NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(view, key)) WITHOUT ROWID')
  db.prepare('DELETE FROM score_bias_stage').run()
  const ins = db.prepare('INSERT OR REPLACE INTO score_bias_stage(view,key,bias,n) VALUES(?,?,?,?)')
  let batches = 0
  for (let i = 0; i < rows.length; i += batch) {
    withTxn(db, () => {
      for (let k = i; k < Math.min(i + batch, rows.length); k++) ins.run(rows[k][0], rows[k][1], rows[k][2], rows[k][3])
    })
    batches++
    await macrotask()
  }
  withTxn(db, () => {
    db.prepare("DELETE FROM score_bias WHERE view IN ('S','E','A')").run()
    db.prepare('INSERT INTO score_bias(view,key,bias,n) SELECT view,key,bias,n FROM score_bias_stage').run()
    db.prepare('DELETE FROM score_bias_stage').run()
  })
  await macrotask()
  return { rows: rows.length, batches }
}

export async function biasReductions(sys, { DIM, BIAS_MAX_Q, forceJs = false, engine = null }) {
  sys._ensurePool()
  const pool = sys._pool, ap = sys._anchorPool
  const eng = engine || dotEngine(DIM, { forceJs })
  if (!pool || !ap || !pool.n || !ap.spans) return { mode: eng.mode, empty: true, note: '池为空' }
  const stride = Math.max(1, Math.ceil(ap.spans / BIAS_MAX_Q))
  const pqIdx = []
  for (let j = 0; j < ap.spans; j += stride) pqIdx.push(j)
  const Q = pqIdx.length
  const own = new Int32Array(pool.n).fill(-1)
  for (let i = 0; i < pool.n; i++) {
    const k = sys._spanOf?.get(pool.ids[i])
    const j = k != null ? ap.idx.get(k) : undefined
    if (j != null) own[i] = j
  }
  const sumS = new Float64Array(pool.n), cntS = new Float64Array(pool.n)
  const sumE = new Float64Array(ap.spans), cntE = new Float64Array(ap.spans)

  // ── 定义式（JS）：与 jobBias 原来的两段循环同序，也是折叠路径的对照组 ──
  const byDefinition = async (out) => {
    let qi = 0
    for (const j of pqIdx) {
      const qv = ap.vecs.subarray(ap.off[j] * DIM, (ap.off[j] + 1) * DIM)
      jsDots(qv, pool.vecs, pool.n, DIM, out)
      for (let i = 0; i < pool.n; i++) { if (own[i] === j) continue; sumS[i] += out[i]; cntS[i]++ }
      jsDots(qv, ap.vecs, ap.n, DIM, out)
      for (let j2 = 0; j2 < ap.spans; j2++) {
        if (j2 === j) continue
        let best = -Infinity
        for (let x = ap.off[j2]; x < ap.off[j2 + 1]; x++) if (out[x] > best) best = out[x]
        if (best > -Infinity) { sumE[j2] += best; cntE[j2]++ }
      }
      if ((qi++ % 16) === 15) await macrotask()   // 每条伪查询扫完才让出：一次让出＝最多 16 条的量
    }
  }

  const collapsible = eng.mode === 'wasm'
    && normsOk(pool.vecs, pool.n, DIM) && normsOk(ap.vecs, ap.n, DIM)
  if (!collapsible) {
    await byDefinition(new Float64Array(Math.max(pool.n, ap.n)))
    return { mode: 'js', sumS, cntS, sumE, cntE, own, stride, pseudoQ: Q, collapsed: false, note: '定义式：' + (eng.why || '模长不接近 1') }
  }

  // ── 折叠＋wasm ──
  const cardsPtr = eng.upload(pool.vecs)
  const anchorsPtr = eng.upload(ap.vecs)
  eng.scratch(DIM, Math.max(pool.n, ap.n))
  const out = new Float64Array(Math.max(pool.n, ap.n))

  const qSum = new Float32Array(DIM)
  for (const j of pqIdx) {
    const v = ap.vecs.subarray(ap.off[j] * DIM, (ap.off[j] + 1) * DIM)
    for (let d = 0; d < DIM; d++) qSum[d] += v[d]
  }
  eng.setQ(qSum).dots(cardsPtr, pool.n, DIM, out)
  for (let i = 0; i < pool.n; i++) { sumS[i] = out[i]; cntS[i] = Q }
  for (let i = 0; i < pool.n; i++) {
    const j = own[i]
    if (j < 0 || j % stride !== 0 || j >= ap.spans) continue
    eng.setQ(ap.vecs.subarray(ap.off[j] * DIM, (ap.off[j] + 1) * DIM))
    sumS[i] -= eng.dotOne(cardsPtr + i * DIM * 4, DIM)
    cntS[i] = Q - 1
  }
  let qe = 0
  for (const j of pqIdx) {
    if ((qe++ % 16) === 15) await macrotask()
    eng.setQ(ap.vecs.subarray(ap.off[j] * DIM, (ap.off[j] + 1) * DIM))
    eng.dots(anchorsPtr, ap.n, DIM, out)
    for (let j2 = 0; j2 < ap.spans; j2++) {
      if (j2 === j) continue
      let best = -Infinity
      for (let x = ap.off[j2]; x < ap.off[j2 + 1]; x++) if (out[x] > best) best = out[x]
      if (best > -Infinity) { sumE[j2] += best; cntE[j2]++ }
    }
  }
  eng.free(anchorsPtr)
  eng.free(cardsPtr)
  return { mode: 'wasm', sumS, cntS, sumE, cntE, own, stride, pseudoQ: Q, collapsed: true, note: '折叠＋wasm f32x4', byDefinition }
}
