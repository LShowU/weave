// anchor-store.js —— span_anchor 嵌入 BLOB 的 sidecar 存储（LOCAL PATCH 2026-11-25, u5）
//
// 病（快照实测 2026-11-25）：span_anchor 表 22,176 行 × 4,096B（bge-m3 1024 维 float32）
// = 86.6MB 原始 BLOB，占整库 52.9%（紧凑后 163.7MB）—— 锚点向量把主库撑大了。
//
// 方案：嵌入 BLOB 移到 sidecar 文件（<dbPath 去掉 .sqlite> + "-anchors.bin"），
// 主库只留元数据：span_anchor 增加 off / len 两列（字节偏移 + 长度），embedding 置空 BLOB。
// 读侧（_ensurePool / ensureAnchorBinary）与写侧（setAnchor / jobAnchors / _ensureAnchors
// 全量重建）全部走本模块，主库从此不再存锚点向量。
//
// 崩溃安全（顺序不可反）：
//   · 写 = 先 append 到 sidecar，再 INSERT 元数据。中途崩溃只留孤儿字节（读侧以元数据
//     的 off/len 为准，孤儿字节无害；下次 append 从文件末尾继续，offset 仍正确）。
//   · 迁移幂等可续跑：只处理 `off IS NULL AND length(embedding)>0` 的行；已迁移行
//     （off 已记、embedding 已清空）天然跳过。
//   · 全量重建（anchor_version 变化）**不再先截断活文件**（Phase 0 #7）：全部字节先写进
//     临时文件，元数据在一个事务里提交，然后 rename 原子换入 —— 重建期间的读侧看到的
//     始终是完整的旧文件或完整的新文件，再也不会是空/半截的 E 通道。
//   · 记录 sidecar 字节的事务提交之前先 fsync（Phase 0 #7）：synchronous=NORMAL 下断电
//     可能让元数据指到尚未落盘的字节，读侧会把它当 vec=null 静默跳过。
//
// 兼容：off/len 为空且 embedding 非空的行 = 迁移前写入的旧格式，读侧回退 decodeBlob；
// 因此新旧行可以共存，迁移前后代码都能读整张表。
import fs from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { decodeBlob, DIM } from './embed.js'
import { isReadOnly, withTxn } from './txn.js'

/** sidecar 路径：与主库同目录，<名字去 .sqlite>-anchors.bin */
export function anchorStorePath(dbPath) {
  return String(dbPath || '').replace(/\.sqlite$/, '') + '-anchors.bin'
}

let _fd = null        // 活文件的追加句柄（按路径缓存，进程内单例；closeAnchorStore 释放）
let _fdPath = null
let _build = null     // 进行中的全量重建 { live, tmp, fd, size, epoch, sealed }

const tempPath = (live, epoch) => `${live}.tmp-${epoch}`
const metaGet = (db, key) => db.prepare('SELECT value FROM meta WHERE key=?').get(key)?.value
const metaSet = (db, key, value) => db.prepare('INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value').run(key, String(value))

function fsyncDir(file) {
  // 目录项 fsync 是 best effort：Windows 不允许以 'r' 打开目录（EISDIR），失败不致命 —— rename 本身已是原子的。
  try { const fd = fs.openSync(path.dirname(file), 'r'); try { fs.fsyncSync(fd) } finally { fs.closeSync(fd) } } catch { /* best effort */ }
}

function sidecarFd(sidecarPath) {
  if (_fd !== null && _fdPath === sidecarPath) return _fd
  if (_fd !== null) { try { fs.closeSync(_fd) } catch {} _fd = null }
  _fd = fs.openSync(sidecarPath, 'a')          // 追加写；不存在则创建
  _fdPath = sidecarPath
  return _fd
}

/** 关闭 sidecar 句柄（进程退出/测试收尾用；MemorySystem.close() 调用）。进行中的重建被丢弃。 */
export function closeAnchorStore() {
  if (_build) { try { fs.closeSync(_build.fd) } catch {} try { fs.rmSync(_build.tmp, { force: true }) } catch {} _build = null }
  if (_fd !== null) { try { fs.closeSync(_fd) } catch {} _fd = null; _fdPath = null }
}

/** 把一条已编码 BLOB 追加进 sidecar，返回 {off, len}。先写字节、后写元数据（调用方负责 INSERT）。
 *  进行中的全量重建（resetAnchorStore 开启）期间，字节写进临时文件而不是活文件。
 *  Phase 0 #8：每次追加前重新 fstat 取文件末尾 —— 缓存的 _size 在别的进程追加过之后就错了。 */
export function appendAnchorBlob(sidecarPath, blob) {
  if (_build && _build.live === sidecarPath) {
    const off = _build.size
    fs.writeSync(_build.fd, blob)
    _build.size += blob.length
    return { off, len: blob.length }
  }
  const fd = sidecarFd(sidecarPath)
  const off = fs.fstatSync(fd).size
  fs.writeSync(fd, blob)
  return { off, len: blob.length }
}

/** 把活文件的追加刷到盘上。调用方在**记录这些字节的那个事务 COMMIT 之前**调用（Phase 0 #7）。 */
export function flushAnchorStore(sidecarPath) {
  if (_fd !== null && _fdPath === sidecarPath) fs.fsyncSync(_fd)
  if (_build && _build.live === sidecarPath && !_build.sealed) fs.fsyncSync(_build.fd)
}

/* ── 全量重建：临时文件 → 元数据事务 → 原子换入 ───────────────────────────── */

/** 开始全量重建：打开一个空的临时 sidecar，之后的 appendAnchorBlob 都写进它。活文件原样不动。
 *  返回 { tmp, epoch }；epoch 是这次重建的标识，调用方把它连同字节数写进 meta（见 recordAnchorEpoch）。 */
export function resetAnchorStore(sidecarPath) {
  if (_build && _build.live === sidecarPath) abortAnchorStore(sidecarPath)
  fs.mkdirSync(path.dirname(sidecarPath), { recursive: true })
  const epoch = randomUUID()
  const tmp = tempPath(sidecarPath, epoch)
  const fd = fs.openSync(tmp, 'w')            // 独占的新文件；'w' 只会截断这个刚生成的唯一名字
  _build = { live: sidecarPath, tmp, fd, size: 0, epoch, sealed: false }
  return { tmp, epoch }
}

/** 临时文件写完：fsync 并关闭句柄。之后仍需 swapAnchorStore 才会对读侧可见。 */
export function sealAnchorStore(sidecarPath) {
  if (!_build || _build.live !== sidecarPath) throw new Error('anchor-store: no rebuild in progress for ' + sidecarPath)
  if (!_build.sealed) { fs.fsyncSync(_build.fd); fs.closeSync(_build.fd); _build.sealed = true }
  return { tmp: _build.tmp, bytes: _build.size, epoch: _build.epoch }
}

/** 元数据提交之后调用：rename(tmp → live) 原子换入，再 fsync 目录。 */
export function swapAnchorStore(sidecarPath) {
  if (!_build || _build.live !== sidecarPath) throw new Error('anchor-store: no rebuild in progress for ' + sidecarPath)
  const b = _build
  if (!b.sealed) sealAnchorStore(sidecarPath)
  // 活文件若正被本进程以追加句柄打开，先关掉：Windows 上 rename 不覆盖已打开的文件
  if (_fd !== null && _fdPath === sidecarPath) { try { fs.closeSync(_fd) } catch {} _fd = null; _fdPath = null }
  fs.renameSync(b.tmp, sidecarPath)
  fsyncDir(sidecarPath)
  _build = null
}

/** 放弃进行中的重建：删临时文件，活文件不受影响。只在元数据**尚未提交**时用。 */
export function abortAnchorStore(sidecarPath) {
  if (!_build || _build.live !== sidecarPath) return
  try { if (!_build.sealed) fs.closeSync(_build.fd) } catch {}
  try { fs.rmSync(_build.tmp, { force: true }) } catch {}
  _build = null
}

/** 元数据已提交、但换入失败：保留临时文件并松开句柄（reconcileAnchorStore 下次打开时补做 rename）。 */
export function detachAnchorRebuild(sidecarPath) {
  if (!_build || _build.live !== sidecarPath) return
  try { if (!_build.sealed) fs.closeSync(_build.fd) } catch {}
  _build = null
}

/** 在元数据事务**内部**调用：记下这次重建的 epoch / 字节数，状态 pending。 */
export function recordAnchorEpoch(db, epoch, bytes) {
  metaSet(db, 'sidecar_epoch', epoch)
  metaSet(db, 'sidecar_bytes', bytes)
  metaSet(db, 'sidecar_epoch_state', 'pending')
}

/** 换入完成之后调用：状态 done。 */
export function completeAnchorEpoch(db) { withTxn(db, () => metaSet(db, 'sidecar_epoch_state', 'done')) }

/**
 * 打开库时的恢复（幂等）：上次重建若停在"元数据已提交、rename 未完成"之间，在这里收口。
 *   · 临时文件还在 ⇒ rename 还没做，补做；
 *   · 临时文件不在 ⇒ rename 已完成（rename 是原子的）；但若活文件大小与记录的字节数不符
 *     （临时文件被外部清掉的情况），元数据指向的向量不可信 ⇒ 清空 anchor_version，
 *     下次嵌入器可用时由 _ensureAnchors 全量重建。
 * 只读连接不做任何事。 */
export function reconcileAnchorStore(db, sidecarPath) {
  if (isReadOnly(db)) return { state: 'read-only' }
  if (metaGet(db, 'sidecar_epoch_state') !== 'pending') return { state: 'clean' }
  const epoch = metaGet(db, 'sidecar_epoch') || ''
  const bytes = Number(metaGet(db, 'sidecar_bytes'))
  const tmp = epoch ? tempPath(sidecarPath, epoch) : ''
  let action
  if (tmp && fs.existsSync(tmp)) {
    fs.renameSync(tmp, sidecarPath)
    fsyncDir(sidecarPath)
    action = 'renamed'
  } else {
    const size = fs.existsSync(sidecarPath) ? fs.statSync(sidecarPath).size : -1
    if (size !== bytes) {
      withTxn(db, () => metaSet(db, 'anchor_version', ''))
      action = 'invalidated'
    } else action = 'already-swapped'
  }
  withTxn(db, () => metaSet(db, 'sidecar_epoch_state', 'done'))
  return { state: 'recovered', action }
}

/**
 * 一次性迁移：把 span_anchor 的嵌入 BLOB 全部搬进 sidecar，主库只留 (span_key, seq, off, len)。
 * 幂等可续跑：只处理 off IS NULL 且 embedding 非空的行；meta anchor_sidecar=1 且无欠账时是空操作。
 * Phase 0 #1/#7：元数据写入在一个 withTxn 里；sidecar 字节在 COMMIT 之前 fsync。
 * @returns {{migrated:number, bytes:number, sidecar:string, alreadyDone:boolean}}
 */
export function migrateAnchorsToSidecar(db, sidecarPath) {
  // 列迁移：span_anchor 加 off / len（CREATE TABLE IF NOT EXISTS 不会给老表加列）
  const cols = db.prepare('PRAGMA table_info(span_anchor)').all().map((c) => c.name)
  if (!cols.includes('off')) db.exec('ALTER TABLE span_anchor ADD COLUMN off INTEGER')
  if (!cols.includes('len')) db.exec('ALTER TABLE span_anchor ADD COLUMN len INTEGER')
  const done = db.prepare("SELECT value FROM meta WHERE key='anchor_sidecar'").get()?.value === '1'
  const pending = db.prepare('SELECT COUNT(*) c FROM span_anchor WHERE off IS NULL AND length(embedding)>0').get().c
  if (done && pending === 0) return { migrated: 0, bytes: 0, sidecar: sidecarPath, alreadyDone: true }
  const rows = db.prepare('SELECT span_key, seq, embedding FROM span_anchor WHERE off IS NULL AND length(embedding)>0 ORDER BY span_key, seq').all()
  let bytes = 0
  const upd = db.prepare('UPDATE span_anchor SET off=?, len=?, embedding=X\'\' WHERE span_key=? AND seq=?')
  withTxn(db, () => {
    for (const r of rows) {
      const blob = r.embedding
      const { off, len } = appendAnchorBlob(sidecarPath, blob)
      upd.run(off, len, r.span_key, r.seq)
      bytes += len
    }
    flushAnchorStore(sidecarPath)   // 字节先于元数据落盘
  })
  db.prepare("INSERT INTO meta(key,value) VALUES('anchor_sidecar','1') ON CONFLICT(key) DO UPDATE SET value=excluded.value").run()
  return { migrated: rows.length, bytes, sidecar: sidecarPath, alreadyDone: false }
}

/**
 * 读锚点行（池构建 / 二值签名用）：返回 [{span_key, seq, vec}]，按 (span_key, seq) 序——
 * 与旧的 `SELECT span_key, seq, embedding ... ORDER BY span_key, seq` 逐行同序。
 * off/len 已记录的行走 sidecar；旧格式行（off 空且 embedding 非空）回退 decodeBlob。
 * @param {string[]} keys 限定 span_key 集合（增量对账用）；缺省读全表
 */
export function loadAnchorRows(db, sidecarPath, keys = null) {
  let rows
  if (keys && keys.length) {
    rows = db.prepare(`SELECT span_key, seq, off, len, embedding FROM span_anchor
      WHERE span_key IN (${keys.map(() => '?').join(',')}) ORDER BY span_key, seq`).all(...keys)
  } else {
    rows = db.prepare('SELECT span_key, seq, off, len, embedding FROM span_anchor ORDER BY span_key, seq').all()
  }
  const needSidecar = rows.some((r) => r.len > 0)
  let buf = null
  if (needSidecar) {
    // ⚠ 库被单独复制（sidecar 没跟上）时读不到文件：降级为 E 视图空（vec=null 被跳过），
    //    不抛错——主库元数据仍在，检索管线其余通道照常。见 README「sidecar 必须随库一起走」。
    buf = fs.existsSync(sidecarPath) ? fs.readFileSync(sidecarPath) : null
  }
  const out = []
  for (const r of rows) {
    let vec = null
    if (r.len > 0) {
      if (buf && r.off >= 0 && r.off + r.len <= buf.length) {
        const sl = buf.subarray(r.off, r.off + r.len)
        // 与 decodeBlob 同纪律：只认 float32 且维度 = DIM
        vec = (sl.length === DIM * 4) ? new Float32Array(sl.buffer, sl.byteOffset, DIM) : null
      }
    } else {
      vec = decodeBlob(r.embedding)
    }
    out.push({ span_key: r.span_key, seq: r.seq, vec })
  }
  return out
}
