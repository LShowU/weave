// storage/snapshot.js —— immutable read snapshots and the read-your-writes intent overlay.
//
// A Snapshot is what the main thread reads from: rows exported by the storage worker at one
// committed sequence number `seq`, plus an IntentOverlay for writes that have been submitted
// (or just committed) but are not yet reflected in the snapshot the caller holds. A reader
// combines the two: `overlay.get(key, snapshot.seq)` yields a value only when it was produced
// by a transaction numbered higher than the snapshot. When a newer snapshot is adopted,
// `overlay.resolveUpTo(snapshot.seq)` forgets every intent the snapshot now contains.

export class Snapshot {
  /**
   * @param {number} seq   the store's storage_seq at which `tables` was exported
   * @param {Record<string, object[]>} tables  query name -> rows
   */
  constructor(seq, tables = {}) {
    this.seq = seq
    this.tables = tables
  }

  rows(name) {
    return this.tables[name] || []
  }
}

export class IntentOverlay {
  constructor() {
    /** @type {Map<string, {value: any, seq: number}>} */
    this.entries = new Map()
  }

  /** Record that a transaction numbered `seq` intends `key` to have `value`. Older writes never win. */
  set(key, value, seq) {
    const cur = this.entries.get(key)
    if (!cur || seq >= cur.seq) this.entries.set(key, { value, seq })
    return this
  }

  delete(key) {
    this.entries.delete(key)
    return this
  }

  /** The overlay value a reader holding a snapshot at `snapshotSeq` must use instead, if any. */
  get(key, snapshotSeq) {
    const e = this.entries.get(key)
    if (!e || e.seq <= snapshotSeq) return undefined
    return { value: e.value, seq: e.seq }
  }

  /** Drop every intent that a snapshot at `seq` already reflects. */
  resolveUpTo(seq) {
    for (const [key, e] of this.entries) {
      if (e.seq <= seq) this.entries.delete(key)
    }
    return this
  }

  get size() {
    return this.entries.size
  }
}
