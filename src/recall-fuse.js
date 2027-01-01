/**
 * 两臂融合：RRF（rank 融合），并对"记忆卡的 provenance 覆盖会话命中 seq"去重。
 * 纯函数，供单测使用；返回的每个字段都必须是 lossless JSON。
 */
const numOrNull = (v) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v))

export function fuseRecall(memoryHits = [], sessionHits = [], topK = 8) {
  const rows = []
  memoryHits.forEach((h, i) => rows.push({ ...h, arm: 'memory', rrf: 1 / (61 + i), rawScore: Number(h.score) }))
  sessionHits.forEach((h, i) => rows.push({ ...h, arm: 'sessions', rrf: 1 / (61 + i), rawScore: Number(h.score) }))

  // 两遍合并：记忆卡与会话命中 provenance 重叠时，只留一条并把两臂的 RRF 相加。
  const used = new Set()
  const merged = []
  for (const r of rows) {
    if (r.arm !== 'memory') continue
    let twin = null
    for (const s of rows) {
      if (s.arm !== 'sessions' || used.has(s)) continue
      if (!s.source?.sessionId || s.source.sessionId !== r.source?.sessionId) continue
      const seq = Number(s.source.seq)
      if (!Number.isFinite(seq)) continue
      const spans = Array.isArray(r.evidence) && r.evidence.length
        ? r.evidence
        : [[Number(r.source.seq), Number(r.source.endSeq ?? r.source.seq)]]
      const inside = spans.some(([a, b]) => Number.isFinite(Number(a)) && seq >= Number(a) && seq <= Number(b ?? a))
      if (inside) { twin = s; break }
    }
    if (twin) { used.add(twin); merged.push({ ...r, via: ['memory', 'sessions'], rrf: r.rrf + twin.rrf, hitSeq: Number(twin.source?.seq) }) }
    else merged.push({ ...r, via: ['memory'] })
  }
  for (const s of rows) if (s.arm === 'sessions' && !used.has(s)) merged.push({ ...s, via: ['sessions'] });

  merged.sort((a, b) => b.rrf - a.rrf)

  // 只按完全相同的正文去重；前缀相同但内容不同的卡是不同证据，必须保留。
  const seen = new Set()
  const out = []
  for (const r of merged) {
    const body = String(r.text ?? '').trim()
    const key = body ? `${body}|${r.source?.sessionId ?? ''}|${r.source?.seq ?? ''}|${r.id ?? ''}` : ''
    if (key && seen.has(key)) continue
    if (key) seen.add(key)
    out.push(r)
  }
  return out.slice(0, topK).map((r) => ({
    score: +r.rrf.toFixed(4),
    rawScore: Number.isFinite(r.rawScore) ? +r.rawScore.toFixed(4) : null,
    kind: r.kind ?? null,
    text: String(r.text ?? ''),
    id: numOrNull(r.id),
    cold: !!r.cold,
    confidence: r.confidence ?? null,
    eventType: r.eventType ?? null,
    eventTime: Number.isFinite(Number(r.eventTime)) ? Number(r.eventTime) : null,
    surface: r.surface ?? null,
    via: r.via,
    source: {
      sessionId: r.source?.sessionId ?? null,
      seq: numOrNull(r.source?.seq),
      endSeq: numOrNull(r.source?.endSeq),
      hitSeq: numOrNull(r.hitSeq),
    },
  }))
}



/** 把工具参数映射成官方 sessionQuery 的过滤/游标请求（纯函数，便于单测）。 */
export function buildSessionQuery(args = {}) {
  const num = (v) => (v === null || v === undefined || v === '' || !Number.isFinite(Number(v)) ? undefined : Number(v))
  const str = (v) => (typeof v === 'string' && v.trim() ? v.trim() : undefined)
  const sessionFilters = []
  const cwd = str(args.cwd)
  if (cwd) sessionFilters.push({ kind: 'cwd', values: [cwd] })
  const parent = str(args.parent_session_id)
  if (parent) sessionFilters.push({ kind: 'parent', values: [parent] })
  const cf = num(args.created_after); const ct = num(args.created_before)
  if (cf !== undefined || ct !== undefined) sessionFilters.push({ kind: 'created-at', ...(cf !== undefined ? { from: cf } : {}), ...(ct !== undefined ? { to: ct } : {}) })
  if (Array.isArray(args.availability)) {
    const values = args.availability.filter((v) => v === 'live' || v === 'persisted')
    if (values.length) sessionFilters.push({ kind: 'availability', values })
  }
  const eventFilters = []
  const since = num(args.since); const until = num(args.until)
  if (since !== undefined || until !== undefined) eventFilters.push({ kind: 'time', ...(since !== undefined ? { from: since } : {}), ...(until !== undefined ? { to: until } : {}) })
  if (Array.isArray(args.types) && args.types.length) eventFilters.push({ kind: 'type', values: args.types.map(String) })
  const cursor = str(args.cursor)
  const event = { ...(eventFilters.length ? { filters: eventFilters } : {}), ...(cursor ? { cursor } : {}) }
  const session = {
    ...(sessionFilters.length ? { sessionFilters } : {}),
    ...(eventFilters.length ? { eventFilters } : {}),
    ...(cursor ? { cursor } : {}),
  }
  return { event, session }
}

/** 光标按臂命名：memory 无分页；sessions 透传 provider 光标；空串是"从会话臂开头翻"。 */
export function encodeCursor(arm, inner) {
  if (arm !== 'sessions') return null
  return `sessions:${inner ?? ''}`
}

export function decodeCursor(cursor) {
  if (typeof cursor !== 'string' || !cursor.startsWith('sessions:')) return null
  const inner = cursor.slice('sessions:'.length)
  return { arm: 'sessions', inner: inner || undefined }
}
