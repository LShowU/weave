// write.js —— W 写路径：在线、同步、零 LLM。
// 只做三件事：① 水位推进增量读事件 ② turn span 切分落盘 ③ 规则级事实候选（pending，
// 等 Curator 确认）。任何失败都不允许阻断调用方主流程。
//
// ⚠ 事件来源是宿主无关的 SessionSource（接口见 src/host/adapter.js）：readEvents(sessionId, fromSeq, maxEvents)
// 返回**已解码**的事件 [{ seq, type, time, text?, isUser?, assistantText?, toolName?, isError? }]，
// 按宿主自己的存储格式解码是适配器的事 —— 本文件不知道任何宿主库的表结构。
//
// Phase 0（#1 #4）：spans / 候选 / 水位全部经 withTxn 落库；水位 UPSERT 与它的**最后一批**
// 数据在同一个事务里提交 —— 崩溃后水位不动、整卷重放，而重放是幂等的：spans 走 INSERT OR REPLACE，
// strength+0.25 的复现加权只在新证据行**真的插入**时生效（INSERT OR IGNORE 的 changes===1）。
import { terms, estTokens, clip, nowMs } from './db.js'
import { withTxn } from './txn.js'

/** v8.1：让出事件循环（在线写回分片用）。 */
const yieldEventLoop = () => new Promise((resolve) => setImmediate(resolve))

const MAX_EVENTS_DEFAULT = 20000
const BATCH = 200

/** 把 SessionSource 的返回值归一成 { maxSeq, events }（事件按 seq 升序）。 */
function normalizeRead(got, fromSeq) {
  const events = Array.isArray(got) ? got : got?.events || got?.list || []
  let maxSeq = Array.isArray(got) ? -Infinity : Number(got?.maxSeq ?? -Infinity)
  if (!Number.isFinite(maxSeq)) maxSeq = -Infinity
  for (const ev of events) if (Number(ev.seq) > maxSeq) maxSeq = Number(ev.seq)
  const sorted = [...events].sort((a, b) => Number(a.seq) - Number(b.seq))
  return { maxSeq: maxSeq > fromSeq ? maxSeq : fromSeq, events: sorted }
}

/**
 * 把一段事件切成 turn span：以真实用户消息为界，[s_i, s_{i+1})。
 * 口径：type='user/message' 且 isUser。其余来源（插件注入 / 技能目录 / 子代理回报 / 目标 / 协调者 …）
 * 是系统替用户说的话，混进来等于把"我说了什么"和"系统说了什么"混为一谈。
 * 纯函数（生成器）：同步与异步两条落库路径共用同一份切分逻辑，不再各抄一遍。
 * @param {Array<{seq:number,type:string,time:number,text?:string,isUser?:boolean,assistantText?:string,toolName?:string,isError?:boolean}>} events 按 seq 升序
 * @param {number} maxSeq 本窗口的最大事件 seq
 * @param {string} sessionId
 */
export function* splitTurns(events, maxSeq, sessionId) {
  const bounds = events.filter((it) => it.type === 'user/message' && it.isUser)
  let cursor = 0
  for (let i = 0; i < bounds.length; i++) {
    const start = bounds[i]
    const isLast = i + 1 >= bounds.length
    const end = isLast ? (maxSeq > start.seq ? maxSeq : start.seq) : bounds[i + 1].seq

    while (cursor < events.length && events[cursor].seq < start.seq) cursor++

    // 区间内的助手尾 / 工具 / 错误：单趟扫完，O(事件数)
    let assistantTail = ''
    const tools = new Set()
    let errors = 0
    for (let j = cursor; j < events.length && events[j].seq <= end; j++) {
      const it = events[j]
      if (it.seq === start.seq) continue
      if (it.type === 'assistant/message') {
        const t = it.assistantText || ''
        if (t) assistantTail = t // 正向扫完 = 区间内最后一条非空助手消息
      } else if (it.type === 'tool/call') {
        if (it.toolName) tools.add(it.toolName)
      } else if (it.type === 'tool/result') {
        if (it.isError) errors++
      }
    }

    const userHead = start.text || ''
    // 末尾 turn 仍可能在生长：end_seq 存自己的起点，表示"这段还没封口"（沿用 v2 口径）
    const endSeq = isLast ? start.seq : end
    const span = {
      session_id: sessionId,
      start_seq: start.seq,
      end_seq: endSeq,
      time: start.time,
      user_head: clip(userHead, 400),
      assistant_tail: clip(assistantTail, 400),
      tools: JSON.stringify([...tools].slice(0, 16)),
      errors,
      tokens: estTokens(userHead + assistantTail),
    }
    // ── 规则级事实候选（零 LLM；置信度 0.45，pending 等 Curator 裁决）──
    yield { span, candidates: heuristicFacts(userHead, start.time, sessionId, start.seq, endSeq) }
  }
}

function prepareWriters(db) {
  return {
    insSpan: db.prepare(`
      INSERT OR REPLACE INTO spans(session_id,start_seq,end_seq,time,user_head,assistant_tail,tools,errors,tokens)
      VALUES(?,?,?,?,?,?,?,?,?)
    `),
    insFact: db.prepare(`
      INSERT INTO facts(scope,subject,predicate,object,content,keywords,kind,confidence,strength,last_touch,op,event_time,ingest_time,status,session_id,start_seq,end_seq)
      VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    `),
    /* 全局归并（2026-09-27）：同一条 (predicate, object) 第二次出现时**不再新增卡片**，
     * 改为往 fact_evidence 追加一条证据，并对卡片做"复现加权"。
     * 旧版去重键含 event_time，于是同一条路径在 43 天里被记成 71 张独立卡、同一句禁令 83 张
     * （实测重复率 30.1%）—— 那些副本在召回里互相竞争通道权重，在统计上把"重复出现"这个
     * 本来是**重要性证据**的信号，错记成了"有 71 条独立事实"。
     * 归并后：卡片数 = 命题数（真实信息量），复现次数进 strength 与证据链（重要性）。
     * 这也让 fact_evidence 真正兑现铁律#4，而不是长期空表。 */
    qSame: db.prepare("SELECT id, strength, status FROM facts WHERE scope=? AND predicate=? AND object=? AND status<>'cold' LIMIT 1"),
    insEv: db.prepare('INSERT OR IGNORE INTO fact_evidence(fact_id,session_id,start_seq,end_seq,time) VALUES(?,?,?,?,?)'),
    touchCard: db.prepare('UPDATE facts SET strength=?, last_touch=?, session_id=?, start_seq=?, end_seq=? WHERE id=?'),
    upsertWm: db.prepare(`
      INSERT INTO watermark(session_id,projected_max_seq,updated_at) VALUES(?,?,?)
      ON CONFLICT(session_id) DO UPDATE SET projected_max_seq=excluded.projected_max_seq, updated_at=excluded.updated_at
    `),
  }
}

function writeSpans(w, spans) {
  for (const s of spans) {
    w.insSpan.run(s.session_id, s.start_seq, s.end_seq, s.time, s.user_head, s.assistant_tail, s.tools, s.errors, s.tokens)
  }
}

function writeCandidates(w, cands, counts) {
  for (const c of cands) {
    const same = w.qSame.get(c.scope, c.predicate, c.object)
    if (same) {
      const ch = w.insEv.run(same.id, c.session_id ?? null, c.start_seq ?? null, c.end_seq ?? null, c.event_time)
      // Phase 0 #4：复现即加权 —— 但只在新证据行**真的插入**时。崩溃后从旧水位重放同一批候选，
      // 证据行已存在（changes=0）⇒ 不再加权，strength 与首次投影逐字节相同（原先重放一次就多 0.25）。
      if (Number(ch?.changes) === 1) {
        // 强度随复现次数缓增并封顶，避免"说过 83 次"压过真正独特的事实。
        const bumped = Math.min(3.0, Number(same.strength || 1) + 0.25)
        w.touchCard.run(bumped, nowMs(), c.session_id ?? null, c.start_seq ?? null, c.end_seq ?? null, same.id)
      }
      counts.merged++
      continue
    }
    const r = w.insFact.run(c.scope, c.subject, c.predicate, c.object, c.content, c.keywords, c.kind, c.confidence,
      1.0, nowMs(), 'ADD', c.event_time, nowMs(), 'pending', c.session_id ?? null, c.start_seq ?? null, c.end_seq ?? null)
    w.insEv.run(Number(r.lastInsertRowid), c.session_id ?? null, c.start_seq ?? null, c.end_seq ?? null, c.event_time)
    counts.inserted++
  }
}

const report = (spans, counts, fromSeq, toSeq) => ({ spans, candidates: counts.inserted + counts.merged, inserted: counts.inserted, merged: counts.merged, fromSeq, toSeq })

/**
 * 从真源增量投影一个会话（同步版，CLI / 测试用）：返回 {spans, candidates, inserted, merged, fromSeq, toSeq}
 * Phase 0 #4：全部写入 + 水位在**一个事务**里。SessionSource.readEvents 若返回 Promise，请用 projectSessionAsync。
 */
export function projectSession(db, sessionSource, sessionId, { maxEvents = MAX_EVENTS_DEFAULT } = {}) {
  const wmRow = db.prepare('SELECT projected_max_seq FROM watermark WHERE session_id=?').get(sessionId)
  const fromSeq = wmRow ? wmRow.projected_max_seq : -1
  const got = sessionSource.readEvents(sessionId, fromSeq, maxEvents)
  if (got && typeof got.then === 'function') {
    throw new Error('projectSession(): SessionSource.readEvents returned a Promise; use projectSessionAsync() for asynchronous sources')
  }
  const { maxSeq, events } = normalizeRead(got, fromSeq)
  const turns = [...splitTurns(events, maxSeq, sessionId)]
  const w = prepareWriters(db)
  const counts = { inserted: 0, merged: 0 }
  const toSeq = maxSeq > fromSeq ? maxSeq : fromSeq
  withTxn(db, () => {
    writeSpans(w, turns.map((t) => t.span))
    for (const t of turns) writeCandidates(w, t.candidates, counts)
    w.upsertWm.run(sessionId, toSeq, nowMs())
  })
  return report(turns.length, counts, fromSeq, toSeq)
}

/**
 * v8.1：异步分片版 projectSession —— 仅在线写回（scheduleWrite）与 ingest 使用。
 * 逻辑与 projectSession 完全一致，但在 turn 切分循环中分批让出事件循环，
 * 避免写回大会话时主线程长冻结（前端卡顿根治的一部分）。
 * Phase 0 #4：落库按批（每批一个 withTxn，批间让出 + 分段 PASSIVE checkpoint），
 * **水位与最后一批同一个事务**——中途崩溃 ⇒ 水位不动 ⇒ 下次整卷重放（幂等）。
 */
export async function projectSessionAsync(db, sessionSource, sessionId, { maxEvents = MAX_EVENTS_DEFAULT } = {}) {
  const wmRow = db.prepare('SELECT projected_max_seq FROM watermark WHERE session_id=?').get(sessionId)
  const fromSeq = wmRow ? wmRow.projected_max_seq : -1
  let got = sessionSource.readEvents(sessionId, fromSeq, maxEvents)
  if (got && typeof got.then === 'function') got = await got
  const { maxSeq, events } = normalizeRead(got, fromSeq)
  const spans = []
  const candidates = []
  let turns = 0
  // v8.1：每 50 个 turn 让出一次，避免 O(事件数) 切分同步长阻塞
  for (const t of splitTurns(events, maxSeq, sessionId)) {
    spans.push(t.span)
    for (const c of t.candidates) candidates.push(c)
    if (++turns % 50 === 0) await yieldEventLoop()
  }

  // 落库（与同步版同语义；批事务 + 批间让出 + 分段 PASSIVE checkpoint，
  //  避免隐式事务把 WAL 推到自动 checkpoint 阈值造成 ~500ms 尖峰）
  const w = prepareWriters(db)
  const checkpoint = () => { try { db.exec('PRAGMA wal_checkpoint(PASSIVE)') } catch { /* 失败不阻断 */ } }
  checkpoint() // 落库前压回已有 WAL，让后续写入从低位开始
  const batches = []
  for (let i = 0; i < spans.length; i += BATCH) batches.push({ spans: spans.slice(i, i + BATCH), cands: [] })
  for (let i = 0; i < candidates.length; i += BATCH) batches.push({ spans: [], cands: candidates.slice(i, i + BATCH) })
  if (!batches.length) batches.push({ spans: [], cands: [] })   // 没有新内容也要推水位（空会话 / 已投过）
  const counts = { inserted: 0, merged: 0 }
  const toSeq = maxSeq > fromSeq ? maxSeq : fromSeq
  for (let i = 0; i < batches.length; i++) {
    const b = batches[i]
    const isLast = i === batches.length - 1
    withTxn(db, () => {
      writeSpans(w, b.spans)
      writeCandidates(w, b.cands, counts)
      if (isLast) w.upsertWm.run(sessionId, toSeq, nowMs())
    })
    checkpoint()
    if (!isLast) await yieldEventLoop()
  }
  // v8.1：写回后把 WAL 压回主库，保持低位（与 curator 轮同一策略）
  checkpoint()

  return report(spans.length, counts, fromSeq, toSeq)
}
/**
 * 片段判据：正则按固定字符窗抓取，按构造就会产生语法残片（"预生成的""不了""于求职的"）。
 * 这里用一条可测的代理规则把它们挡掉：汉语里"能独立成句"的最简信号是**不以虚词/语气词
 * 起首或收尾**。长度豁免是必要的——实测"只描述"应该会怎样""（11 字，起首的「只」是虚词）
 * 恰恰是好卡，硬砍会误伤。
 * 判据来自对 2556 条旧候选的逐条判读，不是拍脑袋定的阈值。
 */
const EDGE_JUNK = /^[的了着过们呢吗吧啊呀儿嘛哦噢喔嗯呗咧喽罢了]|[的了着过们呢吗吧啊呀儿嘛哦噢喔嗯呗咧喽]$/
const isProposition = (o) => o.length >= 3 && !(EDGE_JUNK.test(o) && o.length < 8)

/**
 * 规则级抽取器：中文口语/工程语境的 8 类模式。LLM 版替换点在 Curator，不在 W。
 *
 * ⚠ 2026-09-27 在真实语料（6194 span / 6188 条真用户消息）上重写。旧版的两个缺陷都不是
 * "阈值没调好"，是**模式本身选错了**：
 *
 * ① `uses` 的触发词里有一个光杆「用」。中文里它出现在"费用/作用/调用/信用"等无数词中间，
 *    正则不做词边界判断，于是「费用 预生成的」也产出一条 uses 卡。实测旧版 uses 有 1040 条
 *    （占全部候选 41%），随机抽样几乎全是"预生成的/验证层的/上等多个方面/不了7B"这种碎片。
 *    → 删掉光杆「用」，只留有明确"切换"语义的动词。
 *
 * ② `avoids` 的「别」会命中"区别/个别/别人"，`mentions` 的路径去重键含 event_time，
 *    于是同一条路径在 43 天里被记成 71 张独立卡、同一句禁令被记成 83 张。
 *    → 触发词加词边界；重复不再新增卡片，而是**并进同一张卡的证据链**（fact_evidence）。
 *
 * 判断"这条抽取值不值得留"的口径不是长度阈值，是**它能否独立成句**：谓语宾语残缺、
 * 以助词开头结尾的片段一律丢弃（它们是切碎的噪声，不是命题）。
 */
export function heuristicFacts(text, eventTime, sessionId, startSeq, endSeq) {
  const out = []
  const add = (predicate, object, content, kind, confidence) => {
    object = String(object || '').replace(/[。；;，,、\s]+$/g, '').trim()
    if (!object || object.length < 2) return
    const source = String(text || '').trim()
    if (!source || /^(?:继续|试试|再试试|你好|嗨|做|好的|好吧|嗯|哦|结束(?:了吗|没)?|谢谢)[。！!？?。\s]*$/u.test(source)) return
    if (/^(?:用户|助手|系统|你在执行任务图|验收标准|回报格式|节点[:：]|要求[:：]|低信息|模板)/u.test(source)) return
    // Do not distill quoted instructions, pasted task templates, or messages that
    // address the agent rather than state a durable user fact.
    if (/^[“"「『【].*[”"」』】]$/s.test(source)) return
    if (/(?:验收标准|节点[:：]|只读代码审计员|严禁创建|不要顺手改|输出格式|系统注入|非用户发言)/u.test(source)) return
    // Command-like prose and interrogative fragments are not durable propositions.
    if (/(?:请你|你去|你能|能不能|帮我|检查|分析|提供方案|执行|运行|读取|修改|删除|创建)/u.test(source) && !/(?:我喜欢|我偏好|我习惯|以后|一律|禁止|不要|避免|我不要)/u.test(source)) return
    // 命题性判据：去掉包裹引号后，片段不能以虚词/标点起头，也不能以虚词收尾。
    if (!isProposition(object)) return
    // One-off environment observations and paths remain session-scoped.
    const scope = kind === 'preference' || kind === 'policy' ? 'user' : `session:${sessionId}`
    out.push({
      scope, subject: 'user', predicate, object, content,
      keywords: [...terms(content)].slice(0, 24).join(' '),
      kind, confidence, event_time: eventTime,
      session_id: sessionId, start_seq: startSeq, end_seq: endSeq,
    })
  }

  // ① 偏好
  for (const m of text.matchAll(/(?:我|本人)?(?:喜欢|偏好|倾向|习惯)([^。；;！!？?，,、\n]{2,24})/g)) {
    add('prefers', m[1], '用户偏好：' + m[1].trim(), 'preference', 0.5)
  }
  // ② 排斥（触发词加 CJK 词边界：挡住"区别/个别/别人"里的「别」）
  for (const m of text.matchAll(/(?:不喜欢|讨厌|(?<![一-鿿])别|不要|禁止|避免)([^。；;！!？?，,、\n]{2,24})/g)) {
    add('avoids', m[1], '用户排斥/禁止：' + m[1].trim(), 'policy', 0.5)
  }
  // ③ 身份
  for (const m of text.matchAll(/我是([^。；;，,\n]{2,16})/g)) {
    add('is', m[1], '用户身份：' + m[1].trim(), 'preference', 0.5)
  }
  // ④ 长期指令
  for (const m of text.matchAll(/以后(?:都|要|记得|一律|统一)?([^。；;！!？?，,、\n]{2,28})/g)) {
    add('policy', m[1], '长期约定：以后' + m[1].trim(), 'policy', 0.6)
  }
  // ⑤ 工具/技术栈使用 —— 删掉光杆「用」。剩下的动词都自带"切换"语义，不会命中"费用/作用"。
  for (const m of text.matchAll(/(?:使用|改用|换成|迁移到|升级到|采用|切到)\s*([A-Za-z0-9_\-.+\u4e00-\u9fff]{2,24})/g)) {
    add('uses', m[1], '使用/切换到：' + m[1].trim(), 'environment', 0.45)
  }
  // ⑥ API/环境硬约束（如 "max_tokens must be an integer between 1 and 65536"）
  for (const m of text.matchAll(/(max[_-]?tokens[^。\n]{0,50})/gi)) {
    add('constraint', clip(m[1].trim(), 60), '环境约束：' + clip(m[1].trim(), 60), 'environment', 0.65)
  }
  // ⑦ 瓶颈/故障现场
  for (const m of text.matchAll(/([^。；;，,\n]{0,18}(?:瓶颈|阻塞点|损坏|超时|崩溃)[^。；;，,\n]{0,30})/g)) {
    add('issue', clip(m[1].trim(), 60), '故障/瓶颈记录：' + clip(m[1].trim(), 60), 'environment', 0.45)
  }
  // ⑧ 项目/路径实体（供图通道）
  for (const m of text.matchAll(/([A-Za-z]:\\[\w\-. \\]{3,48}|E盘[\w\-\/]{2,30})/g)) {
    const p = m[1].trim()
    add('mentions', p, '涉及路径：' + p, 'project', 0.4)
  }
  return out
}
