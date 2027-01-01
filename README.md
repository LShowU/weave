# Weave

A **zero-LLM memory engine for AI agents**. Session transcripts go in; significance-tested
memory notes come out. Nothing in the write path or the read path calls a generative model:
all of the "intelligence" is inspectable — lexical statistics, local embeddings (or a
dependency-free hash fallback), a rule-based curator and online null-distribution
calibration.

- **Write side** (`ingest` → `curate`): turns a session transcript into spans, extracts
  candidate facts with rules, and a "curator" promotes what is worth keeping: verbatim
  quotes, preferences, standing policies, environment facts, project notes, issues.
- **Read side** (`recall`): four channels of evidence — lexical (SQLite FTS5 / BM25),
  content vectors, verbatim event anchors and a co-occurrence graph — fused in a calibrated
  z-space, gated by an online null distribution, and allowed to say **"nothing worth
  injecting"** instead of guessing.
- **Storage**: one SQLite file through Node's built-in `node:sqlite` (no native build step,
  no server), with a single-writer lock, read-only openings, and every multi-statement
  write going through one transaction primitive.

About 9,100 lines of source in 22 modules, 161 tests, no build step, Node ≥ 22.13.

## Quick start

```console
$ node bin/weave.mjs demo
weave demo — 20 sessions → 311 spans → 56 active cards (hash embeddings, offline, 756 ms)
  embed=hash degraded=false  pending=0 cold=11 nodes=4 edges=3 anchors=266

  query                      want        abstain  hits ms   first injected card
  我习惯用哪个包管理器？     preference  no       5    3    原话：「我习惯用 pnpm 管理依赖，别再用 npm 了。」
  提交前要跑什么？           policy      no       6    1    长期约定：以后提交前都跑 npm test
  aurora 的迁移脚本放在哪里… path        no       5    1    原话：「aurora 的迁移脚本放在 D:\work\aurora\migrate.sql，每次改表结构都要更新它。」
  权限错误 EACCES 该怎么处…  issue       no       5    2    原话：「部署脚本报权限错误 EACCES，检查一下 CI 的 umask 设置。」
  网球发球应该怎么练？       abstain     yes      5    0    (none)

  5/5 queries behaved as designed (1/1 out-of-domain abstained)
```

`demo` builds a throwaway store from the 20 synthetic sessions committed under
`test/fixtures/sessions/`, runs the curator, and asks five questions: four are in-domain and
one is out of domain and must be abstained on. It runs fully offline with the hash embedder,
so it needs no model weights and no network. No `npm install` is required.

Run the tests with `node --test "test/*.test.mjs"` (or `npm test`) and the syntax check with
`node bin/typecheck.mjs` — see [Development](#development).

## How it works

```
                      ┌────────────────────────── one SQLite store (node:sqlite) ─────────────────────────┐
 sessions ──ingest──► │ spans ──► fact candidates ──curate──► facts (cards) ──► FTS5 · vectors · anchors · graph │
 (JSONL or host)      │                                       │                                          │
                      └───────────────────────────────────────┼──────────────────────────────────────────┘
 query ──recall──► embed query ─ handful of bounded SQL reads ┘
                      ├─ A  lexical      BM25 over FTS5 (two-pass Okapi, BM25+ IDF)
                      ├─ S  content      query vector × card vectors (cosine)
                      ├─ E  verbatim     query vector × event-anchor vectors (what was actually said)
                      └─ C  graph        co-occurrence diffusion from top hits, ≤ 2 hops
                      → per-channel z-scores against an online null (random-card sample for this query)
                      → Bonferroni-style significance gate → fuse → abstain or build the injection
```

### Write path

1. **Ingest** (`ingest`, `ingestSession`, or the `agent/turn-stopping` hook) reads decoded
   events from a `SessionSource` — by default a directory of `<sessionId>.jsonl` files —
   advances a per-session watermark, splits the new events into spans, and writes rule-based
   fact candidates. Idempotent: replaying a span does not double-count its strength.
2. **Curate** runs rule-based jobs in dependency order:
   `triage → anchors → verbatim → finalize → decay → reinforce → graph → dedup → bias → probe`
   (plus `skills` and `steward` when asked for). Jobs are budgeted, resumable and re-entrant;
   the read path never waits for them.
   - `verbatim` materialises "what the user actually said" cards;
   - `anchors` stores multi-scale event anchor vectors (in a sidecar file);
   - `finalize` promotes candidates that clear the significance bar, links evidence;
   - `graph` writes subject–predicate co-occurrence edges; `dedup` merges near-duplicates;
   - `bias` / `probe` calibrate per-channel bias and the empirical significance ceiling.
3. Curator jobs never call a generative model and never run embeddings inside a transaction:
   vectors are computed first (yielding freely), then a synchronous transaction applies all
   writes at once.

### Read path

`recall(query)` is linearisable-ish by construction: it reads one consistent SQLite snapshot
and performs only bounded queries. For each channel it computes a raw score, converts it to
a **z-score against a null distribution sampled on the spot** (a random card sample for this
query, this corpus, this model), and only evidence that clears the significance gate is
eligible for injection. Because the threshold is derived from a false-injection target rather
than a hand-tuned constant, it scales with corpus size; when nothing clears the gate, the
result is `abstain: true` and the injection is empty (see the tennis question above).

`recallTool(args)` is the tool-shaped front end: memory search, session-transcript search,
cursor-paged results, and bounded direct reads (`recent`, `event`, `trace`, `lineage`), with
each arm failing independently into a `degraded` list.

### Embeddings: model, hash, or degraded

Two embedders share one interface and one vector width (`DIM`):

- **hash** (default, zero dependencies): deterministic signed-hashing bag-of-words. Purely
  lexical, fully offline; the demo uses it.
- **model**: `bge-m3` (1024-d) through the optional `@huggingface/transformers` package.
  Inference runs in a worker thread with transferable `Float32Array`s and an idle unload.
  Weights are only read from the model cache directory; downloading them is opt-in
  (`allowDownload: true` / `--download`), with a configurable mirror.

The store records which embedder produced its vectors (`embed_version`). If the model is
unavailable while the store holds model vectors, Weave does **not** re-embed with hash
vectors: `init()` sets `degraded`, keeps every vector and the anchor sidecar untouched, runs
the lexical channels only, and skips jobs that would write new vectors. The same rule makes
a read-only open of a store with a different embedder safe: opens read-only, zero DDL, the
vector channels abstain, nothing is written.

## CLI

```console
node bin/weave.mjs <command> [options]
```

| Command | What it does |
|---|---|
| `demo [--json]` | build a memory from the bundled synthetic sessions, curate, answer 5 queries |
| `ingest --dir <sessions> --db <path> [--since-days N] [--limit N] [--max-events N] [--rebuild] [--budget-ms N]` | project `<sessionId>.jsonl` transcripts into the store |
| `curate --db <path> [--jobs a,b,..] [--budget-ms N] [--force]` | run maintenance jobs (default: all but `skills`, `steward`) |
| `recall --db <path> "<query>" [--top-k N] [--include-cold] [--json]` | query the store (read-only) |
| `stats --db <path> [--json]` | counts and health (read-only) |
| `dedup --db <path> [--apply]` | near-duplicate report (dry-run by default); `--apply` merges |

Common options: `--db <path>` (default `$WEAVE_HOME/memory.sqlite`, `~/.weave/memory.sqlite`),
`--read-only`, `--allow-live-write`, `--model <id>`, `--models <dir>`, `--mirror <url>`,
`--download`, `--json`.

Safety defaults:

- `recall`, `stats` and `dedup` (without `--apply`) open the store **read-only**: no DDL, no
  migrations, no writes, no lock.
- Writers (`ingest`, `curate`, `dedup --apply`) refuse to touch the default ("live") store
  path unless `--allow-live-write` is given — pass `--db` to point at a scratch store.
- Every writer takes `<db>.lock` before opening; a second writer on the same store is
  refused with exit code 3, and a stale lock (dead owner) is taken over atomically.

Exit codes: `0` ok, `1` failure, `2` usage error, `3` refused (lock busy / read-only).

## Session format

`FileSessionSource` (and the `ingest --dir` CLI) reads one JSONL file per session,
`<sessionId>.jsonl`, events ascending by `seq`:

```jsonl
{"seq": 0, "ts": 1767604521290, "kind": "user", "text": "以后提交前都跑 npm test"}
{"seq": 1, "ts": 1767604589651, "kind": "assistant", "text": "好的，记住了。"}
{"seq": 2, "ts": 1767604677131, "kind": "tool", "call": "run_shell"}
{"seq": 3, "ts": 1767604757767, "kind": "tool", "result": "...", "isError": false}
```

Accepted aliases: `role` for `kind`, `time` for `ts`, `tool` for `call`, or an explicit
`type` (`user/message`, `assistant/message`, `tool/call`, `tool/result`). A `source` field on
a user line marks who spoke (`"user"` by default; anything else — `plugin`, `skill`,
`subagent` — is not treated as something the user said, so injected notes are never
re-ingested as user statements).

Any host can supply its own store instead: implement the `SessionSource` interface
(`listSessions`, `nextSeq`, `readEvents`, optional `search`) and pass it as
`adapter.sessionSource` — see `src/host/adapter.js` for the full `HostAdapter` typedef
(clock, logger, paths, hooks, tools, telemetry, injectNote, env).

## Library use

```js
import { createMemory } from 'weave-memory' // = src/engine.js

const mem = createMemory({}, {
  db: '/tmp/notes/memory.sqlite',
  sessions: '/tmp/notes/sessions',   // a directory of <sessionId>.jsonl files
})
await mem.init()
await mem.ingest({ sinceDays: 3650, limit: 1000 })
await mem.curate({ budgetMs: 60000 })
const r = await mem.recall('提交前要跑什么？', { topK: 5 })
console.log(r.abstain, r.injection)
console.log(await mem.stats())
await mem.close()
```

`createMemory(adapter, config)` returns a `MemorySystem` (the default export is the same
function). Everything is Promise-based; there is no module-level state shared between
instances.

| Method | Purpose |
|---|---|
| `await init()` | open/upgrade the store, settle the embedder and anchors; returns the embed mode |
| `await ingest({ sinceDays, limit, maxEvents, rebuild, budgetMs })` | project sessions into spans + candidates |
| `await ingestSession(sessionId)` | project one session (called by the turn-stopping hook) |
| `await curate({ jobs, budgetMs, force })` | run curator jobs; returns per-job results |
| `await recall(query, { topK, includeCold })` | retrieve and maybe build an injection |
| `await recallTool(args)` | tool-shaped recall: memory + session arms, filters, paging, direct reads |
| `await stats()` | counts, FTS health, embed mode, degraded flag, top facts |
| `await dedupFacts({ dryRun })` | report or apply near-duplicate merges |
| `start()` / `stop()` | attach/detach the online half: hooks, write-back timer, idle maintenance |
| `toolDefinition()` | `{ name, description, parameters, execute }` for `adapter.tools.register` |
| `await close()` | stop timers, close SQLite, release the writer lock |

Useful config keys (full schema in `CONFIG_SCHEMA`, validated with a small JSON-Schema
subset; unknown keys pass through): `db`, `sidecar`, `readOnly`, `sessions`, `model`,
`models`, `embedMirror`, `allowDownload`, `embedTimeoutMs`, `lock`, `lockStaleMs`,
`storageWorker`,
`autoRecall`, `autoWriteMs`, `autoCurate`, `curateIdleMs`, `curateBudgetMs`,
`curateDeepIdleMs`, `curateDeepBudgetMs`, `ingestSinceDays`, `ingestLimit`,
`ingestBudgetMs`, `maxRecallStep`, `sessionBudget`.

### Online mode (hooks)

If `adapter.hooks` is provided, `mem.start()` wires Weave into a live agent loop:

- `onPreStep(fn)` — before a model step, calls `recall` and **appends** the injected note to
  the messages (the existing prefix stays byte-identical so prompt caches still hit). The
  note is a `user` message with a non-user `source`, so it is never mistaken for something
  the user said; a card is injected at most once per session, at most once per turn.
- `onTurnStopping(fn)` / `onRequestError(fn)` — schedule a write-back of the finished
  session (debounced by `autoWriteMs`), so the next turn can already recall it.
- Idle maintenance runs `curate` rounds when the host has been quiet for `curateIdleMs`
  (light jobs) or `curateDeepIdleMs` (heavy jobs), each within its own time budget.

Without `adapter.hooks` the engine is a plain library: you call `ingest` / `curate` /
`recall` yourself.

## Durability and the single-writer model

The store is one SQLite database (WAL, `synchronous=NORMAL`, `busy_timeout=5000`) plus a
sidecar file for anchor vectors. The concurrency story is deliberately small and explicit:

- **One writer per store path.** A writer acquires `<db>.lock` before opening the database
  (`fs.openSync(path, 'wx')` — create-or-fail, never check-then-write). A lock whose owner
  is alive is never preempted, however old its heartbeat; a stale lock (dead pid on this
  host, or another host past the heartbeat window) is taken over by writing a temp file and
  `rename`-ing over the lock, then re-reading the winner's token. Readers never lock.
- **One way to write.** Every multi-statement write runs inside `withTxn(db, fn)`: `fn` is
  synchronous, `COMMIT` happens only after `fn` returns a non-thenable value, `ROLLBACK` on
  any throw, read-only connections refuse before touching SQLite. If `fn` returns a promise
  by accident, the transaction is rolled back and the stray continuation is quarantined in a
  transaction that is rolled back when it settles — the error is loud, and nothing it writes
  can commit. There is no `await` inside any transaction body in the codebase.
- **Watermark inside the transaction.** Projecting a session writes spans, candidates and
  the new watermark in the same commit (final batch). A crash rolls back to the old
  watermark and the replay is idempotent.
- **Sidecar swaps are atomic.** Anchor vectors are appended to a file and `fsync`ed before
  the metadata transaction that references them commits; a rebuild writes a temp sidecar and
  swaps it in after commit. A torn tail is truncated on open; offsets beyond the end are
  never recorded.
- **Read-only openings** (`{ readOnly: true }`) run zero DDL and zero migrations, and every
  write entry point throws `EWEAVE_READONLY` before SQLite would.

## Development

```console
$ node bin/typecheck.mjs                 # node --check on every source file + package.json
$ node --test "test/*.test.mjs"          # 161 tests, ~9 s
$ node bin/weave.mjs demo                # offline end-to-end demo
$ node test/fixtures/gen-sessions.mjs --check   # fixtures are reproducible from a seed
```

| Test file | Covers |
|---|---|
| `engine.test.mjs` | public API shape, config defaults/validation, read-only openings, path resolution |
| `txn.test.mjs`, `curator-txn.test.mjs`, `watermark.test.mjs` | `withTxn` rules, async-in-transaction quarantine, no awaits inside transactions, crash replay |
| `readonly.test.mjs`, `model-failure.test.mjs`, `sidecar.test.mjs` | read-only store, degraded embedding model never poisons vectors, atomic sidecar rebuild |
| `lock.test.mjs` | single-writer lock: `wx` acquire, busy owner, stale takeover, release on exit |
| `hooks.test.mjs`, `tool.test.mjs`, `recall-modes.test.mjs`, `recall-fuse.test.mjs` | online hooks, injection appended not prepended, `memory_recall` tool, direct modes, cursor paging |
| `cli.test.mjs` | CLI commands, refusal of live-store writes, exit codes |
| `file-session-source.test.mjs`, `fixtures.test.mjs` | JSONL session adapter, deterministic fixture regeneration |
| `bias-fast.test.mjs`, `embed.test.mjs`, `json-schema.test.mjs`, `store.test.mjs`, `writer-precision.test.mjs` | wasm dot kernel, embedder lifecycle, schema validator, store health, rule precision |
| `storage-worker.test.mjs` | the single-owner storage worker: tx atomicity and seq, read-only query connection, FIFO queue, snapshot export with transferred buffers, intent overlay, checkpoint, lock, dead-worker rejection, main-thread responsiveness |
| `storage-worker-engine.test.mjs` | `storageWorker: true` on the engine: opt-in default, init / ingest / curate running in the worker, `stats()` on the worker's read connection, and a heavy curator round that leaves main-thread timers ticking (with the in-process control case) |

Project layout: `src/engine.js` (facade), `src/db.js` (schema, opening, BM25 helpers),
`src/write.js` (ingest), `src/curator.js` (maintenance jobs), `src/recall.js` + `src/recall-fuse.js`
(read path), `src/steward.js` / `src/dedup.js` / `src/bias-fast.js` / `src/anchor-store.js`
(supporting state), `src/embed.js` + `src/embed-worker.js` (embedding), `src/txn.js` +
`src/lock.js` (locking and transactions), `src/host/` (host adapter, JSONL session source,
optional plugin shim), `src/storage/` (the storage-worker foundation described below),
`src/json-schema.js`, `bin/weave.mjs` (CLI).

### Storage worker (Phase 2 foundation)

`src/storage/` is the first half of the "single-owner storage worker" refactor and can be used
on its own today:

```
src/storage/protocol.js   message vocabulary + error codes (shared by both threads)
src/storage/worker.js     runs in a worker thread; owns the only DatabaseSync handles:
                          `db` (rw) and `roDb` (read-only, used by query/export)
src/storage/client.js     main-thread proxy: FIFO write queue, snapshots, lock, failure model
src/storage/snapshot.js   immutable Snapshot(seq, tables) + IntentOverlay (read-your-writes)
src/storage/jobs.js       the maintenance jobs the worker runs: an engine instance of its own on
                          this thread (init = re-embed + anchor rebuild, curate, ingest, stats)
```

- `StorageClient.open({ path, readOnly, lock })` takes `<db>.lock` (unless read-only) and
  spawns the worker, which opens the store through the same `openMemoryDb` (schema and
  migrations) the engine uses.
- `client.query(sql, params)` runs on the read-only connection, so SQLite itself refuses
  writes there; `client.tx(statements, { expectSeq })` is the only write path — one
  transaction, one `storage_seq` bump (persisted in `meta`), full rollback on error, stale
  writers rejected with `ESTALE`.
- `client.export({ name: { sql, params } })` pulls named queries as an immutable `Snapshot`
  at the worker's committed seq; BLOB columns arrive as transferred `Uint8Array` buffers.
  `client.atLeast(seq, queries)` returns a snapshot that includes everything up to `seq`, and
  `IntentOverlay` carries writes across the gap between a transaction and the next snapshot.
- `client.checkpoint(mode)` runs the WAL checkpoint in the worker. A dead worker rejects all
  pending and future requests with `EUNAVAILABLE`; `close()` releases the lock.
- `client.job(name, args)` runs one maintenance job (`init` / `curate` / `ingest` / `stats`) in
  the worker thread. The job builds an engine instance on that thread, opened with
  `lock: false` (the main engine already holds `<db>.lock`) and `storageWorker: false` (no
  recursion), and returns plain data; the engine's `curate()` / `ingest()` / `init()` call it
  when `config.storageWorker` is on.

The tests prove the property the refactor exists for: a slow query (2.5 M-row recursive CTE,
hundreds of ms) runs in the worker while main-thread timers keep firing, and the main thread
never imports `node:sqlite`. Since `storageWorker: true` the engine's heavy call sites —
`init()`'s bulk re-embed and anchor rebuild, `curate()`, `ingest()` — run in this worker
through the `job` op (`src/storage/jobs.js`), and `stats()` reads through the worker's
read-only connection. The recall path and the per-turn write path still use the engine's own
in-process connection; moving them over is the remaining Phase 2/3 work.

## Limitations and roadmap

- **The storage worker is opt-in, and covers maintenance, not every statement.** Set
  `storageWorker: true` and the heavy work leaves the calling thread: a full anchor rebuild, a
  bulk re-embed, a curator round and a large ingest run in the single-owner storage worker
  (`src/storage/`, described under Development), so the event loop keeps serving timers and
  requests while they run. The default (`storageWorker: false`) is the in-process path,
  unchanged. What is *not* migrated yet: `recall()` and the per-turn write path (trace,
  online write-back) still use the engine's own connection, because `node:sqlite` has no
  async API and those call sites are synchronous to their callers. In worker mode the worker
  therefore keeps a second connection to the same store, serialized with the main thread's by
  WAL and `busy_timeout` — one writer at a time, but not one connection. A worker-mode engine
  also needs a directory session source (`config.sessions`), because a host-supplied session
  source cannot cross a thread boundary; otherwise `ingest()` falls back to the in-process
  path with a warning. `engine.close()` in worker mode must be awaited (it joins the thread
  before releasing the lock).
- **Hash embeddings are lexical.** With the default embedder, the vector channels behave
  like fuzzy term matching; semantic recall needs the model. `bge-m3` weights are ~543 MB
  and the ONNX runtime comes from the optional `@huggingface/transformers` dependency.
- **One writer per store path**, enforced by the lock file. There is no multi-process
  writer mode.
- **Concurrency semantics across processes** are "single writer, readers see committed
  snapshots"; a reader opened while a writer holds the store may see the state before the
  writer's last commit.
- **No built-in encryption or authentication.** The store is a local file; protect it like
  any other local database.
- **Evaluation.** The repository ships synthetic, seeded session fixtures and the test
  suite; the larger retrieval benchmarks referenced by the design notes are not part of
  this tree. `weave demo` is a smoke test, not a quality claim.
- **Node version.** `node:sqlite` requires Node ≥ 22.13 (24 recommended). The API is still
  marked experimental by Node, so expect the `ExperimentalWarning` on stderr.

## License

MIT — see [LICENSE](LICENSE).
