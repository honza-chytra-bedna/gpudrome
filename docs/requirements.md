<!-- SPDX-License-Identifier: Apache-2.0 -->
# gpudrome — requirements

The binding design document; code comments cite its section numbers. Numbering
has gaps: sections about one installation's machines and plans are not published.
It is also ahead of the code: liveness self-heal, finetune jobs and lineage,
tenants and drain/restore, GC, and the manager's own `/metrics` are **not built**.
## 4. Functional requirements

### 4.1 Serving plane (engine seam)
- Manage N named **serving instances** (engine, model, args-profile, port,
  tenant); llama.cpp backend in v1; health + metrics + lifecycle uniform across
  engines. WhisperX is a managed service on the same lifecycle/health surface
  (it's just a non-LLM engine).
- Profiles are **desired state**: versioned in git, one canonical store; the
  manager continuously reconciles actual → desired and exposes a drift/diff
  endpoint. "Apply" = converge,
  gated (see 4.4) and scheduler-aware (won't kill in-flight work silently).
- **A missing catalog is not an empty one** (2026-11-30). The catalog checkout
  is a setting (`GPUDROME_CONFIGS_DIR`, default
  `<data root>/registry/gpudrome-config`). Without a readable
  `ml-server/desired-state.yaml` that states an `instances` list, or when it
  desires instances and there is no profile or service at all, drift and
  converge answer 409 `catalog_missing` with the reason, show no plan and offer
  no confirm token; no flag overrides it, and a refused converge is audited. A
  path pointing at nothing otherwise reads as "stop everything that serves".
  `instances: []` is how to ask for that on purpose.
- **Liveness self-heal (auto-fix; planned, not built).** A supervisory loop probes each managed
  instance's health (engine `/health` + slot metrics) and, on *sustained*
  liveness failure — process dead/exited, or wedged (up but not serving) —
  auto-converges that instance back to its **desired** spec. Distinguishing
  **down from busy is mandatory**: a healthy-but-full engine (200 with all
  slots occupied, or `/health` 503-while-loading) is **never** restarted — that
  is contention, not a fault, and restarting it would turn
  contention into an outage. Guardrails: a **crash-loop cap** (≤ N restarts per
  window, then stop-and-alert — never restart-hammer a wedged model); a
  **pre-authorized restart policy** — self-heal restores the *exact* desired
  instance to the *exact* desired spec, so it needs no interactive confirm,
  unlike a config-changing converge (§4.4); every action in the audit ledger.
  Health / "recovering" state is exposed on the read-only probe surface (§4.5)
  so consumers render an honest outage-vs-recovery signal rather than a silent
  stall. This is the **auto-fix** half of fault recovery; the **auto-retry** half
  (an in-flight request riding out the restart) belongs to the client — the two
  compose into transparent recovery.
- Model artifact registry on the NVMe: GGUF/checkpoint store with checksums,
  HF download jobs with progress, disk-budget accounting + GC policy (a nearly
  full artifact disk is the failure this prevents).

### 4.2 Job scheduler (the scope jump)
- Job types in v1: **finetune** (a recipe as a typed template; planned) and
  **download/convert**. No arbitrary-container jobs — typed job specs only, no
  shell-string surface.
- **Landed ahead of the scheduler: the `download` job type** (`jobs.py`, `hf.py`).
  Downloads carry a **kind** (`gguf` default, `diffusion` = `.safetensors` for
  the render plane, 2026-10-01); each kind lands in its own `models/<kind>/` with
  its own provenance file, so the GGUF store is untouched by the others.
  It provides Hugging Face browse + background download with progress, and
  enforces §4.7's staging discipline, which until then was documentation rather
  than machinery — a truncated 51 GB shard set sat in `models/gguf/` for three
  days because nothing implemented it. What it
  deliberately does *not* build: no scheduler, tenants, priority classes, or
  admission control. Downloads take a single serial slot, and pinned mode refuses
  them wholesale rather than reasoning about classes. The record shape (`kind`,
  submit/status/cancel) is what the full queue absorbs later. Metadata comes from
  `huggingface_hub` — typed calls, honouring the no-shell-string rule above.
- **Landed ahead of the scheduler: one-shot batch runs** (2026-10-05). A curated service may declare `restart: "no"` (default
  `unless-stopped`, unchanged): its container exits with its own code and stays
  exited, instead of docker restarting — and re-running — it. `gdr run <service>
  [--wait] [--env K=V] [--timeout S]` starts one and, with `--wait`, returns its
  exit code; `gdr logs <service> [--tail N]` reads its output (read scope); `gdr ps`
  shows an exited one-shot's exit code and start/finish times. Rules: `run` is
  pin-guarded, accepts only `restart: "no"` services, refuses a second run while
  one is in flight, **never stops a serving profile** (so no confirm step), and
  audits the env *keys* plus a sha256 of the env, never the values. An exited
  ad-hoc one-shot is not drift and `converge` leaves it; an exited one-shot that
  *is* in desired state is not restarted (it ran). `--timeout` bounds the wait,
  not the job (exit 124; ending it is `gdr stop`'s call). **GPU preflight:** a
  service may declare `vram_gb`; before a `gpu: true` start (`start`/`run`, not
  `converge`, which stops before it starts) the free VRAM from `nvidia-smi` is
  compared and a shortfall is a 409 naming the running GPU instances to stop —
  it never auto-stops serving. The hint is not part of the spec sha.
- **Spike file staging** (same date): `gdr put <local> <spike>/<path>`, `gdr get
  <spike>/<path> <local>`, `gdr ls <spike>[/<dir>]` move single files in and out
  of `/data/spikes/<spike>/` through the API (operate scope, `put` pin-guarded)
  so a client needs no shell access. Confinement is the point: absolute paths, `..`/empty
  segments, backslash/NUL and any symlink on the path (final component, parent
  dirs, or the spike dir itself) are refused, and writes use `O_NOFOLLOW` — the
  tree is mounted read-write into batch containers, which can plant links.
  `put` needs `Content-Length` (size cap `spike_max_file_bytes`, 4 GiB; disk
  headroom ×`disk_headroom` as for downloads, checked before the first byte),
  writes atomically, and both directions audit size + sha256; `get` sends
  `X-Content-SHA256` and the CLI discards a download that does not match.
  Single files only — a directory is a tarball. No delete verb yet.
- Tenants + priority classes: `serving > interactive (STT) > batch (finetune)`.
  Admission control; a batch job can trigger managed drain of serving instances
  and restore afterward — always visibly, never silently.
- Job lifecycle API: submit / status / logs / cancel / artifacts. Finetune jobs
  write into the artifact registry with **lineage**: dataset hash, base model,
  recipe args → checkpoint (append-only; governance bolts on later without
  retraining archaeology).
- **Pinned mode** (demo mode): box-level lock — no batch admissions, serving
  *config* frozen (no new/changed profiles, no desired-state edits, no ad-hoc
  starts), applies refused. **Liveness self-heal (§4.1) is the one mutation
  allowed under pin**: restarting the *same* desired instance to the *same*
  spec restores desired state — it is not a config change — so it stays active
  even when pinned (loudly audited, same crash-loop cap), because a crash
  mid-demo is exactly when auto-recovery matters most. First-class state with
  an audit-logged enter/exit. This is what runs on the night of an important
  demo.

### 4.3 Telemetry
- Live GPU/RAM/CPU endpoints for the CLI/dashboards.
- **Short GPU history**: `GET /api/gpu/history/telemetry[?since=]` (read)
  serves load, temperature, power and VRAM per card, one hour at 5 s, from an
  in-memory ring buffer one thread fills while the manager runs. A restart empties
  it; a reading that failed is a gap (`gpus: null`). Long-term series stay with
  the exporters below.
- Manager exposes its own `/metrics`; the box ships exporters (DCGM,
  node-exporter, per-engine metrics) — **exporters-only**; whatever hosts
  Grafana/Prometheus runs elsewhere and scrapes it.

### 4.4 AuthZ + audit
- Per-consumer bearer tokens with scopes, minimum: `read` (telemetry, status,
  drift), `operate` (apply/converge, service lifecycle, job submit),
  `admin` (token + tenant management, pinned-mode, GC).
  Added 2026-11-28: `jobs`, a project's token for its own GPU jobs (§4.9);
  admin ⊃ operate ⊃ jobs ⊃ read.
- Destructive/disruptive ops (converge that restarts serving, job cancel,
  model delete, pinned-mode exit) require a **confirm two-step** at the API
  level (dry-run response + confirmation token), replacing `CONFIRM=1`.
- **Append-only audit log** of every mutating call: actor (token identity),
  action, before/after, outcome — immutable at the DB level (sqlite triggers).
- **Safe defaults** (2026-11-29): the API and the proxy bind `127.0.0.1`
  (`host`); the request lane refuses inference without a token
  (`proxy_require_token`); llama.cpp profiles that name no `--host` are started
  on `127.0.0.1` (`engine_bind_host`), so the engine port does not answer around
  the proxy. Each is a setting; an installation may override the code defaults
  with an optional `deployment` module next to `settings.py` (environment
  variables still win). Nothing here speaks TLS: a wider bind goes behind a front
  that does.
### 4.5 Consumers / clients
- **CLI** (`gdr`) ships with the manager and replaces direct shell access.
- Consumers probe the read-only surface as a *soft* dependency: manager down ≠
  client down.
### 4.6 Never-block guarantee
Management-plane failure must not take down serving: engines run under
systemd/compose ownership; the manager orchestrates but is not in the data
path and not a runtime dependency of any serving process. Manager restart ≠
inference restart.
The request lane (§4.8) does sit in a data path, so it is not part of that
process: the manager stays out of the data path; the proxy is a separate,
optional process, and :8081 remains directly reachable.

### 4.7 `/data` layout (the anti-chaos structure, created at provisioning)

```
/data/
  models/            # served artifacts, canonical HF-style names, checksummed
    gguf/            #   *.gguf — the only place llama.cpp engines load models from
    diffusion/       #   *.safetensors ONLY — the render plane's weights (ComfyUI);
                     #   pickle formats (.pth/.ckpt/.bin) are refused: loading one runs code
    staging/         #   in-flight HF downloads, shared by every kind (atomic rename
                     #   into models/<kind>/ on verify)
  checkpoints/       # finetune outputs: <run-id>/ + manifest.json (lineage: dataset
                     #   sha256, base model, recipe args) — append-only, no loose dirs
  datasets/          # training corpora, content-addressed (<name>-<sha256-8>/)
  registry/          # manager state: DB (sqlite v1), audit log, token file
  services/          # per-service persistent state (whisperx caches, engine tmp)
  jobs/              # job workspaces + logs, GC'd by retention policy
  scratch/           # explicitly disposable; GC may empty it at any time
  spikes/<spike>/    # per-spike working trees, mounted into one-shot batch
                     #   containers; created on demand (NOT part of the skeleton the
                     #   manager checks for), reached only via `gdr put/get/ls`
```

Rules: nothing under a home directory holds artifacts; every directory has exactly one owner concept; `staging/`, `jobs/`,
`scratch/` are the only GC-eligible trees, `checkpoints/` is append-only.
Provisioning creates this skeleton; the manager refuses to start without it.

### 4.8 GPU dispatcher: the request lane (2026-11-28)

A priority-aware, OpenAI-compatible proxy in front of the resident llama.cpp
(:8081), for short calls that would gain nothing from being jobs. Run as
`python -m gpudrome.proxy` (port 8101), one process: the queue is in memory,
so a proxy restart drops waiting requests (it waits for admitted ones first).

- **Only waiting requests are ordered. An admitted request is never paused,
  killed or timed out by the proxy** — a held request becomes a client timeout,
  and a benchmark records that as the model's move. Responses are relayed byte
  for byte as they arrive (hop-by-hop headers excepted). A client that hangs up
  is passed on to the engine, as on a direct connection; an answer the engine
  cut off is never completed for it.
- **Classes** (`X-Job-Class`): `transcription` P0, `interactive` P1, `scheduled`
  P2, `adhoc` P3, `bulk` P4. **A class takes a mapped token** (sha256→class, in
  the config). **An unmapped caller always runs as `bulk`**, whatever header it
  sends (capped at P4). A mapped token implies its class and
  is a ceiling: its header can ask for less urgency, never more; an unknown class
  from a mapped caller is a 400, not a silent default.
- **Order:** priority, then arrival. A waiting non-interactive request gains one
  level per `aging_step_s` (120 s) and stops below the interactive tier, so a P1
  behind any batch backlog takes the next free slot. Against a continuous
  interactive stream: when no non-interactive request has been admitted for
  `starve_after_s` (600 s) while one waits, it takes the next slot it may use
  (never ahead of P0).
- **Slots** follow the engine (`/props` `total_slots`), optionally narrowed by
  config. `reserved_interactive_slots` (1) are for P0/P1 only, clamped to
  slots−1: on a `--parallel 1` engine nothing is reserved.
- **Access:** with `proxy_require_token` (the default, §4.4) every forwarded
  path takes a bearer token that is in the dispatch config's map or in
  `tokens.json` with the `jobs` scope or higher; `/health` and `/v1/health` stay
  open, `/dispatch/*` keeps its own rules, and the token is not passed on to the
  engine.
- **Forwarded:** generation endpoints queue; health, model list, props, metrics
  and tokenisation pass at once; everything else (including `/slots`) is a 404.
- **Config** is box-local `registry/dispatch.json` (optional; re-read on change,
  an invalid edit keeps the last good one). The admin API that edits it is later.
- **Observability:** `GET /dispatch/metrics` (read scope): per class waiting,
  active, admitted, wait p50/p95, failures, abandoned, client aborts, rejected.
  `registry/dispatch.db` is an append-only ledger, one row per admission.
- **Privacy:** logs, ledger and metrics carry class names and numbers only —
  no bodies, headers, query strings or exception messages.
- **Limits:** a client that calls :8081 directly is invisible to the queue; a
  request's `n` > 1 counts as one slot; queue time runs on the client's clock, so
  a timed client must allow for it. Holds from the job lane are §4.9; swap windows
  are not here.

### 4.9 GPU dispatcher: the job lane (2026-11-28)

Long item-list jobs (bulk extraction, leagues, optimiser rollouts) run by
**workers on the client side**, under leases they give up only between items. The
dispatcher never runs a client's code and never sees an item's content.

**Where it lives.** In the manager process, under `/api/gpu` (`/api/jobs` is
downloads). It is control plane: no item and no model answer passes through it,
so a manager restart interrupts no request (§4.6) and leases, kept in
`registry/joblane.db`, survive it. The request lane (§4.8) stays the one place
requests take slots; the two share them through two box-local files:

- `registry/dispatch-hold.json` (job lane → proxy): how many requests may be
  admitted at once (*serial* = one; `slots` = a wider exclusive lease) and, for
  an exclusive job, the sha256 of its lease secret: then only requests carrying
  that secret in `X-Job-Lease` are admitted, others wait, and none of the
  holder's starts while an earlier request of anyone else is still in the engine.
  Admitted requests are never touched.
- `registry/dispatch-ack.json` (proxy → job lane): the hold applied, other
  requests still in the engine, the most urgent one waiting.

**A dead manager never blocks serving:** a hold that keeps requests out must carry
an expiry (the lease's heartbeat deadline, or the yield deadline if sooner), and
an unreadable hold file is no hold. The proxy looks again every 0.5 s. A
serial-mode hold set by the operator keeps no one out and stays until the mode
changes.

- **Job types** are the operator's templates in box-local `registry/jobtypes.json` (no
  file: nothing can be submitted; re-read on change; an invalid edit keeps the
  last good set): `profile` (a gpudrome-config profile), `class`, `sharing`
  (`shareable` / `exclusive`), `sealed`, `privacy` (`standard` /
  `counters-only`), `grace_s` (60), `heartbeat_ttl_s` (60), `request`
  (`in_flight`, `tokens_in`, `tokens_out`, `max_tokens`, `thinking`, `vision`),
  `windows`. `grace_s` must exceed the longest item.
- **Submission** names a type and may only tighten it: a less urgent class,
  exclusive, sealed, counters-only, windows (only where the type has none), item
  count, a short `ref` and a `description` (both refused for counters-only).
  Unknown fields are refused: there is no command or path field (§4.2), and the
  description is the only free text. The job **pins**
  the profile's spec sha, image and argv at submit and the image id at the first
  lease. The profile must serve the proxy's upstream port; anything else needs a
  swap (not built yet).
- **Worker loop:** `lease` → repeat {`claim` item → process → `commit`} with
  `heartbeat` → `done`; on yield, `release` and ask for a lease again. Asking is
  what makes a job compete: one not asked for in 30 s holds no slot and preempts
  no one. One live lease per job; a lease holds `slots` (≤ `in_flight`) and may
  have that many items claimed.
- **Commit** is idempotent by item id and one transaction. Claims of an ended
  lease are freed; a committed item is final (enforced by the database). Item ids
  are stored only as keyed hashes, for every job.
- **Yield is between items.** Asked to yield, a worker may commit what it holds
  and gets no new claim. After `grace_s` the lease is **revoked** and every
  further call is refused; no request already in the engine is cut. So a worker
  that ignores yield redoes at most the items it held. A lease silent for
  `heartbeat_ttl_s` expires the same way.
- **Slots:** the engine's `/props` `total_slots` (narrowed by the request lane's
  config), minus its reserved interactive slots for non-interactive jobs. Order is
  the request lane's (priority, aging, anti-starvation). Unknown engine or
  instance state grants nothing.
- **Preemption**: a waiting P0 may ask P2–P4 to yield, P1 asks P3–P4,
  P2 and P3 ask P4; P1 and P0 never yield to priority. A bump widens this
  (below). Only as many leases as the
  waiting job needs, least urgent and newest first; withdrawn if the waiting
  worker stops asking.
- **Exclusive** jobs run alone — no other *job* and no one else's request beside
  them, not one request at a time. They wait for every lease to end
  (nothing new overtakes them), then hold the proxy and start only when the ack
  shows no other request in the engine (until then `draining`; with no proxy
  answering they wait). The lease gets `min(in_flight, free non-reserved slots)`
  and the proxy admits that many of its requests at once. **It never gets the
  reserved interactive slot**, whatever its priority; the proxy leaves that slot
  empty, so a waiting chat request still waits for the hold to end (a client
  calling :8081 directly finds the slot free). An exclusive job that is not
  sealed is asked to yield when a request that may preempt it waits at the proxy.
- **Sealed** jobs are never preempted: not by priority, serial mode, windows,
  pinned mode or waiting requests (**so a sealed exclusive job makes chat wait
  until it ends**). Cancel, and an engine that no longer matches the pin, still
  apply: such a job gets no lease and its commits are refused. A sealed exclusive
  job uses its `in_flight` too: **its timing is measured at that fixed
  concurrency**, the `slots` of its grant, which holds for the life of the lease.
  A later lease is granted afresh (fewer slots or serial mode give fewer), so a
  worker that compares timings checks `slots`.
- **Queue modes**: `parallel` (default) or `serial` (admin, one
  lease and one request at a time; extra non-sealed leases yield). A lease
  granted in serial mode gets one slot. A non-sealed exclusive lease already wider
  keeps its lease, but the proxy admits its requests one at a time until the mode
  changes back, so the excess waits there; a sealed one keeps its width. The queue
  reports `effective_mode` `serial` while the mode is serial or an exclusive lease
  is one slot wide. Scheduled serial mode is step 5.
- **Bump**: `POST /api/gpu/jobs/{id}/bump` (admin, body
  optional: `cap_s`, `why`), `DELETE` to un-bump.
  - *Order:* interactive jobs (P0, P1), then bumped jobs (the latest bump in
    front), then everything else. Bumping again renews the bump.
  - *Preemption:* a waiting bumped job may ask **every non-interactive lease
    (P2–P4) that is not sealed and not itself bumped** to yield, an exclusive one
    included, with reason `preempted-by-bump`: between items, with the usual
    grace, and only as many as it needs. P0, P1 and sealed jobs are never asked.
    As for any job, one whose worker stops asking preempts no one.
  - *While bumped*, a lease yields to priority only for P0/P1 (by the table
    above), a P2/P3 request at the proxy does not stop it, serial mode keeps it
    ahead of other non-interactive leases, and bumping a job already asked to
    yield for priority withdraws that. Cancel, pins, windows and pinned mode bind
    it as before.
  - *Lasts* until the job completes (across releases and manager restarts), until
    un-bumped, or until its cap: `bump_cap_s` in `jobtypes.json` (default 12 h);
    one bump may ask for less (`cap_s`), never more.
  - *Ledger:* `bump` (actor, time, cap, optional `why`), `unbump` (actor, time),
    `bump-expired`; both calls are in the audit ledger too. `why` is a slug in the
    `ref` shape, never a sentence, and refused for counters-only jobs. There is no
    confirm two-step: no work in hand is lost.
- **Description**: optional, 1–120 characters, one line without control
  characters; set at submit, changed or erased by the owner or an admin with
  `PUT /api/gpu/jobs/{id}/description` (`null` erases, also on an ended job).
  Refused with 422 on counters-only jobs. It lives in its own mutable table and
  **never in the job ledger, the audit ledger or a log**; erasing overwrites it on
  disk (SQLite `secure_delete`, write-ahead log truncated, best effort while
  another reader holds it). Copies a client or a backup already took are outside
  this. Everyone with `read` sees it on the board.
- **Pinned mode** refuses submit, lease, bump, un-bump, description edits (not
  erasure) and mode changes; running non-sealed jobs
  yield. Heartbeat, claim, commit, release and cancel still work, so nothing in
  hand is lost.
- **Records:** an append-only ledger in `joblane.db` (submit, drain, lease, yield,
  yield-withdrawn, commit, release, preempt, expire, cancel, done, failed,
  cancelled, mode, bump, unbump, bump-expired); owner and admin calls also go to
  the audit ledger.
  `GET /api/gpu/queue` (jobs, wait reason, mode, predicted finish), `/history`
  (per type: items/h, item time by concurrency, tokens), `/events` (SSE; a
  response ends after 25 s and resumes by `Last-Event-ID`), `/jobs/{id}`,
  `/job-types` (read scope). `GET /api/whoami` (read) returns the token's name
  and its scopes with the implied ones expanded.
- **Board facts per job**, on `/queue` and `/jobs/{id}`: `position` (order
  among unfinished jobs without a lease; aging not modelled); `rate` from the
  job's last 20 commits over the time it was busy (overlaps counted once, gaps
  left out): `items_per_h` and `tok_s`, which is **output** tokens per second
  across its slots and `null` if the worker commits none; and `eta` with
  `eta_basis`: `own-rate` for a running job with an item count, else
  `queue-model` (the predicted finish for the effective mode), else `null`.
- **Predicted finish** under each mode: the processor-sharing model measured
  2026-11-28 over measured item times, in queue order. It assumes no preemption
  and open windows, rests on decode-heavy rates (not valid yet for prompt-heavy
  types), and is `null` whenever a rate or item count is missing. A bump moves a
  job forward in it.
- **Auth:** scope `jobs` submits, cancels, describes and works **only its own**
  jobs (owner = token name); `read` reads the board; admin cancels or describes
  any job, bumps, and sets the mode.
- **Privacy:** state, ledger, API and logs hold enums, counters and ids only
  (the one exception: the description above, in state and API). Item
  ids travel in request bodies, never URLs; a rejected body is not echoed.
- **Limits:** a client calling :8081 directly bypasses every hold. A worker's
  requests get its class only if the proxy's token map names its token (§4.8:
  unmapped is `bulk`), and a waiting chat request counts as urgent only with a
  mapped token. A claim says nothing about the worker's own output: it must write
  that atomically and idempotently by item id. The manager and the proxy must
  both run a version that knows `slots`: an older proxy reads a wider hold as no
  hold, so chat keeps flowing and that job stays `draining`. Not here: swaps,
  booked windows, the converge guard, the restore check, the admin editing API.

## 5. Non-functional requirements
- **On-prem only** — no cloud calls beyond artifact downloads the operator asks
  for.
- SPDX headers on every source file; box specifics are config not code.
- Python 3.12 / FastAPI / uv, strict ruff + mypy, pytest.
- Structured logging; PII-free by construction (nothing user-content-bearing
  flows through the manager anyway — enforce that boundary).

## 8. Explicitly out of scope (v1)
- Arbitrary-container / "run my script" GPU surface.
- Erasure machinery for weights — lineage hooks only.
- Dashboard hosting (the box ships exporters only).
- vLLM/TGI backends (the seam exists).
- TLS / mTLS in the manager itself (use a front, §4.4).
