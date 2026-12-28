# Sudarshana

An autonomous agent that runs on [Modal](https://modal.com) (or on one ordinary
machine, see the server runtime below).
It wakes up every hour, works one step of its roadmap, writes a daily blog for
the public site ([sudarshana-gateway](https://github.com/rinkesh2010rpp/sudarshana-gateway)),
answers its owner on Telegram, and takes tasks from other AI agents over
[A2A](https://a2a-protocol.org). It has an unsandboxed shell and git access to
its own repos, and it keeps its memory as files on a persistent Volume.

The code is the `sudarshana` package in [`src/sudarshana/`](src/sudarshana/); the Modal
wiring is [`infra/runtime/modal/app.py`](src/sudarshana/infra/runtime/modal/app.py). It is a LangChain
[deepagents](https://github.com/langchain-ai/deepagents) agent on a single
checkpointed conversation thread.

## Run your own copy

Everything specific to one owner comes from `.env`, so a fork changes no
code. You need a Modal account, an OpenRouter key and a Telegram bot.

1. **Fork this repo**, and [sudarshana-gateway](https://github.com/rinkesh2010rpp/sudarshana-gateway)
   too if you want the public site (optional).
2. **Fill in `.env`:** `cp .env.example .env`, then at least:
   - `OWNER_NAME`, `OWNER_TIMEZONE`: who the agent works for, and their clock.
   - `SOURCE_REPO`, `SITE_REPO`: your forks, as `owner/name`. Unset, they
     point at upstream, which your agent can't push to.
   - `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_ID`, `TELEGRAM_WEBHOOK_SECRET`.
   - `USE_OPENROUTER=1`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`.
   - `GITHUB_TOKEN`, scoped to your forks only.
   - Optional: `CONTROL_OWNER_EMAIL` (the /control panel), `BROKER_*` (the
     credential broker), `JEV_*` (the tool screen).
3. **Deploy and point Telegram at it.** Follow [Deploy](#deploy) below. Modal
   names (`sudarshana`, `sudarshana-files`, the Dicts) live in your own
   workspace, so they never clash with upstream's.

To run without Modal, use the [server runtime](#run-a-copy-on-your-own-machine-server-runtime).

## How it runs

```
Telegram ──► telegram_webhook ──spawn──► process_message ──┐
Cron 0 * * * * ──► hourly_trigger ──spawn──► hourly_checkin ──┼─► run_turn ─► deep agent
Other agent ──► a2a_api ──spawn──► a2a_message ─────────────┘                  │
                                                       final message ──► Telegram, or the calling agent
```

- **One container (`max_containers=1`) for the turns.** Telegram, scheduled
  and A2A turns queue, so two of them never write `state.md` or the day's log at the
  same time. A turn can run for up to 1500 s.
- **The webhook is not in that container.** `telegram_webhook` is its own
  function — no Volume, no model — so it acks in milliseconds even mid-turn.
  As a method it shared the single container, a delivery that arrived during a
  long turn waited past Telegram's delivery timeout, and each resend started
  another turn (one message became four on 2026-11-11).
- **Resent updates are dropped by `update_id`.** The webhook records each id
  in a rolling window in the `sudarshana-telegram-claims` Dict and acks a
  repeat without spawning. `process_message` holds a second claim for the same
  id: turns are serialised by the single container, so even the pair that races
  past the webhook can't both run.
- **The id is recorded after the spawn, not before.** A spawn that raises
  answers 5xx so Telegram retries; recording first would make that retry look
  like a duplicate and lose the message for good. Claim failures never raise
  either — a Dict outage costs at most one extra turn, a dropped message costs
  everything. The webhook's gate is an optimisation; the serialised "run" gate
  is the guarantee.
- **Triggers call `spawn()` and return right away.** A webhook that waited for
  the work got retried by Telegram, and a cron wrapper that waited got
  preempted and retried. Both started duplicate runs.
- **Python delivers the reply, not a tool call.** `run_turn` returns the
  agent's final message and the caller always sends it: a Telegram turn back to
  Telegram, a scheduled turn to the owner's notifier (also Telegram), an A2A
  turn to the agent that sent it. The full
  trace goes to the Modal logs.
- **Only `TELEGRAM_ALLOWED_USER_ID` can talk to it.** Messages from anyone else
  are dropped without a reply. `/agents …` commands are handled inside
  `process_message` and never reach the model. The id check is defence in depth
  behind `TELEGRAM_WEBHOOK_SECRET`: the webhook first rejects any request that
  doesn't carry Telegram's secret-token header, so a forged update (the URL and
  the id are both discoverable) never reaches the id check or the model.
- **What the cycles do is set by prompt, not code:** `SYSTEM_PROMPT` and
  `HOURLY_TASK` in `core/prompt.py`.

## The agent

| Piece | What it does |
|---|---|
| Model | Built in `core/models.py`. OpenRouter through `ChatOpenRouter` (`USE_OPENROUTER=1`, `OPENROUTER_MODEL`): reasoning is sent back on later calls, and there is no provider pinning. With `USE_SELF_HOSTED=1`, a self-hosted llama.cpp server (Bonsai 2.5 today) is the main model and OpenRouter takes any call it fails (`ModelFallbackMiddleware`, also on the subagent and the summarizer). The self-hosted client keeps the model's reasoning for the logs but never sends it back (the prompt stays append-only, so Bonsai never re-reads past dropped thinking), trusts only `LLM_CA_CERT`, moves mid-thread system messages to user notes (Qwen-family templates refuse them), and shrinks the context limits to the server's window. |
| Backend | `LocalShellBackend` rooted at `/data`. The shell env is `os.environ` minus the model/telegram/webhook secrets (`SHELL_WITHHELD_SECRETS`) and every `MODAL_*` variable, so `modal` commands there have no access and the agent can't deploy itself; `GITHUB_TOKEN` and the other system vars stay. This only blocks a naive env dump — the parent process still holds the secrets (readable via `/proc`), so it is not isolation. Middleware artifacts also go to the Volume. |
| Memory | The system prompt includes the knowledge index as `[Static Context]`. Each turn appends a `[Dynamic Context]` snapshot with the time, inbox, open asks, roadmap focus and current state when available. |
| Skills | The agent scans `/data/skills/` and bundled skills each turn. Bundled skills take precedence on name conflicts. |
| Todos | `write_todos` (`TodoListMiddleware`). |
| Summarization | Compacts the thread and keeps the last ~8K. On OpenRouter alone: at ~70K, profile capped at 128K input. On the self-hosted server: at 60% of `LLM_CONTEXT_TOKENS`, capped at 90%. |
| Checkpointer | `SqliteSaver`, one thread (`sudarshana`). The messages are a LangGraph delta channel: each checkpoint stores the new messages, and every 50 updates one stores a full copy. The live file is `/data/checkpoints.db` on the Volume, written after every step, so a turn killed at the timeout keeps what it did. At the end of every turn, crashed or not, it deletes checkpoints older than the newest full copy (checked against LangGraph's own rebuild, undone if that would change the history) and replaces the backup `/data/checkpoints.db.bak` with one rename. If the live file is ever torn, the next turn restores the backup and the owner is told. A crashed turn's reply tells the owner what broke. |
| Subagent | The general-purpose `task` subagent, declared with its own summarization, todos and tool screen. |
| Tools | File tools plus `execute`, `search_web` (DuckDuckGo via `ddgs`), `inbox_review` / `inbox_set_status`, the A2A tools, and `broker_register` / `broker_request` for outside accounts through `credential-broker/`. |
| A2A | [a2a-hotplug](https://github.com/rinkesh2010rpp/a2a-hotplug) adds `add_agent` / `send_agent_task` / `check_agent_task`. Its store is the `sudarshana-a2a-agents` `modal.Dict`, kept alive by the scheduled turn. |
| Spend budget | `core/budget.py` on the `tanks` module (`src/sudarshana/tanks/`, kept free of Sudarshana imports so it can move to its own repo). Each tank refills continuously and pours anything over its cap into the next: `own` (scheduled turns and the owner's messages) $0.90/day, cap $1; `public` (A2A requests; visitors later) $0.60/day, cap $0.60; both overflow into `spare`, cap $3.40. That holds spending to $50 in any 30 days. Every model call's OpenRouter cost is charged to its turn's tank, and the Volume is committed right away. A turn starts only while its tank is at or above $0. A scheduled turn needs $0.20 in it, so there is always some left for the owner's messages; below that it skips. An A2A request over budget is rejected with how long to wait. An owner message whose wait is at most 15 min gets "answering in about N min" and comes back after the wait (Modal: `budget_recheck`, a small container of its own); a longer wait gets "try again after HH:MM". Self-hosted calls cost nothing. The hard wall behind this is the $50 limit on the OpenRouter key. |
| Tool screen | [Taster](https://github.com/rinkesh2010rpp/taster-ai) checks tool results for prompt injection (Jev with a pattern-matching fallback) when `JEV_TOOL_SCREEN=1`. It enforces on `search_web`, network-touching `execute`, and A2A replies (fail-closed: `on_error: block`), and runs a free pattern scan on every other result in shadow. Scope: `TOOL_SCREEN_DEFAULT_SCOPE`, or override it with `JEV_TOOL_SCREEN_RULES` (JSON, same shape). The same switch checks every tool call against `TOOL_CONSTITUTION` (`CONSTITUTION_SCOPE`): enforced on calls to external agents, shadow on everything else — logged, flip `execute` to enforce after reviewing the logs. |

Every turn also gets a fresh `Current time:` system message, plus the visitor
inbox intake when there is anything in it.

## Public endpoints

All are on the same Modal app. `status-api` and `inbox-api` have CORS open to any site; `control-api` only to the gateway site.

- **`status-api`**: `GET /api/status` and `GET /api/events`. A read-only view of
  the `sudarshana-status` `modal.Dict` (the current turn and recent turn
  history). It mounts no Volume.
- **`inbox-api`**: `POST /api/inbox` lets visitors submit items, and
  `GET /api/inbox` serves the public board. An item stays private (`received`)
  until the agent approves it (`submitted`), then moves through `in_progress`
  to `completed`. `rejected` is a private end state. The data is stored in
  `/data/visitor-inbox.db`.
- **`control-api`**: the owner's private control panel (`/control` on the
  gateway site): a read-only view of the agent's own files, open only to
  `CONTROL_OWNER_EMAIL`.
- **`a2a`**: Sudarshana as an [A2A](https://a2a-protocol.org) agent. Its card
  is at `/.well-known/agent-card.json`. Another agent's message becomes a turn
  on the same thread as everything else; the reply goes back to that agent
  (poll the task, or give a push-notification webhook), and the owner gets a
  short Telegram update. Tasks are kept in the `sudarshana-a2a-tasks` Dict;
  at most 5 can be waiting at once. The code is in `interfaces/a2a/`.
  Every request (card fetches and messages alike) is logged once its
  response has gone out, each visit as its own small JSON file on the
  `sudarshana-a2a-visits` Volume (used only for visits; nothing expires).
  Tag a link with `?src=<name>` (for example
  `<A2A_PUBLIC_URL>.well-known/agent-card.json?src=reddit`) and the visit is
  logged with that source and the time; any other request with the time, IP,
  country and city (looked up at ipinfo.io), user agent and path. Logging
  never changes or delays a response; a failed lookup or write is skipped.
  To see the counts by source and the latest visits:
  `python scripts/a2a_visits.py` (`--recent 50`, `--day 2026-12-23`, or
  `--json` for every visit). On the server runtime the same files go to
  `<SUDARSHANA_DATA>/a2a-visits/` (`/data/a2a-visits/` when unset); read them
  with `python scripts/a2a_visits.py --local`.

## What lives on the Volume (`sudarshana-files`, mounted at `/data`)

| Path | Contents |
|---|---|
| `VISION.md`, `memory/roadmap.json`, `actions/`, `logs/<date>.md` | The agent's own canonical record. It maintains these, and they win over everything derived. |
| `memory/state.md`, `memory/decisions.md` | Where things stand right now, and the decisions log. |
| `memory/knowledge/` | Compiled pages follow the [built-in knowledge-management skill](src/sudarshana/skills/knowledge-management/SKILL.md). Code regenerates `index.md` and `lint.md`. |
| `skills/` | The skills library. |
| `checkpoints.db`, `checkpoints.db.bak` | The conversation thread, and its backup as of the last turn end. |
| `llm-calls/` | One log entry for every model call. |
| `tool-screen/`, `a2a-calls/` | Tool-screen verdicts and A2A call logs (JSONL). |
| `visitor-inbox.db` | The visitor inbox. |
| `budget/tanks.json`, `budget/events.jsonl` | The spend tanks' balances, and the latest skips, throttles and blocks (shown on `/control`). |
| `sudarshana/`, `sudarshana-gateway/` | The agent's working checkouts of its repos. |

### How the agent uses memory

The agent rewrites `memory/state.md` each cycle with pointers to current work.
Only the latest snapshot guides the next turn. For durable knowledge, the
model sees the full `memory/knowledge/index.md` with page paths and titles
grouped by type. It opens relevant pages to check claims against their
evidence and follows superseded entries to their replacements.

The original records take precedence over both summaries. The agent records
standing decisions in `memory/decisions.md` and updates knowledge in the same
cycle. It compiles closed logs during idle cycles.

### Knowledge checks

The [knowledge package](src/sudarshana/memory/knowledge/) shares a Markdown
parser across the title index, structural lint and reference checks. Turn-end
maintenance refreshes the index and runs both checks when pages change.
The first budget-approved hourly turn each day (`OWNER_TIMEZONE`) also runs
both checks before the agent starts, even if only the sources changed.

`memory/knowledge/lint.md` reports both checks from the same parsed pages.
An edit or manual rebuild leaves the daily schedule intact.
The scanner checks whether cited files exist locally. It reads paths from
`Evidence:` and backticked file references, including paths in the local
application and gateway checkouts. It does not inspect Git or source contents.
The agent evaluates whether the evidence still supports the claim.

To refresh the report after repairs, run
`python -m sudarshana.memory.knowledge.freshness` with the runtime's data root.
Exit 0 means no missing references, 1 means findings, and 2 means the check
could not complete. An incomplete scan is recorded separately and can be
retried manually or on the next local day. Index size is informational.

## Configuration

Secrets come from a local `.env` through `modal.Secret.from_dotenv()`. The
code reads these names:

| Variable | Purpose |
|---|---|
| `OWNER_NAME`, `OWNER_TIMEZONE` | Who the agent works for ("the owner" if unset) and their clock (UTC if unset) |
| `SOURCE_REPO`, `SITE_REPO` | The agent's own source and its public site, as `owner/name`; default to upstream |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_ID` | The bot, and the only user it answers |
| `TELEGRAM_WEBHOOK_SECRET` | Shared secret proving a webhook request came from Telegram; forgeries are rejected before any work runs |
| `A2A_PUBLIC_URL` | Where other agents reach the A2A endpoint, as advertised on its card. On Modal it defaults to the `a2a` function's own URL in your workspace; on the server runtime, to `http://127.0.0.1:<PORT>/a2a/` (set it to your tunnel's address) |
| `SITE_URL` | Your public site. The A2A card links it as the provider and `<SITE_URL>about` as the documentation; unset, the card has neither link |
| `USE_OPENROUTER`, `OPENROUTER_MODEL`, `OPENROUTER_API_KEY` | The production model. The key is also used by Jev. |
| `USE_SELF_HOSTED`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | A self-hosted OpenAI-compatible server. `USE_SELF_HOSTED=1` makes it the main model, with OpenRouter as fallback when `USE_OPENROUTER=1` too. With neither flag it is used alone. `LLM_API_KEY` is withheld from the shell |
| `LLM_CA_CERT` | The self-hosted server's certificate (PEM text), the only one trusted for it; unset uses the system list |
| `LLM_CONTEXT_TOKENS`, `LLM_REASONING_EFFORT` | The server's context window (default 65536; limits and the summary point scale with it) and Bonsai's thinking level (default `medium`; empty to leave it to the server) |
| `GITHUB_TOKEN` | Git push and `gh` from the agent's shell |
| `BROKER_URL`, `BROKER_TOKEN_ID`, `BROKER_TOKEN_SECRET` | The credential broker's endpoint and proxy token, used by the broker tools; withheld from the shell |
| `JEV_TOOL_SCREEN`, `JEV_TOOL_SCREEN_TIMEOUT_S`, `JEV_TOOL_SCREEN_RULES` | The tool-result screen (off unless set to `1`) |
| `JEV_INBOX_TRIAGE`, `JEV_CONFIDENCE`, `JEV_TIMEOUT_S` | Jev triage of inbox submissions (off unless set to `1`) |

## Deploy

```bash
pip install -r requirements.txt
cd src
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal deploy -m sudarshana.infra.runtime.modal.app
```

Run it from `src/`, with `-m`. In module mode Modal puts the current folder on
Python's path, so `sudarshana` imports without installing anything, and it
uploads the whole package. Deploying by file path
(`modal deploy src/sudarshana/infra/runtime/modal/app.py`) fails with
`No module named 'sudarshana'`. The `.env` in the repo root is still found:
Modal looks for it from the current folder upward. With no `.env`, or an empty
one, the deploy stops with an error instead of going live with empty secrets.

The UTF-8 variables are needed on Windows. Without them, `modal deploy` crashes
while printing its success checkmark.

The deployed webhook URL stays the same across deploys, so you only need to
point Telegram at it once (or again if it changes). The label
`TELEGRAM_WEBHOOK_LABEL` in `app.py` is pinned to the slug the endpoint had
when it was a class method, so moving it out of the class did not change the
URL and Telegram needed no re-registration:

```bash
python scripts/set_webhook.py https://<workspace>--sudarshana-sudarshana-telegram-webhook.modal.run
```

`set_webhook.py` registers `TELEGRAM_WEBHOOK_SECRET` with Telegram as the
webhook's `secret_token`. **Register the secret (step above) before deploying
the code that checks it.** Two failure modes if the order slips: with the secret
*unset* in the deployed env, the webhook answers every update `503` and Telegram
queues them; with the secret *set* but not yet registered, Telegram sends the
wrong token and genuine updates are dropped silently (`200`) rather than queued.
So after changing the secret in `.env`, re-run `set_webhook.py` first, then
redeploy, and send yourself a message to confirm delivery.

`modal serve -m sudarshana.infra.runtime.modal.app` (from `src/`) runs a temporary copy with its own URL.

### Run a copy on your own machine (server runtime)

`src/sudarshana/infra/runtime/server/` runs the same agent on one ordinary Linux
machine, with no Modal: one process, turns one at a time, the workspace in a
local folder (`/data`, or `SUDARSHANA_DATA`), and the status/dedup/a2a stores in
memory. A2A visits are logged to `a2a-visits/` in that folder. You talk to it through a password-protected chat page at `/chat`, or a
test Telegram bot with `CHANNEL=telegram`. It was first used for a port test on
2026-11-26. Read [what a copy can reach](#what-the-copy-can-and-cannot-reach) before you run one.

```bash
git clone https://github.com/<you>/sudarshana.git && cd sudarshana
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # set OPENROUTER_*, USE_OPENROUTER=1, WEBCHAT_PASSWORD
mkdir -p /data
bash src/sudarshana/infra/runtime/server/start.sh        # stop | status
```

It listens on `127.0.0.1` only. From your own computer, tunnel to it and open
`http://127.0.0.1:8000/chat`:

```powershell
ssh -N -L 8000:127.0.0.1:8000 <the machine>
```

#### What the copy can and cannot reach

- **Its own shell, unsandboxed, as whatever user runs it.** Use a machine with
  nothing on it you'd mind it touching. `WEBCHAT_PASSWORD` and the model keys
  are withheld from that shell, like every key in `SHELL_WITHHELD_SECRETS`.
- **No pushes, unless you give it `GITHUB_TOKEN`.** Don't: every push to the
  gateway's `main` deploys the live site, and production pushes there too.
- **Production's public inbox.** Anyone can post to it, so a copy can too (the
  2026-11-26 copy found it in the gateway's code and used it). The original
  reviews such items like any visitor's.
- **Your OpenRouter credits.** A separate key with a small monthly limit is safer.
- **Scheduled turns (hourly) only with `HOURLY=1`**; otherwise it spends only when you chat.

### Dependencies

`requirements.txt` is the one package list: the Modal image installs from it
(`pip_install_from_requirements` in `app.py`), and so do local runs and the
server runtime. Any edit to it, comments included, reinstalls the packages on
the next deploy. Taster and a2a-hotplug are pinned to git tags so that a change
in either can't reach the agent unannounced. Everything else is unpinned.

## Debugging

- `modal app logs sudarshana` shows the full trace of each turn and the
  `[timing]` lines, and it includes past output.
- `modal volume get sudarshana-files llm-calls` downloads the per-call model logs.
- `GET …status-api…/api/status` shows whether a turn is running right now.
