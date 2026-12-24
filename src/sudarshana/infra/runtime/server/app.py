"""Run Sudarshana on one ordinary machine, without Modal.

    bash src/sudarshana/infra/runtime/server/start.sh    # in the background
    cd src && python -m sudarshana.infra.runtime.server  # in the foreground

__main__.py loads .env first, then calls main() here. The Modal app
(infra/runtime/modal/app.py) is the production runtime; this one runs the
same agent, turns and interfaces on a single process.

What replaces Modal:
- Storage is a plain folder: /data, or SUDARSHANA_DATA. Commit/reload do nothing.
- The conversation thread is SQLite in that folder, as on Modal.
- The status, dedup and a2a stores live in memory: a restart forgets them
  (A2A tasks included).
- Turns run one at a time on one worker thread, the guarantee the Modal app
  gets from max_containers=1. The Telegram "run" dedup gate relies on it.
- The hourly turn runs only with HOURLY=1 (off by default).
- One HTTP server (127.0.0.1:PORT, default 8000) serves the owner's chat,
  the status API (/api/status, /api/events) and the A2A endpoint under /a2a/
  (put a tunnel in front of it and set A2A_PUBLIC_URL to reach it from outside).
- The owner's chat is CHANNEL: "webchat" (default) is a page at /chat in this
  machine's browser behind WEBCHAT_PASSWORD (reach it over an SSH tunnel);
  "telegram" serves POST /telegram for a bot's webhook (put a tunnel in front
  of it, and use a different bot from production's).

There is no turn timeout here (Modal stops a turn at 1500 s); the step cap
in run_turn still stops a runaway.
"""
import os
import queue
import threading
import time
import traceback

from fastapi import FastAPI, Header

from sudarshana.core.agent import CHECKPOINT_DB_PATH, build_agent
from sudarshana.core.config import VOLUME_PATH
from sudarshana.core.deps import Deps
from sudarshana.core.turns import hourly_turn
from sudarshana.infra.storage.local.stores import DictKV, LocalStorage
from sudarshana.infra.storage.sqlite.checkpoints import SqliteCheckpoints
from sudarshana.interfaces.a2a.server import create_a2a_app
from sudarshana.interfaces.a2a.turn import a2a_turn
from sudarshana.interfaces.a2a.visits import local_visits_dir, save_to
from sudarshana.interfaces.http.status import create_status_app
from sudarshana.interfaces.telegram.send import TelegramNotifier
from sudarshana.interfaces.telegram.turn import telegram_turn
from sudarshana.interfaces.telegram.webhook import handle_update
from sudarshana.interfaces.webchat.chat import WebChat, WebChatNotifier, chat_routes, chat_turn


def make_deps(owner_notifier) -> Deps:
    """Ports for one machine: the workspace is a local folder and the shared
    stores live in this process."""
    os.makedirs(VOLUME_PATH, exist_ok=True)
    return Deps(
        storage=LocalStorage(VOLUME_PATH),
        checkpoints=SqliteCheckpoints(CHECKPOINT_DB_PATH),
        status_kv=DictKV(),
        claims_kv=DictKV(),
        a2a_kv=DictKV(),
        owner_notifier=owner_notifier,
    )


def create_app(deps, enqueue, chat: WebChat | None = None, password: str = "",
               a2a_kv=None, a2a_url: str = "", save_visit=None) -> FastAPI:
    """The HTTP side. `enqueue(job)` hands a turn to the worker; nothing
    here runs the model, so a request is answered in milliseconds. With a
    `chat`, the web chat is served; without one, the Telegram webhook. With
    an `a2a_kv`, the A2A endpoint is served under /a2a/, and with a
    `save_visit` its visits are logged (interfaces/a2a/visits.py)."""
    web = FastAPI(title="sudarshana-server")
    if a2a_kv is not None:
        web.mount("/a2a", create_a2a_app(
            a2a_kv, lambda *job: enqueue(("a2a", *job)), a2a_url or "http://127.0.0.1:8000/a2a/",
            save_visit=save_visit))

    if chat is not None:
        if not password:
            raise ValueError("the web chat needs a password")
        web.include_router(chat_routes(chat, enqueue, password))
        web.mount("/", create_status_app(deps))
        return web

    @web.post("/telegram")
    def telegram(payload: dict, x_telegram_bot_api_secret_token: str = Header(default="")):
        return handle_update(
            deps,
            payload,
            x_telegram_bot_api_secret_token,
            lambda text, update_id: enqueue(("telegram", text, update_id)),
        )

    # Everything else is the status API (/api/status, /api/events).
    web.mount("/", create_status_app(deps))
    return web


def run_worker(agent, deps, jobs: queue.Queue, chat: WebChat | None = None, a2a_kv=None) -> None:
    """Run queued turns one at a time, forever. A failed turn is logged and
    the worker carries on, as a failed Modal input does."""
    while True:
        job = jobs.get()
        try:
            if job[0] == "chat":
                chat_turn(agent, deps, chat, job[1], _deferrer(jobs, job, chat), job[2] if len(job) > 2 else 0)
            elif job[0] == "telegram":
                telegram_turn(agent, deps, job[1], job[2], _deferrer(jobs, job), job[3] if len(job) > 3 else 0)
            elif job[0] == "hourly":
                hourly_turn(agent, deps)
            elif job[0] == "a2a":
                a2a_turn(agent, deps, a2a_kv, *job[1:])
            else:
                print(f"[server] unknown job {job[0]!r}, skipped")
        except Exception:  # noqa: BLE001 — one bad turn must not stop the worker
            traceback.print_exc()
        finally:
            jobs.task_done()


def _deferrer(jobs: queue.Queue, job: tuple, chat: WebChat | None = None):
    """Budget re-check: put the same message back on the queue after the
    wait, with the attempt count, like the Modal budget_recheck."""
    def defer(wait_s: float, attempt: int) -> None:
        if job[0] == "chat":
            again = ("chat", job[1], attempt)
        else:
            again = ("telegram", job[1], job[2], attempt)

        def put():
            if chat is not None and job[0] == "chat":
                chat.turn_queued()
            jobs.put(again)

        timer = threading.Timer(wait_s + 1, put)
        # Like the worker and hourly threads: stopping the server must not
        # wait out a pending re-check (up to 15 min). It is dropped instead;
        # the owner already saw "answering in about N min" and can resend.
        timer.daemon = True
        timer.start()

    return defer


def run_hourly(jobs: queue.Queue) -> None:
    """Queue a scheduled turn at the top of every hour, like the Modal cron."""
    while True:
        now = time.time()
        time.sleep(3600 - now % 3600)
        jobs.put(("hourly",))


def main() -> None:
    import uvicorn

    channel = os.environ.get("CHANNEL", "webchat")
    if channel not in ("webchat", "telegram"):
        raise SystemExit(f"CHANNEL must be webchat or telegram, not {channel!r}")
    chat = WebChat() if channel == "webchat" else None
    password = os.environ.get("WEBCHAT_PASSWORD", "")
    if chat and not password:
        raise SystemExit("[server] no WEBCHAT_PASSWORD configured: set it in .env to use the web chat")
    deps = make_deps(WebChatNotifier(chat) if chat else TelegramNotifier())
    print(f"[server] workspace {VOLUME_PATH}; building the agent...")
    agent = build_agent(deps)
    jobs: queue.Queue = queue.Queue()
    a2a_kv = DictKV()
    threading.Thread(target=run_worker, args=(agent, deps, jobs, chat, a2a_kv), daemon=True, name="turns").start()
    if os.environ.get("HOURLY") == "1":
        threading.Thread(target=run_hourly, args=(jobs,), daemon=True, name="hourly").start()
        print("[server] hourly turn: on")
    else:
        print("[server] hourly turn: off (set HOURLY=1 to turn it on)")
    port = int(os.environ.get("PORT", "8000"))
    if chat:
        print(f"[server] chat: open http://127.0.0.1:{port}/chat in this machine's browser"
              " (password: WEBCHAT_PASSWORD)")
    else:
        print(f"[server] telegram: point the bot's webhook at <tunnel>/telegram (local port {port})")
    a2a_url = os.environ.get("A2A_PUBLIC_URL") or f"http://127.0.0.1:{port}/a2a/"
    print(f"[server] a2a: agent card at {a2a_url}.well-known/agent-card.json")
    visits_dir = local_visits_dir()
    print(f"[server] a2a visits: logged to {visits_dir}")
    uvicorn.run(create_app(deps, jobs.put, chat, password, a2a_kv, a2a_url, save_to(visits_dir)),
                host="127.0.0.1", port=port)
