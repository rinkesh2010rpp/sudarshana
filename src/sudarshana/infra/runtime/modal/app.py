"""
Sudarshana — a message- and schedule-triggered agent with unsandboxed
shell + git access to its own repo.

Telegram posts to a Modal webhook — its own lightweight function, not a
method — which verifies the sender, drops updates it has already seen
(Telegram resends anything it thinks timed out), spawns the real work and
returns immediately, and runs the message through a LangChain "deep
agent": a model with write_todos plus a LocalShellBackend rooted at a
persistent Modal Volume (file tools + execute).

Continuity comes from files the agent maintains on the Volume:
VISION.md, memory/roadmap.json, actions/<id>.md, logs/<date>.md.
Every turn (Telegram and scheduled) also runs on one checkpointed
conversation thread (SqliteSaver on the Volume) that keeps the full
history — tool calls and results included — and is condensed by
deepagents' built-in summarization when it nears the context limit.

Delivery is handled by Python, not a model tool call (which the model
sometimes forgot): run_turn returns the agent's final message, the caller
sends it (a Telegram turn back to Telegram, an hourly turn to the owner's
notifier), and the full message trace is printed to the modal logs.

External A2A agents (find, register, call at runtime) come from the
a2a-hotplug package; the owner controls them with /agents in their chat.
The web endpoints share the app: telegram-webhook (Telegram's door),
status-api (read-only turn status), inbox-api (the visitor inbox),
control-api (`/control`) and a2a (Sudarshana as an A2A agent: other agents'
messages become turns, interfaces/a2a/). See README.md.

This file is wiring only: Modal decorators, the image, and make_deps().
The agent is built once per container in Sudarshana.setup() (build_agent
in core/agent.py); process_message (spawned by telegram_webhook) and
hourly_checkin hand each turn to telegram_turn / hourly_turn
(interfaces/telegram/turn.py, core/turns.py), which any runtime can call.
hourly_trigger is a bare wrapper because Modal only accepts schedule= on @app.function(), not @modal.method(). Change the
hourly behaviour via HOURLY_TASK / the prompt, not code.

    cd src
    modal serve -m sudarshana.infra.runtime.modal.app     # temporary URL
    modal deploy -m sudarshana.infra.runtime.modal.app    # stable URL
    python scripts/set_webhook.py <printed-url>
"""

from pathlib import Path

import modal

from sudarshana.core.agent import CHECKPOINT_DB_PATH, build_agent
from sudarshana.core.config import VOLUME_PATH
from sudarshana.core.deps import Deps
from sudarshana.core.turns import hourly_turn
from sudarshana.infra.storage.modal.kv import modal_kv
from sudarshana.infra.storage.modal.volume import ModalStorage, volume
from sudarshana.infra.storage.sqlite.checkpoints import SqliteCheckpoints
from sudarshana.integrations.a2a import A2A_DICT_NAME
from sudarshana.interfaces.a2a.server import create_a2a_app
from sudarshana.interfaces.a2a.stores import A2A_TASKS_DICT_NAME
from sudarshana.interfaces.a2a.turn import a2a_turn
from sudarshana.interfaces.a2a.visits import A2A_VISITS_VOLUME_NAME, save_to
from sudarshana.interfaces.http.control import create_control_app
from sudarshana.interfaces.http.inbox import create_inbox_app
from sudarshana.interfaces.http.status import create_status_app
from sudarshana.interfaces.telegram.send import TelegramNotifier
from sudarshana.interfaces.telegram.turn import telegram_turn
from sudarshana.interfaces.telegram.webhook import TELEGRAM_CLAIM_DICT_NAME, handle_update
from sudarshana.memory.status import STATUS_DICT_NAME

app = modal.App("sudarshana")


def _require_env_file() -> None:
    """Stop a deploy that has no .env. Secret.from_dotenv() quietly returns an
    empty secret then, and the app goes live with no keys (2026-12-05 and
    2026-12-18). Same lookup as from_dotenv(): the current folder upward.
    Skipped in the running container, which uses the deployed secret."""
    if not modal.is_local():
        return
    from dotenv import dotenv_values, find_dotenv

    path = find_dotenv(".env", usecwd=True)
    if not path or not dotenv_values(path):
        raise RuntimeError(
            "No .env with values found from the current folder upward. Deploying "
            "without it would replace the live app's secrets with empty ones."
        )


_require_env_file()

# The repo root: app.py sits in src/sudarshana/infra/runtime/modal/.
REPO_ROOT = Path(__file__).resolve().parents[5]

image = (
    modal.Image.debian_slim()
    .apt_install("git", "curl", "gnupg", "ca-certificates", "gh")
    # One package list for every runtime (Modal, local, the server runtime).
    # A separate list here drifted: a version bump in requirements.txt alone
    # never reached production.
    .pip_install_from_requirements(str(REPO_ROOT / "requirements.txt"))
    # Last, so editing the script doesn't reinstall the packages above.
    # Not /tmp: copying a file there breaks that folder's permissions, and apt needs it.
    .add_local_file(Path(__file__).parent / "image_setup.sh", "/opt/image_setup.sh", copy=True)
    .run_commands("bash /opt/image_setup.sh")
)


def make_deps() -> Deps:
    """The real ports, built once per container and passed explicitly.
    Every handle is lazy, so building them costs no round trip."""
    return Deps(
        storage=ModalStorage(volume, VOLUME_PATH),
        checkpoints=SqliteCheckpoints(CHECKPOINT_DB_PATH),
        status_kv=modal_kv(STATUS_DICT_NAME),
        claims_kv=modal_kv(TELEGRAM_CLAIM_DICT_NAME),
        a2a_kv=modal_kv(A2A_DICT_NAME),
        owner_notifier=TelegramNotifier(),
    )


@app.cls(
    image=image,
    secrets=[modal.Secret.from_dotenv()],
    volumes={VOLUME_PATH: volume},
    # Room for a couple of slow reasoning calls (up to 600s each) in one turn.
    timeout=1500,
    # One container, so hourly/Telegram turns queue instead of running
    # side by side and clobbering each other's writes to state.md and the log.
    max_containers=1,
)
class Sudarshana:
    @modal.enter()
    def setup(self):
        # Runs once per container start; self.agent is reused by every
        # turn this container handles afterward.
        self.deps = make_deps()
        self.agent = build_agent(self.deps)

    @modal.method()
    def process_message(self, text: str, update_id: int | None = None, attempt: int = 0):
        telegram_turn(
            self.agent, self.deps, text, update_id,
            defer=lambda wait_s, n: budget_recheck.spawn(text, update_id, wait_s, n),
            attempt=attempt,
        )

    @modal.method()
    def hourly_checkin(self):
        hourly_turn(self.agent, self.deps)

    @modal.method()
    def a2a_message(self, task_id: str, context_id: str, text: str, caller: str):
        a2a_turn(self.agent, self.deps, modal_kv(A2A_TASKS_DICT_NAME), task_id, context_id, text, caller)


# --- Telegram intake ---------------------------------------------------------
# The webhook lives OUTSIDE the Sudarshana class on purpose. As a method it
# shared the class's single container (max_containers=1), so a delivery that
# arrived mid-turn waited out the whole turn; Telegram gave up on the HTTP
# request and resent the update, and each resend started another turn — one
# message became four identical turns on 2026-11-11. Here it mounts no Volume,
# never touches the model, and answers in milliseconds; the container limit
# stays on the class, where the turns are.
#
# The label is pinned to the slug the old method endpoint had — the URL
# Telegram is already registered against (`getWebhookInfo` on 2026-11-11:
# https://rinkesh2010rpp--sudarshana-sudarshana-telegram-webhook.modal.run,
# last error "Read timeout expired" at 21:14 PST, mid-turn). A clean rename is
# a separate change that must include re-running scripts/set_webhook.py; until
# then this doubled name is what keeps messages from 404ing after deploy.
TELEGRAM_WEBHOOK_LABEL = "sudarshana-sudarshana-telegram-webhook"

from fastapi import Header  # noqa: E402


@app.function(
    image=image,
    secrets=[modal.Secret.from_dotenv()],
    # Short: this function's whole job is to ack and spawn.
    timeout=60,
    # Unbounded, a burst of retries from Telegram would each spin up a
    # full-image container. Four acks at a time is far more than this needs.
    max_containers=4,
)
@modal.fastapi_endpoint(method="POST", label=TELEGRAM_WEBHOOK_LABEL)
def telegram_webhook(
    payload: dict,
    x_telegram_bot_api_secret_token: str = Header(default=""),
):
    """Telegram's door. The checks, dedup and error policy are in
    interfaces/telegram/webhook.py (handle_update)."""
    return handle_update(
        make_deps(),
        payload,
        x_telegram_bot_api_secret_token,
        lambda text, update_id: Sudarshana().process_message.spawn(text, update_id),
    )


@app.function(image=image)
@modal.asgi_app(label="status-api")
def status_api():
    """status-center tier 1: read-only /api/status + /api/events. The app is interfaces/http/status.py."""
    return create_status_app(make_deps())


@app.function(image=image, volumes={VOLUME_PATH: volume}, secrets=[modal.Secret.from_dotenv()])
@modal.asgi_app(label="inbox-api")
def inbox_api():
    """Visitor inbox endpoint. The app is interfaces/http/inbox.py."""
    return create_inbox_app(make_deps())


def _control_secret() -> modal.Secret:
    # Only the owner allowlist, not the whole .env: control-api is public-facing
    # and needs none of the API keys. Same .env lookup as Secret.from_dotenv()
    # (cwd only). In the container the deployed secret is used, so skip the read.
    if not modal.is_local():
        return modal.Secret.from_dict({})
    from dotenv import dotenv_values, find_dotenv

    email = dotenv_values(find_dotenv(".env", usecwd=True)).get("CONTROL_OWNER_EMAIL") or ""
    return modal.Secret.from_dict({"CONTROL_OWNER_EMAIL": email})


@app.function(
    image=image,
    volumes={VOLUME_PATH: volume},
    secrets=[_control_secret()],
    # His call, 11-09: no always-on container, and stay warm at most 2 minutes
    # after a visit. Costs pennies (~$0.40/mo at five visits a day) and buys
    # back the ~4.7 s cold start for the second and later loads of a session.
    scaledown_window=120,
)
# Without this every container answers one request at a time, so the panel's
# four parallel calls serialise — or each boot its own cold container, which
# made the round trips below invisible in practice. Read-only handlers, so 8
# concurrent inputs is safe; it is what lets one warm container serve a burst.
@modal.concurrent(max_inputs=8)
@modal.asgi_app(label="control-api")
def control_api():
    """Private control endpoint: read-only view over the agent's own files. The app is interfaces/http/control.py."""
    return create_control_app(make_deps())


# --- A2A intake --------------------------------------------------------------
# Sudarshana as an A2A agent. Like the Telegram webhook, the front door lives
# outside the Sudarshana class: no model, no sudarshana-files Volume (only the
# visits one below), answers in milliseconds,
# and spawns the turn into the single Sudarshana container. Tasks, webhook
# settings and pending markers are in the sudarshana-a2a-tasks Dict.
A2A_LABEL = "a2a"
# Who visits the front door (interfaces/a2a/visits.py): one JSON file per
# visit, on a Volume of its own, so the public endpoint never mounts
# sudarshana-files. Version 2 is the Volume backend built for many files.
A2A_VISITS_PATH = "/visits"
a2a_visits_volume = modal.Volume.from_name(A2A_VISITS_VOLUME_NAME, create_if_missing=True, version=2)
# Where callers reach the front door; the agent card advertises it. It is
# this function's own Modal URL (in your workspace), unless A2A_PUBLIC_URL in
# .env says otherwise. SITE_URL is the owner's public site, linked from the card.
A2A_SECRET_KEYS = (
    "OPENROUTER_API_KEY", "JEV_INBOX_TRIAGE", "JEV_CONFIDENCE", "JEV_TIMEOUT_S", "A2A_PUBLIC_URL", "SITE_URL",
)


def _a2a_secret() -> modal.Secret:
    # Only what the front door needs (Jev triage and its own URL), not the
    # whole .env: it is public. Same .env lookup as _control_secret.
    if not modal.is_local():
        return modal.Secret.from_dict({})
    from dotenv import dotenv_values, find_dotenv

    env = dotenv_values(find_dotenv(".env", usecwd=True))
    return modal.Secret.from_dict({k: env[k] for k in A2A_SECRET_KEYS if env.get(k)})


@app.function(
    image=image,
    secrets=[_a2a_secret()],
    volumes={A2A_VISITS_PATH: a2a_visits_volume},
    timeout=60,
    # Unbounded, a burst would each spin up a full-image container.
    max_containers=2,
    scaledown_window=120,
)
# Handlers send blocking work to threads (stores, Jev), so one container can
# serve several requests at once.
@modal.concurrent(max_inputs=8)
@modal.asgi_app(label=A2A_LABEL)
def a2a_api():
    """Sudarshana's A2A endpoint. The app is interfaces/a2a/server.py."""
    import os

    public_url = os.environ.get("A2A_PUBLIC_URL") or a2a_api.get_web_url()
    return create_a2a_app(
        modal_kv(A2A_TASKS_DICT_NAME),
        lambda task_id, context_id, text, caller: Sudarshana().a2a_message.spawn(task_id, context_id, text, caller),
        public_url.rstrip("/") + "/",
        # Who visits, with ?src= or IP and location (interfaces/a2a/visits.py).
        save_visit=save_to(A2A_VISITS_PATH, a2a_visits_volume.commit),
    )


@app.function(
    image=image,
    # The longest owner wait is 900 s (core/budget.py MAX_WAIT_S).
    timeout=1200,
)
def budget_recheck(text: str, update_id: int | None, wait_s: float, attempt: int):
    """Bring a budget-throttled message back after its wait. Waits here, in
    a small container of its own, never in the turn container: that one is
    the only one (max_containers=1), so sleeping there would hold up every
    other turn."""
    import time

    time.sleep(max(0.0, wait_s) + 5)
    Sudarshana().process_message.spawn(text, update_id, attempt)


@app.function(
    image=image,
    # spawn() returns once the call is queued, so a short timeout is enough.
    timeout=60,
    # Hourly: on OpenRouter every turn costs money. It ran every 30 minutes
    # only while the main model was a self-hosted GPU, paid for busy or idle.
    schedule=modal.Cron("0 * * * *"),
)
def hourly_trigger():
    # Bare cron wrapper — schedule= isn't allowed on @modal.method().
    # spawn(), not remote(): a blocking wrapper sat for the whole run, and
    # when Modal preempted it the retry started a second, overlapping run.
    Sudarshana().hourly_checkin.spawn()
