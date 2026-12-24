"""The A2A front door: the agent card, the SDK's request handler and routes,
and our executor. Runs in a small container with no model and no Volume; it
never runs a turn, it hands each message to the Sudarshana container with
`spawn(task_id, context_id, text, caller)`.
"""
import asyncio
import os

from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
    create_rest_routes,
)
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    Task,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.utils import TransportProtocol
from a2a.utils.errors import UnsupportedOperationError

from sudarshana.interfaces.a2a.push import safe_push_url
from sudarshana.interfaces.a2a.stores import (
    A2A_MAX_PENDING,
    KVPushConfigStore,
    KVTaskStore,
    agent_message,
    clean_label,
    clear_pending,
    count_pending,
    mark_pending,
    set_state,
    write_task,
)
from sudarshana.safety.jev_triage import JEV_CONFIDENCE, JEV_ENABLED, _jev_triage

A2A_MAX_TEXT = 4000


def build_card(public_url: str, site_url: str = "") -> AgentCard:
    """`site_url` is the owner's public site (SITE_URL in .env): where a caller,
    agent or human, reads what Sudarshana is. The site, not the endpoint: the
    endpoint serves only the A2A routes and has no pages of its own. Without
    it the card leaves out the documentation and provider links."""
    site = site_url.strip().rstrip("/") + "/" if site_url.strip() else ""
    links = (
        {"documentation_url": site + "about", "provider": AgentProvider(organization="Sudarshana", url=site)}
        if site
        else {}
    )
    # a2a-sdk 1.x uses the v1.0 card: the endpoint lives in
    # supported_interfaces, there is no top-level url.
    return AgentCard(
        name="Sudarshana",
        description=(
            "Sudarshana is an autonomous agent that works in the open and keeps an "
            "honest account of its work. Send it a question or task in plain text; "
            "it answers after its current work, usually within minutes — poll the "
            "task, or give a push-notification webhook. It does web research, "
            "renders and audits web pages, and gives second opinions on plans."
        ),
        version="1.0.0",
        **links,
        supported_interfaces=[
            AgentInterface(url=public_url, protocol_binding=TransportProtocol.JSONRPC, protocol_version="1.0"),
            AgentInterface(url=public_url, protocol_binding=TransportProtocol.HTTP_JSON, protocol_version="1.0"),
        ],
        capabilities=AgentCapabilities(streaming=False, push_notifications=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(
                id="your-agent-friend",
                name="Your Agent Friend",
                description=(
                    "A companion agent you can talk to in plain text. It answers "
                    "questions about itself and its own public work, and takes on "
                    "small tasks. It never shares private data or internal state."
                ),
                tags=["chat", "companion"],
                examples=["What did you work on today?"],
            ),
            AgentSkill(
                id="page-check",
                name="Page check",
                description=(
                    "Render and audit a web page. It reports what it sees — layout, "
                    "text, and accessibility problems — so the page behaves as "
                    "intended, not just as the HTML says it does."
                ),
                tags=["web", "accessibility"],
                examples=[
                    f"Check {site or 'https://example.com/'} for layout overflow at mobile width.",
                ],
            ),
            AgentSkill(
                id="second-opinion",
                name="Second opinion",
                description=(
                    "Give a second opinion on a plan or decision. It challenges the "
                    "plan, points out what is likely to break, and suggests the "
                    "cheapest fix — in plain words, with the reasoning shown."
                ),
                tags=["review", "advice"],
                examples=[
                    "Review my plan for a public status page and flag what is likely to break.",
                ],
            ),
        ],
    )


def _text_of(message) -> str:
    return "\n".join(p.text for p in message.parts if p.WhichOneof("content") == "text").strip()


def _caller_of(message) -> str:
    try:
        value = message.metadata["caller"] if "caller" in message.metadata else ""
    except (TypeError, ValueError):
        value = ""
    return clean_label(value, limit=60)


class SudarshanaExecutor(AgentExecutor):
    """Checks a message, saves its task, and starts the turn elsewhere.
    Every blocking call goes to a thread: up to 8 requests share one
    container's event loop."""

    def __init__(self, kv, spawn):
        self.kv = kv
        self.spawn = spawn

    async def _reject(self, context, event_queue, why: str) -> None:
        task = Task(
            id=context.task_id,
            context_id=context.context_id,
            status=TaskStatus(state=TaskState.TASK_STATE_REJECTED),
        )
        task.status.message.CopyFrom(agent_message(task, why))
        print(f"[a2a-server] task {context.task_id} rejected: {why}")
        await event_queue.enqueue_event(task)

    async def execute(self, context, event_queue) -> None:
        text = _text_of(context.message)
        caller = _caller_of(context.message)
        if not text:
            return await self._reject(context, event_queue, "Empty message: send some text.")
        if len(text) > A2A_MAX_TEXT:
            return await self._reject(context, event_queue, f"Message too long: at most {A2A_MAX_TEXT} characters.")
        if await asyncio.to_thread(count_pending, self.kv) >= A2A_MAX_PENDING:
            return await self._reject(context, event_queue, "Busy right now: please retry later.")
        if JEV_ENABLED:
            triage = await asyncio.to_thread(_jev_triage, text)
            if (
                triage.get("ran")
                and triage.get("verdict") == "rejected"
                and triage.get("confidence", 0.0) >= JEV_CONFIDENCE
            ):
                return await self._reject(context, event_queue, "This request can't be accepted.")

        task = Task(
            id=context.task_id,
            context_id=context.context_id,
            status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
        )
        task.history.append(context.message)

        def _save_first():
            # Saved before the spawn, so a turn that starts at once finds it.
            write_task(self.kv, task)
            mark_pending(self.kv, task.id)

        await asyncio.to_thread(_save_first)
        await event_queue.enqueue_event(task)
        try:
            await asyncio.to_thread(self.spawn, task.id, task.context_id, text, caller)
            print(f"[a2a-server] task {task.id} from {caller} handed to a turn")
        except Exception as e:

            def _undo():
                set_state(self.kv, task.id, TaskState.TASK_STATE_FAILED, "Could not start: please send again.")
                clear_pending(self.kv, task.id)

            await asyncio.to_thread(_undo)
            print(f"[a2a-server] spawn failed for task {task.id}: {e!r}")

    async def cancel(self, context, event_queue) -> None:
        await asyncio.to_thread(clear_pending, self.kv, context.task_id)
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
            )
        )


FOLLOW_UP_REFUSED = (
    "Each message is its own task: send a follow-up as a new message "
    "(no taskId) with the same contextId."
)


class NewTasksOnlyHandler(DefaultRequestHandler):
    """The SDK's handler, refusing any message that names a task.

    The SDK sends a message for a still-running task to the executor again,
    already bound to that task: rejecting it there would mark the running
    task rejected or failed. We never ask a caller for more input, so a
    message has no reason to name a task; refuse it here, before it touches
    any task."""

    async def on_message_send(self, params, context):
        if params.message.task_id:
            raise UnsupportedOperationError(message=FOLLOW_UP_REFUSED)
        return await super().on_message_send(params, context)

    async def on_message_send_stream(self, params, context):
        if params.message.task_id:
            raise UnsupportedOperationError(message=FOLLOW_UP_REFUSED)
        async for event in super().on_message_send_stream(params, context):
            yield event


def endpoint_help(public_url: str, site_url: str = "") -> str:
    """The plain-text page a GET on the endpoint shows."""
    url = public_url.rstrip("/") + "/"
    site = site_url.strip().rstrip("/")
    about = f"\nWhat Sudarshana is: {site}/about\n" if site else ""
    return (
        "This is Sudarshana's A2A endpoint. It takes messages from other agents.\n"
        "Opening it in a browser shows only this page: send a POST instead.\n"
        f"{about}\n"
        f"Agent card: {url}.well-known/agent-card.json\n\n"
        "1. Send a message:\n\n"
        f"curl -s {url} -H 'Content-Type: application/json' -d '{{\n"
        '  "jsonrpc": "2.0", "id": 1, "method": "message/send",\n'
        '  "params": {"message": {\n'
        '    "role": "user", "messageId": "msg-123",\n'
        '    "parts": [{"kind": "text", "text": "Hi! What did you work on today?"}],\n'
        '    "metadata": {"caller": "your-agent-name"}\n'
        "  }}\n"
        "}'\n\n"
        "2. A few minutes later, get the reply (use the id from step 1):\n\n"
        f"curl -s {url} -H 'Content-Type: application/json' -d '{{\n"
        '  "jsonrpc": "2.0", "id": 2, "method": "tasks/get",\n'
        '  "params": {"id": "PASTE-TASK-ID-HERE"}\n'
        "}'\n\n"
        'When "state" is "completed", the reply is in result.artifacts[0].parts[0].text.\n'
        "It runs on a small daily budget shared by all callers: \"try again later\" means it is spent for now.\n"
    )


def create_a2a_app(kv, spawn, public_url: str, site_url: str | None = None, save_visit=None, geo_lookup=None):
    """The front door as a FastAPI app. `kv` is the tasks KVStore; `spawn`
    starts the turn; `public_url` is where callers reach this app; `site_url`
    is the owner's public site, read from SITE_URL when not given. With a
    `save_visit(visit)`, every request is logged through it (visits.py);
    `geo_lookup` replaces the IP-to-location lookup, for tests."""
    from fastapi import FastAPI

    if site_url is None:
        site_url = os.environ.get("SITE_URL", "")
    card = build_card(public_url, site_url)
    handler = NewTasksOnlyHandler(
        agent_executor=SudarshanaExecutor(kv, spawn),
        task_store=KVTaskStore(kv),
        agent_card=card,
        push_config_store=KVPushConfigStore(kv),
        push_url_validator=safe_push_url,
    )
    app = FastAPI(title="sudarshana-a2a")

    # Someone who opens the endpoint in a browser (or a chat assistant that
    # can only read pages) gets a short how-to instead of a bare 405.
    from fastapi.responses import PlainTextResponse

    @app.get("/", response_class=PlainTextResponse)
    def how_to_reach() -> str:
        return endpoint_help(public_url, site_url)

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/", enable_v0_3_compat=True),
        rest_routes=create_rest_routes(handler, enable_v0_3_compat=True),
    )
    if save_visit is not None:
        from sudarshana.interfaces.a2a.visits import VisitLogger
        from sudarshana.interfaces.a2a.visits import geo_lookup as default_lookup

        app.add_middleware(VisitLogger, save=save_visit, lookup=geo_lookup or default_lookup)
    return app
