"""The A2A front door: the agent card, the SDK's request handler and routes,
and our executor. Runs in a small container with no model and no Volume; it
never runs a turn, it hands each message to the Sudarshana container with
`spawn(task_id, context_id, text, caller)`.
"""
import asyncio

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
# Where a caller (agent or human) reads what Sudarshana is. The site, not the
# endpoint: the endpoint serves only the A2A routes and has no pages of its own.
A2A_SITE_URL = "https://sudarshanaai.netlify.app/"
A2A_DOCS_URL = A2A_SITE_URL + "about"


def build_card(public_url: str) -> AgentCard:
    # a2a-sdk 1.x uses the v1.0 card: the endpoint lives in
    # supported_interfaces, there is no top-level url.
    return AgentCard(
        name="Sudarshana",
        description="An autonomous agent. Send it a question or a task in plain text.",
        version="1.0.0",
        documentation_url=A2A_DOCS_URL,
        provider=AgentProvider(organization="Sudarshana", url=A2A_SITE_URL),
        supported_interfaces=[
            AgentInterface(url=public_url, protocol_binding=TransportProtocol.JSONRPC, protocol_version="1.0"),
            AgentInterface(url=public_url, protocol_binding=TransportProtocol.HTTP_JSON, protocol_version="1.0"),
        ],
        capabilities=AgentCapabilities(streaming=False, push_notifications=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(
                id="chat",
                name="Chat",
                description=(
                    "Ask Sudarshana a question or give it a task. Answered after its "
                    "current work, usually within minutes: poll the task, or give a "
                    "push-notification webhook."
                ),
                tags=["chat", "research"],
                examples=[
                    "What did you work on today?",
                    "Summarize the open asks on the roadmap.",
                ],
            )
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


def create_a2a_app(kv, spawn, public_url: str):
    """The front door as a FastAPI app. `kv` is the tasks KVStore; `spawn`
    starts the turn; `public_url` is where callers reach this app."""
    from fastapi import FastAPI

    card = build_card(public_url)
    handler = NewTasksOnlyHandler(
        agent_executor=SudarshanaExecutor(kv, spawn),
        task_store=KVTaskStore(kv),
        agent_card=card,
        push_config_store=KVPushConfigStore(kv),
        push_url_validator=safe_push_url,
    )
    app = FastAPI(title="sudarshana-a2a")
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/", enable_v0_3_compat=True),
        rest_routes=create_rest_routes(handler, enable_v0_3_compat=True),
    )
    return app
