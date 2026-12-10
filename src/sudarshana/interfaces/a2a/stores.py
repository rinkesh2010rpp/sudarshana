"""What the A2A front door and the A2A turn share: tasks, webhook settings
and pending markers, all in one KVStore (a named modal.Dict on Modal).

Keys:
  task:<id>     the Task, as proto JSON
  push:<id>     the caller's webhook configs for that task, as a JSON list
  pending:<id>  the last time something happened to an unfinished task

The two store classes follow the SDK's interfaces exactly, because the SDK's
request handler calls them. The KVStore calls block, so every method hands
them to a thread: one container serves several requests at once.
"""
import asyncio
import json
import re
import time

from a2a.server.tasks import PushNotificationConfigStore, TaskStore
from a2a.server.tasks.push_notification_config_store import (
    normalize_push_notification_config,
)
from a2a.types.a2a_pb2 import (
    Artifact,
    ListTasksResponse,
    Message,
    Part,
    Role,
    Task,
    TaskPushNotificationConfig,
    TaskState,
)
from google.protobuf.json_format import MessageToJson, Parse
from google.protobuf.timestamp_pb2 import Timestamp

A2A_TASKS_DICT_NAME = "sudarshana-a2a-tasks"
# A marker untouched for this long belongs to a turn that died. It is
# measured from the last touch: a turn runs up to 25 min (the container
# timeout). A long queue can still outlast it; the caller then sees "failed"
# and sends again (spec 5.4).
A2A_STALE_S = 3600
A2A_MAX_PENDING = 5

FINAL_STATES = {
    TaskState.TASK_STATE_COMPLETED,
    TaskState.TASK_STATE_FAILED,
    TaskState.TASK_STATE_CANCELED,
    TaskState.TASK_STATE_REJECTED,
}

_LABEL_DROP = re.compile(r"[^\w .-]")


def clean_label(value, limit: int = 60, default: str = "unknown agent") -> str:
    """A caller-chosen name or id made safe for the prompt frame and Telegram:
    letters, digits, space, '.', '_' and '-' only, one line, at most `limit`."""
    text = _LABEL_DROP.sub("", str(value or "")).strip()[:limit].strip()
    return text or default


# --- tasks -------------------------------------------------------------------


def _task_key(task_id: str) -> str:
    return f"task:{task_id}"


def read_task(kv, task_id: str) -> Task | None:
    raw = kv.get(_task_key(task_id))
    return Parse(raw, Task()) if raw else None


def write_task(kv, task: Task) -> None:
    kv[_task_key(task.id)] = MessageToJson(task)


def _now() -> Timestamp:
    ts = Timestamp()
    ts.GetCurrentTime()
    return ts


def agent_message(task: Task, text: str) -> Message:
    return Message(
        message_id=f"{task.id}-status-{time.time_ns()}",
        context_id=task.context_id,
        task_id=task.id,
        role=Role.ROLE_AGENT,
        parts=[Part(text=text)],
    )


def set_state(kv, task_id: str, state, text: str = "") -> Task | None:
    """Move a stored task to `state`, with an optional status message.
    Returns the new task, or None if it is gone."""
    task = read_task(kv, task_id)
    if task is None:
        return None
    task.status.state = state
    task.status.timestamp.CopyFrom(_now())
    task.status.ClearField("message")
    if text:
        task.status.message.CopyFrom(agent_message(task, text))
    write_task(kv, task)
    return task


def complete(kv, task_id: str, reply: str) -> Task | None:
    """The turn's reply as the task's one artifact; state COMPLETED."""
    task = read_task(kv, task_id)
    if task is None:
        return None
    del task.artifacts[:]
    task.artifacts.append(Artifact(artifact_id=f"{task_id}-reply", name="reply", parts=[Part(text=reply)]))
    task.status.state = TaskState.TASK_STATE_COMPLETED
    task.status.timestamp.CopyFrom(_now())
    task.status.ClearField("message")
    write_task(kv, task)
    return task


class KVTaskStore(TaskStore):
    """The SDK's TaskStore over the KVStore. No auth, so no owners: anyone
    with a task id (a UUID) can read that task, and list() shows nothing."""

    def __init__(self, kv):
        self.kv = kv

    async def save(self, task, context=None) -> None:
        await asyncio.to_thread(write_task, self.kv, task)

    async def get(self, task_id, context=None):
        return await asyncio.to_thread(read_task, self.kv, task_id)

    async def list(self, params, context=None) -> ListTasksResponse:
        # Never list: it would hand every conversation to anyone who asks.
        return ListTasksResponse()

    async def delete(self, task_id, context=None) -> None:
        def _delete():
            try:
                del self.kv[_task_key(task_id)]
            except KeyError:
                pass

        await asyncio.to_thread(_delete)


# --- webhook settings --------------------------------------------------------


def _push_key(task_id: str) -> str:
    return f"push:{task_id}"


def read_push_configs(kv, task_id: str) -> list[TaskPushNotificationConfig]:
    raw = kv.get(_push_key(task_id)) or "[]"
    return [Parse(item, TaskPushNotificationConfig()) for item in json.loads(raw)]


def _write_push_configs(kv, task_id: str, configs) -> None:
    kv[_push_key(task_id)] = json.dumps([MessageToJson(c) for c in configs])


class KVPushConfigStore(PushNotificationConfigStore):
    """The SDK's push-config store over the KVStore. One caller per task in
    practice, so configs are not split by owner."""

    def __init__(self, kv):
        self.kv = kv

    async def set_info(self, task_id, notification_config, context=None):
        config = normalize_push_notification_config(task_id, notification_config)

        def _set():
            configs = [c for c in read_push_configs(self.kv, task_id) if c.id != config.id]
            configs.append(config)
            _write_push_configs(self.kv, task_id, configs)

        await asyncio.to_thread(_set)
        return config

    async def get_info(self, task_id, context=None):
        return await asyncio.to_thread(read_push_configs, self.kv, task_id)

    async def get_info_for_dispatch(self, task_id):
        return await asyncio.to_thread(read_push_configs, self.kv, task_id)

    async def delete_info(self, task_id, context=None, config_id=None) -> None:
        def _delete():
            configs = read_push_configs(self.kv, task_id)
            keep = [] if config_id is None else [c for c in configs if c.id != config_id]
            _write_push_configs(self.kv, task_id, keep)

        await asyncio.to_thread(_delete)


# --- pending markers ---------------------------------------------------------
# One key per unfinished task, not one counter: separate keys can't lose an
# update between containers, and a dead turn's marker simply ages out.


def _pending_key(task_id: str) -> str:
    return f"pending:{task_id}"


def mark_pending(kv, task_id: str) -> None:
    """Set or refresh the marker to now."""
    kv[_pending_key(task_id)] = time.time()


def clear_pending(kv, task_id: str) -> None:
    try:
        del kv[_pending_key(task_id)]
    except KeyError:
        pass


def count_pending(kv, now: float | None = None) -> int:
    """How many tasks are still waiting for a turn or in one, cleaning up on
    the way:
    - a marker whose task is gone or already final (a cancel written by the
      SDK, say) is deleted and not counted;
    - a marker older than A2A_STALE_S belongs to a turn that died: its task
      becomes FAILED and the marker is deleted.
    A small overcount is fine; it never lasts longer than A2A_STALE_S."""
    now = time.time() if now is None else now
    count = 0
    for key in [k for k in kv.keys() if str(k).startswith("pending:")]:
        task_id = str(key)[len("pending:"):]
        touched = kv.get(key)
        if touched is None:
            continue
        task = read_task(kv, task_id)
        if task is None or task.status.state in FINAL_STATES:
            clear_pending(kv, task_id)
            continue
        if now - float(touched) > A2A_STALE_S:
            set_state(kv, task_id, TaskState.TASK_STATE_FAILED, "The turn did not finish. Please send the message again.")
            clear_pending(kv, task_id)
            print(f"[a2a-server] task {task_id} marked failed: no progress for {now - float(touched):.0f}s")
            continue
        count += 1
    return count
