"""One turn for an A2A message: the steps around run_turn.

The third trigger, next to hourly (core/turns.py) and Telegram
(interfaces/telegram/turn.py): the same agent and thread, but the reply goes
back to the calling agent through its task, and the owner gets a short
update. Runs one at a time in the Sudarshana container, like the others.
"""
import time

from a2a.types.a2a_pb2 import TaskState

from sudarshana.core import budget
from sudarshana.core.agent import _take_reset_note, run_turn
from sudarshana.core.config import OWNER_NAME
from sudarshana.core.dedup import is_seen, mark_seen
from sudarshana.interfaces.a2a.push import send_push
from sudarshana.interfaces.a2a.stores import (
    clean_label,
    clear_pending,
    complete,
    mark_pending,
    read_push_configs,
    read_task,
    set_state,
)
from sudarshana.memory.status import _status_turn_end, _status_turn_start

A2A_RUN_SCOPE = "seen:a2a-run"
A2A_RUN_WINDOW = 200
NOT_FINISHED = "The turn did not finish. Please send the message again."


def _already_ran(claims, task_id: str) -> bool:
    """The dedup gate, as Telegram's "run" gate: turns run one at a time, so
    read-then-write here can't interleave. A store error fails open (one
    extra turn beats a lost message)."""
    try:
        if is_seen(claims, A2A_RUN_SCOPE, task_id):
            return True
        mark_seen(claims, A2A_RUN_SCOPE, task_id, A2A_RUN_WINDOW)
    except Exception as e:  # noqa: BLE001
        print(f"[a2a-turn] dedup store failed: {e!r} — continuing")
    return False


def frame(text: str, caller: str, context_id: str) -> str:
    """What the model sees. `caller` and `context_id` are already cleaned
    (stores.clean_label), so they can't break out of the bracket line."""
    return (
        f"[A2A request from {caller}, context {context_id[:8]}. Your reply is "
        f"sent to that agent, not to {OWNER_NAME}.]\n{text}"
    )


def a2a_turn(agent, deps, kv, task_id: str, context_id: str, text: str, caller: str) -> None:
    """`kv` is the A2A tasks store. `caller` and `context_id` come cleaned
    from the front door."""
    caller = clean_label(caller)
    context_id = clean_label(context_id, default="none")

    if _already_ran(deps.claims_kv, task_id):
        print(f"[a2a-turn] duplicate task {task_id} — no turn started")
        return

    # Still wanted? Not if it was canceled, failed as stuck, or expired.
    task = read_task(kv, task_id)
    if task is None or task.status.state != TaskState.TASK_STATE_WORKING:
        clear_pending(kv, task_id)
        print(f"[a2a-turn] task {task_id} is no longer working — skipped")
        return

    # Spend budget: other agents share the public tank. No waiting and no
    # re-check: the caller is told when to send again. The owner isn't
    # messaged for each one; /control lists them.
    d = budget.check(deps, "a2a")
    if d.action != "allow":
        refused = set_state(kv, task_id, TaskState.TASK_STATE_REJECTED, budget.busy_text(d))
        clear_pending(kv, task_id)
        budget.note(deps, "a2a", d, "told to send again later")
        deps.storage.commit()
        if refused is not None:
            _push(kv, refused)
        return

    mark_pending(kv, task_id)  # the stuck-task clock restarts from here
    started = time.monotonic()
    print(f"[timing] a2a turn started: task {task_id} from {caller}")
    turn_key = _status_turn_start(deps, "running-a2a")
    outcome, owner_note, final = "crashed", NOT_FINISHED, None
    try:
        # Not owner-facing: a checkpoint-reset note must not go to the caller.
        # It is taken below and goes to the owner in the Telegram update.
        result = run_turn(agent, frame(text, caller, context_id), "a2a", turn_key, owner_facing=False)
        outcome = result.outcome
        # Write only if nobody canceled or failed it during the turn.
        current = read_task(kv, task_id)
        if current is None or current.status.state != TaskState.TASK_STATE_WORKING:
            owner_note = f"(dropped: task was {_state_name(current)}) {result.reply}"
        elif outcome == "done":
            final = complete(kv, task_id, result.reply)
            owner_note = result.reply
        else:
            # A crash or step-limit report is for the owner, not the caller.
            final = set_state(kv, task_id, TaskState.TASK_STATE_FAILED, NOT_FINISHED)
            owner_note = f"failed: {result.reply}"
    except Exception as e:
        final = set_state(kv, task_id, TaskState.TASK_STATE_FAILED, NOT_FINISHED)
        owner_note = f"failed: {type(e).__name__}: {str(e)[:200]}"
        raise
    finally:
        clear_pending(kv, task_id)
        if final is not None:
            _push(kv, final)
        limit = 300 if outcome == "done" else 1500
        # Never cut: the owner hears about a reset only once, here.
        reset_note = _take_reset_note(deps.checkpoints)
        deps.owner_notifier.send(f'🤝 A2A from {caller}: "{text[:200]}" → {owner_note[:limit]}{reset_note}')
        print(f"[timing] a2a turn finished in {time.monotonic() - started:.1f}s")
        _status_turn_end(deps, turn_key, outcome, "a2a turn finished")
        deps.storage.commit()


def _push(kv, task) -> None:
    try:
        send_push(task, read_push_configs(kv, task.id))
    except Exception as e:  # noqa: BLE001 — best effort
        print(f"[a2a-turn] push failed: {e!r}")


def _state_name(task) -> str:
    if task is None:
        return "gone"
    return TaskState.Name(task.status.state).removeprefix("TASK_STATE_").lower()
