"""Sudarshana's spend budget: which tank each turn uses, and charging the
real cost of every model call to it.

The tanks themselves (refill, cap, overflow, the allow / throttle / block
answer) are sudarshana.tanks; this file is the hookup and the owner's
settings. Spec: src/sudarshana/tanks/SPEC.md.

Owner's settings, 2026-12-06: own work (scheduled turns + the owner's
messages) refills $0.90/day, visitors and A2A $0.60/day, overflow to a $3.40 spare.
That holds spending to $50 in any 30 days; the $50 limit on the OpenRouter
key is the hard wall behind it. The agent never edits these.
"""
import json
import math
import os
import time
from dataclasses import replace
from datetime import datetime, timedelta

from sudarshana.core.config import OWNER_TIMEZONE
from sudarshana.tanks import Decision, JsonFileStore, Tank, Tanks

TANKS = {
    "own": Tank(rate_per_day=0.90, cap=1.00, overflow_to="spare"),
    # A2A requests from other agents, and visitors once they get turns.
    "public": Tank(rate_per_day=0.60, cap=0.60, overflow_to="spare"),
    "spare": Tank(rate_per_day=0.0, cap=3.40),
}
# Which tank a turn's trigger spends from, and how long it may wait.
TANK_FOR_TRIGGER = {"hourly": "own", "telegram": "own", "chat": "own", "a2a": "public"}
MAX_WAIT_S = {"hourly": 0, "telegram": 900, "chat": 900, "a2a": 0}
# A scheduled turn leaves this much in the tank for the owner's messages.
# Without it, frequent turns keep the tank near $0: replaying 11-07..12-06 at
# one every 30 min, 41 of the owner's 72 messages had to wait. With it, none did.
RESERVE = {"hourly": 0.20}
# A throttled message is re-checked at most this many times before the
# owner is told to try later (another turn can charge during the wait).
MAX_RECHECKS = 3

BUDGET_DIR = "budget"
EVENTS_KEEP = 200

_TANKS: dict[str, Tanks] = {}


def tanks_path(root: str) -> str:
    return os.path.join(root, BUDGET_DIR, "tanks.json")


def tanks_for(root: str) -> Tanks:
    """One engine per workspace, so its in-process lock covers every turn."""
    if root not in _TANKS:
        _TANKS[root] = Tanks(TANKS, JsonFileStore(tanks_path(root)))
    return _TANKS[root]


def check(deps, trigger: str) -> Decision:
    tank = TANK_FOR_TRIGGER[trigger]
    d = tanks_for(deps.storage.root).check(tank, MAX_WAIT_S[trigger])
    short = RESERVE.get(trigger, 0.0) - d.level
    if d.action == "allow" and short > 0:
        return replace(d, action="block", wait_s=short / TANKS[tank].rate_per_s)
    return d


def call_cost(response) -> float:
    """What OpenRouter charged for one call (response_metadata.cost); 0 for
    a self-hosted reply, which reports none."""
    try:
        msg = getattr(response.generations[0][0], "message", None)
        cost = (getattr(msg, "response_metadata", None) or {}).get("cost")
        cost = float(cost) if cost is not None else 0.0
    except (IndexError, AttributeError, TypeError, ValueError):
        return 0.0
    return cost if cost > 0 else 0.0


def build_charger(deps, trigger: str):
    """A callback that charges each model call of a turn (main agent,
    sub-agents, summaries) to the turn's tank, and commits right away so a
    turn that dies still keeps its charges."""
    from langchain_core.callbacks import BaseCallbackHandler

    tank = TANK_FOR_TRIGGER.get(trigger, "own")

    class _Charger(BaseCallbackHandler):
        def on_llm_end(self, response, **kwargs):
            try:
                cost = call_cost(response)
                if cost <= 0:
                    return
                level = tanks_for(deps.storage.root).charge(tank, cost)
                print(f"[budget] charged {tank} ${cost:.5f}, now ${level:.4f}")
                deps.storage.commit()
            except Exception as e:  # never let the budget break a turn
                print(f"[budget] charge failed: {e!r}")

    return _Charger()


def until_text(wait_s: float) -> str:
    """'HH:MM' in the owner's time zone, wait_s from now."""
    from zoneinfo import ZoneInfo

    at = datetime.now(ZoneInfo(OWNER_TIMEZONE)) + timedelta(seconds=wait_s)
    return at.strftime("%H:%M %Z")


def throttle_text(d: Decision) -> str:
    return f"Budget is low right now: I'll answer in about {max(1, round(d.wait_s / 60))} min."


def block_text(d: Decision) -> str:
    return f"Budget is empty right now: please try again after {until_text(d.wait_s)}."


def busy_text(d: Decision) -> str:
    """For another agent: how long, not a clock time in the owner's zone."""
    return f"Busy right now: please send the message again in about {max(1, math.ceil(d.wait_s / 60))} min."


def note(deps, trigger: str, d: Decision, what: str) -> None:
    """A skip, throttle or block, for /control. Best effort."""
    path = os.path.join(deps.storage.root, BUDGET_DIR, "events.jsonl")
    event = {
        "at": time.time(), "trigger": trigger, "tank": TANK_FOR_TRIGGER.get(trigger),
        "action": d.action, "what": what, "level": round(d.level, 5),
        "wait_s": None if d.wait_s == float("inf") else round(d.wait_s),
    }
    print(f"[budget] {trigger}: {d.action} ({what}), level ${d.level:.4f}, wait {d.wait_s:.0f}s")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        lines = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()[-(EVENTS_KEEP - 1):]
        lines.append(json.dumps(event))
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as e:
        print(f"[budget] event write failed: {e!r}")


def overview(root: str, n: int = 20) -> dict | None:
    """Balances and the latest skips/blocks, for /control. None before the
    first turn has created the tanks: a reader must not create them."""
    if not os.path.exists(tanks_path(root)):
        return None
    events = []
    path = os.path.join(root, BUDGET_DIR, "events.jsonl")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f.read().splitlines()[-n:]:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return {
        "levels": {k: round(v, 4) for k, v in tanks_for(root).levels().items()},
        "tanks": {k: {"rate_per_day": t.rate_per_day, "cap": t.cap} for k, t in TANKS.items()},
        "events": events,
    }
