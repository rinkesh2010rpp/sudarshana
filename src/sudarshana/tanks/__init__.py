"""Spend tanks: keep model spending under a ceiling, smoothly.

Each tank is a dollar balance that refills continuously at its own rate,
holds at most its cap, and pours anything above the cap into its overflow
tank. Callers ask `check` before starting work and `charge` the real cost
after. The balance may go below zero; the wait is then the time the refill
needs to bring it back to zero.

Spec: SPEC.md next to this file. This module knows only names,
dollars and seconds, and imports nothing from the rest of Sudarshana, so
it can move to its own repo unchanged.
"""
import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

__all__ = ["Tank", "TankState", "Decision", "Store", "JsonFileStore", "MemoryStore", "Tanks"]

log = logging.getLogger(__name__)
DAY_S = 86_400.0


@dataclass(frozen=True)
class Tank:
    """A tank's settings: set by the owner, never changed at runtime."""

    rate_per_day: float
    cap: float
    overflow_to: str | None = None

    @property
    def rate_per_s(self) -> float:
        return self.rate_per_day / DAY_S


@dataclass
class TankState:
    """What is saved per tank: the balance and when it was last caught up."""

    level: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """The answer to "may I start now?". `wait_s` is how long until the
    balance is back at zero (0 when allowed, inf when it never refills)."""

    action: Literal["allow", "throttle", "block"]
    wait_s: float
    level: float


class Store(Protocol):
    def load(self) -> dict[str, TankState]: ...

    def save(self, states: dict[str, TankState]) -> None: ...


class MemoryStore:
    """For tests. `saves` counts writes."""

    def __init__(self, states: dict[str, TankState] | None = None):
        self.states = {k: TankState(v.level, v.updated_at) for k, v in (states or {}).items()}
        self.saves = 0

    def load(self) -> dict[str, TankState]:
        return {k: TankState(v.level, v.updated_at) for k, v in self.states.items()}

    def save(self, states: dict[str, TankState]) -> None:
        self.states = {k: TankState(v.level, v.updated_at) for k, v in states.items()}
        self.saves += 1


class JsonFileStore:
    """One small JSON file, replaced atomically on every save.

    A missing, unreadable or unknown-version file loads as empty, so every
    tank starts at 0: a lost file never adds stored money."""

    VERSION = 1

    def __init__(self, path: str):
        self.path = path

    def load(self) -> dict[str, TankState]:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            log.warning("tanks: can't read %s (%r); starting every tank at 0", self.path, e)
            return {}
        if not isinstance(data, dict) or data.get("version") != self.VERSION:
            log.warning("tanks: %s has an unknown version; starting every tank at 0", self.path)
            return {}
        out = {}
        for name, s in (data.get("tanks") or {}).items():
            try:
                out[name] = TankState(float(s["level"]), float(s["updated_at"]))
            except (KeyError, TypeError, ValueError):
                log.warning("tanks: bad entry for %r in %s; it starts at 0", name, self.path)
        return out

    def save(self, states: dict[str, TankState]) -> None:
        folder = os.path.dirname(self.path) or "."
        os.makedirs(folder, exist_ok=True)
        body = {
            "version": self.VERSION,
            "tanks": {k: {"level": v.level, "updated_at": v.updated_at} for k, v in states.items()},
        }
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".tanks-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(body, f, indent=1)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


class Tanks:
    """The engine. `check` and `levels` only read; `charge` is the only
    method that writes to the store."""

    def __init__(self, tanks: dict[str, Tank], store: Store, clock: Callable[[], float] = time.time):
        for name, t in tanks.items():
            if t.rate_per_day < 0:
                raise ValueError(f"tank {name!r}: rate_per_day must be >= 0")
            if t.cap <= 0:
                raise ValueError(f"tank {name!r}: cap must be > 0")
            if t.overflow_to is not None and t.overflow_to not in tanks:
                raise ValueError(f"tank {name!r}: overflow_to {t.overflow_to!r} is not a tank")
        self._tanks = dict(tanks)
        self._order = self._overflow_order()
        self._store = store
        self._clock = clock
        self._lock = threading.Lock()

    def _overflow_order(self) -> list[str]:
        """Sources before their targets, so overflow lands before the
        target is capped. Raises on a loop."""
        order: list[str] = []
        done: set[str] = set()
        for start in self._tanks:
            path: list[str] = []
            name: str | None = start
            while name is not None and name not in done:
                if name in path:
                    raise ValueError(f"overflow loop: {' -> '.join(path + [name])}")
                path.append(name)
                name = self._tanks[name].overflow_to
            done.update(path)
            # `path` runs source -> target; targets already placed come later.
            order = path + order if name is None else _insert_before(order, path, name)
        return order

    def _caught_up(self) -> dict[str, TankState]:
        now = self._clock()
        states = self._store.load()
        missing = [name for name in self._tanks if name not in states]
        if missing:
            # A tank's start time must be saved once, or a tank nobody has
            # charged yet would restart at 0 on every read and never fill.
            # The only write a reader makes: it adds the new tanks at 0 and
            # leaves every saved balance as it was loaded.
            for name in missing:
                states[name] = TankState(level=0.0, updated_at=now)
            self._store.save(states)
            states = {k: TankState(v.level, v.updated_at) for k, v in states.items()}
        for name in self._order:
            t, s = self._tanks[name], states[name]
            s.level += t.rate_per_s * max(0.0, now - s.updated_at)
            s.updated_at = max(s.updated_at, now)
            if s.level > t.cap:
                extra, s.level = s.level - t.cap, t.cap
                if t.overflow_to is not None:
                    states[t.overflow_to].level += extra
        return states

    def _known(self, name: str) -> Tank:
        if name not in self._tanks:
            raise KeyError(f"unknown tank {name!r}")
        return self._tanks[name]

    def check(self, name: str, max_wait_s: float) -> Decision:
        t = self._known(name)
        with self._lock:
            level = self._caught_up()[name].level
        if level >= 0:
            return Decision("allow", 0.0, level)
        if t.rate_per_s <= 0:
            return Decision("block", math.inf, level)
        wait = -level / t.rate_per_s
        return Decision("throttle" if wait <= max_wait_s else "block", wait, level)

    def charge(self, name: str, cost: float) -> float:
        self._known(name)
        if cost < 0:
            raise ValueError("cost must be >= 0: a charge can't add money")
        with self._lock:
            states = self._caught_up()
            states[name].level -= cost
            self._store.save(states)
            return states[name].level

    def levels(self) -> dict[str, float]:
        with self._lock:
            states = self._caught_up()
        return {name: states[name].level for name in self._tanks}


def _insert_before(order: list[str], path: list[str], target: str) -> list[str]:
    i = order.index(target)
    return order[:i] + path + order[i:]
