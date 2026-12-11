# tanks: spec

Status: draft for review (2026-12-06). Name is a working name.

## 1. Purpose

Keep an agent's model spending under a fixed ceiling, smoothly. Money
refills over time instead of a monthly allowance that can be burned in
two days. Busy periods are slowed down, not cut off for the rest of the month.

The package only knows **names, dollars and seconds**. It does not know
about Sudarshana, OpenRouter, users, turns or models.

## 2. Non-goals (for now)

- Per-person limits (each visitor or agent its own tank).
- A per-turn or per-request cost cap.
- Borrowing from one tank when another is empty.
- Running as a separate server.
- Estimating a request's cost before it runs (`need` is always 0).

Each can be added later without changing the API below.

## 3. Concepts

- **Tank:** a balance in dollars, with its own refill rate, cap, and overflow target.
- **Inflow (refill):** dollars added continuously, at `rate_per_day / 86400` per second.
  Only the package adds money. Callers can never add money.
- **Outflow (charge):** the real cost of a call, subtracted after it happens.
  The balance may go below zero.
- **Cap and overflow:** a tank never holds more than `cap`. The excess
  moves to `overflow_to`, or is dropped if that is `None`.
- **Lazy filling:** nothing runs in the background. On every call the
  engine computes how much has dripped in since `updated_at` and adds it.
  The result is the same as dripping every second.

## 4. Components

| # | Name | Kind | Holds / does |
|---|---|---|---|
| 1 | `Tank` | frozen dataclass (settings) | `rate_per_day: float`, `cap: float`, `overflow_to: str \| None = None` |
| 2 | `TankState` | dataclass (saved state) | `level: float`, `updated_at: float` (unix seconds) |
| 3 | `Decision` | frozen dataclass (an answer) | `action: "allow" \| "throttle" \| "block"`, `wait_s: float`, `level: float` |
| 4 | `Store` | interface (Protocol) | `load() -> dict[str, TankState]`, `save(dict[str, TankState]) -> None` |
| 4a | `JsonFileStore(path)` | Store | one JSON file, written atomically |
| 4b | `MemoryStore()` | Store | in memory; for tests |
| 5 | `Tanks(tanks, store, clock=time.time)` | class (the engine) | `check`, `charge`, `levels` |

## 5. API

### `Tanks(tanks: dict[str, Tank], store: Store, clock=time.time)`
Validates the settings when created:
- `rate_per_day >= 0` and `cap > 0`;
- `overflow_to` names a tank that exists;
- the overflow chain has no loops (A → B → A).

If any check fails, it raises `ValueError`.

### `check(name: str, max_wait_s: float) -> Decision`
"May I start now?"

1. Catch up (section 6).
2. Decide:
   - `level >= 0` → `allow`, `wait_s = 0`.
   - `level < 0` and `rate > 0` → `wait_s = -level / rate_per_second`:
     - `wait_s <= max_wait_s` → `throttle`.
     - Otherwise → `block`.
   - `level < 0` and `rate == 0` → `block`, `wait_s = inf`.

`check` never changes a balance and **never saves**, except once per new
tank to record its start (section 6). Catch-up gives the
same answer however it is split up (refill and overflow only add, then
cap), so saving the caught-up state adds nothing. It only lets a reader
with an old copy overwrite a newer charge.
`throttle` and `block` both tell the caller how long to wait. What to do
with that is the caller's choice: wait, queue, reply, or skip.

**A throttle is advice, not a reservation.** A caller that waits must
call `check` again before it runs, and run only on `allow`. Otherwise
five callers throttled at the same moment all wake at level ≈ 0 and all
run, putting the tank five calls into debt.

Known limit, accepted: with `need = 0` and charges landing after the
call, callers that re-check before any of them has charged all see ≈ 0
and all get `allow`. Worst case is one call's debt per waiting caller.
That debt then blocks the next callers until it drips back. The risk is
low. Sudarshana runs turns one at a time, so there it doesn't arise.

### `charge(name: str, cost: float) -> float`
Catch up, then `level -= cost`, save, and return the new level.
`charge` is the only method that writes balances to the store.
- `cost < 0` → `ValueError`. Charges can't add money.
- `cost == 0` is allowed. It does nothing beyond the catch-up.

### `levels() -> dict[str, float]`
Catch up and return every tank's balance, **without saving** (except a
new tank's start, section 6). Used for display.

### Errors
An unknown tank name in any call raises `KeyError`. A typo must never
silently skip the budget.

## 6. Catch-up algorithm (shared by all three methods)

```
now = clock()
for each tank with no saved state:                 # first, so overflow has a target
    state[name] = TankState(level=0, updated_at=now)
for each tank, in overflow order (sources before their targets):
    s = state[name]
    s.level += rate_per_second * max(0, now - s.updated_at)
    s.updated_at = now
    if s.level > cap:
        extra = s.level - cap
        s.level = cap
        if overflow_to: state[overflow_to].level += extra   # capped in turn when its own catch-up runs
```
Order matters: a tank's overflow must land in its target before the
target is capped. Processing sources before targets guarantees that.
Missing states are filled in before the loop. Otherwise, on the first
run, a source overflows into a target that has no state yet (`KeyError`).

**A new tank's start is saved right away, even by `check`/`levels`.**
Without that, a tank nobody has charged yet would restart at 0 on every
read and never fill (found while building, 12-06). This write only adds
new tanks at 0. Every saved balance stays exactly as loaded.

- **Clock going backwards:** elapsed is clamped at 0, so a backwards
  clock adds nothing.
- **Missing or unreadable state:** every tank starts at **0**, never full.
  A lost file never adds stored money. It can still wipe out debt: a
  tank at −$0.10 restarts at 0. So a lost file allows at most the debt
  at that moment as extra spending (about one in-flight turn per caller,
  section 8).

## 7. Persistence and concurrency

- **`JsonFileStore` file format:**
  ```json
  {"version": 1, "tanks": {"own": {"level": 0.84, "updated_at": 1733500000.0}}}
  ```
- **Atomic writes:** write to a temp file in the same folder, then rename it over the real one.
- **Read errors:** a missing file, bad JSON or an unknown version all
  load as empty (every tank at 0), with a warning logged.
- **Concurrency:** within one process, `Tanks` holds a lock around
  load → change → save. Between processes or containers there is no
  lock. Two writers at the same moment can lose one charge. That is
  accepted. The hard ceiling is enforced outside the package (section 9).
- **Only `charge` writes balances.** `check` and `levels` save only a new
  tank's start, so a reader
  working from an old copy can't overwrite charges that another
  process already saved.
- **Shared stores are the caller's job.** When the file sits on shared
  storage that each process sees as a snapshot (a Modal Volume), the
  hookup refreshes before reading and persists after `charge` (section 8).
  The `Store` protocol leaves room for a store with no snapshot, such as
  `modal.Dict`, later.

## 8. Sudarshana configuration (first user)

| Tank | rate_per_day | cap | overflow_to |
|---|---|---|---|
| `own` | 0.90 | 1.00 | `spare` |
| `public` | 0.60 | 0.60 | `spare` |
| `spare` | 0 | 3.40 | None |

**Ceiling:** spend in any 30 days ≤ inflow (0.90 + 0.60) × 30 = $45, plus
whatever was stored at the start (at most the caps, 1.00 + 0.60 + 3.40 =
$5). That is **$50 in any 30 days**. The debt rule can add the cost of
one in-flight turn per caller on top of that, about $0.12 at most last
month.

| Caller | Tank | max_wait_s | On throttle | On block |
|---|---|---|---|---|
| Scheduled run (hourly) | own | 0 | (cannot happen) | skip this check-in, log it |
| Owner Telegram / webchat | own | 900 | reply "answering in ~N min", wait, `check` again, run only on `allow` | reply "budget empty, try after HH:MM" |
| A2A (and visitors later) | public | 0 | (cannot happen) | task REJECTED: "send the message again in about N min" |

- **Cost source:** a LangChain callback, next to the llm-calls logger.
  It reads `response_metadata.cost` from each OpenRouter reply and
  calls `charge(<turn's tank>, cost)`. Self-hosted (Bonsai) calls report
  no cost and charge nothing.
- **Storage:** `JsonFileStore("/data/budget/tanks.json")` on the Volume
  (decided in section 10).
- **One writer:** model calls only happen in the `Sudarshana` turn class
  (`max_containers=1`), so with only `charge` writing there is one writer.
  Its warm container already sees its own writes.
- **Reload and commit:** the turn container commits the Volume right after
  each `charge`, as `_roadmap_save` does, rather than at turn end. That way
  a turn that dies keeps its charges. `control_api` calls `volume.reload()`
  before `levels()`. Otherwise a warm `control_api` container can show a
  balance hours old, not minutes. If a second container ever charges, it
  must also reload before `check`/`charge`.
- **Waiting:** don't sleep inside the turn container. It is the only one
  (`max_containers=1`), so a 900 s wait blocks every other turn and uses
  900 s of the 1,500 s turn timeout. How and when to re-check is the
  client's choice (the hookup), not the package's. It must not be
  dropped by the Telegram `update_id` dedup gate.
- **Config:** lives in Sudarshana's code or env, set by the owner. The
  agent never edits it.
- **Display:** /control shows `levels()` and recent skips and blocks.

**Replay of 11-07..12-06 (real OpenRouter costs):** about $20 spent;
2 hourly runs skipped, 0 owner messages delayed.

**Reserve (2026-12-09).** Scheduled runs went from hourly to every 30 min on
12-06, which that replay didn't cover. A scheduled run now starts only with at
least **$0.20** in `own`; the owner's messages start at $0. The hookup
(`core/budget.py` `RESERVE`) does this; the engine is unchanged. The same
month replayed with every scheduled run doubled:

| Reserve | Scheduled runs | Owner messages answered at once | Spend per 30 days |
|---|---|---|---|
| none | 911 of 1,234 | 31 of 72 | $23.4 |
| $0.20 | 863 of 1,234 | 72 of 72 | $23.2 |

The cron went back to hourly with the move from the self-hosted
model to OpenRouter. The reserve stays: it costs nothing when the tank is full.

New tanks start at $0, so the first scheduled run comes about 5.5 h after the
first deploy.

**A2A does not wait.** A 60 s wait refills only $0.0004, and a turn costs about
$0.02, so a short throttle would almost never help. The caller is told when to
send again instead.

## 9. Outside the package: the hard wall

Set a **$50 monthly limit on the OpenRouter key**. The agent's key cannot
change its own limit. The tanks keep spending smooth and fair. The key
limit keeps it under $50 even if the tanks have a bug or lose a charge.

## 10. Decisions (Rinkesh, 2026-12-06)

1. **Home:** a module inside Sudarshana for now (`sudarshana/tanks/`),
   ported to its own repo later. To keep that port easy, the module
   imports nothing from the rest of Sudarshana. Only the hookup code
   imports it.
2. **Volume visibility:** only `charge` saves, the turn container
   commits right after each charge, and `control_api` reloads the Volume
   before `levels()` (section 8). Without the reload, a warm container
   can show a balance hours old. With no lock between containers, a rare
   overlap can still lose a charge. The OpenRouter key limit covers that.
3. **Owner throttle:** reply "answering in ~N min", then answer once the
   balance is back. There is no override and no borrowing from spare.
   "Balance is back" means a second `check` returned `allow`, not just
   that the wait passed (section 5).

## 11. Tests

- **Refill:** after N seconds, level = rate × N.
- **Cap and overflow:** the excess lands in the target. Excess over the
  target's own cap is dropped. Chains are processed in order.
- **Debt:** a charge below zero gives the wait time `-level / rate`.
- **Decisions:** allow / throttle / block at the edges (`level == 0`,
  `wait == max_wait`), and `rate == 0` gives block.
- **Validation:** a negative cost, an unknown name, an overflow loop, a
  missing target.
- **Persistence:**
  - a JSON round trip;
  - a missing or corrupt file → tanks at 0;
  - after a restart, filling continues from `updated_at`.
- **Clock:** a fake clock steps time forward, and backwards adds nothing.
- **First run:** an empty store with a source above cap overflows into a
  target with no saved state, with no `KeyError`.
- **Readers don't write balances:** after the first sight saves each
  tank's start once, `check` and `levels` leave the store untouched.
  A tank that is never charged still fills. A `levels()` from an old copy can't
  undo a newer `charge`.
- **Split catch-up:** catching up over [t0, t2] in one step equals
  [t0, t1] then [t1, t2], with and without overflow.
- **Re-check after throttle:** callers run one after another, each
  charging before the next re-checks: once one has put the tank back
  into debt, the next one gets throttle or block, not allow.
- **Ceiling property:** simulate 30 days of random charges. Total spend
  must be ≤ Σ rate × 30 + Σ caps + the largest single charge per tank.
