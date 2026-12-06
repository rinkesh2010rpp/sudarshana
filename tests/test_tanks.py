"""The spend tanks (sudarshana.tanks): refill, cap, overflow, debt, and
the allow / throttle / block answer.

Why: they are what keeps model spending under $50 in any 30 days without
a monthly allowance that can be burned in two days (spec: src/sudarshana/tanks/SPEC.md).
"""
import json
import math
import random

import pytest

from sudarshana.tanks import Decision, JsonFileStore, MemoryStore, Tank, Tanks, TankState

DAY = 86_400.0


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def step(self, s):
        self.t += s


def sudarshana_tanks(store=None, clock=None):
    return Tanks(
        {
            "own": Tank(rate_per_day=0.90, cap=1.00, overflow_to="spare"),
            "public": Tank(rate_per_day=0.60, cap=0.60, overflow_to="spare"),
            "spare": Tank(rate_per_day=0, cap=3.40),
        },
        store or MemoryStore(),
        clock or Clock(),
    )


def test_a_tank_never_charged_still_fills():
    clock = Clock()
    t = sudarshana_tanks(clock=clock)
    t.check("own", 0)
    clock.step(DAY / 3)
    assert t.levels()["own"] == pytest.approx(0.30)


def test_refill_is_rate_times_time_and_starts_at_zero():
    clock = Clock()
    t = sudarshana_tanks(clock=clock)
    assert t.levels() == {"own": 0, "public": 0, "spare": 0}
    clock.step(DAY / 2)
    assert t.levels()["own"] == pytest.approx(0.45)
    assert t.levels()["public"] == pytest.approx(0.30)


def test_cap_overflows_into_target_and_target_cap_drops_the_rest():
    clock = Clock()
    t = sudarshana_tanks(clock=clock)
    t.levels()  # first sight: the tanks start filling from here
    clock.step(2 * DAY)  # own makes 1.80 (cap 1.00), public 1.20 (cap 0.60)
    lv = t.levels()
    assert lv["own"] == pytest.approx(1.00)
    assert lv["public"] == pytest.approx(0.60)
    assert lv["spare"] == pytest.approx(0.80 + 0.60)
    clock.step(30 * DAY)
    assert t.levels()["spare"] == pytest.approx(3.40)  # the excess is dropped


def test_first_run_overflow_into_target_with_no_saved_state():
    # The source has state and is over cap; the target has none yet.
    clock = Clock()
    store = MemoryStore({"own": TankState(level=1.0, updated_at=clock() - DAY)})
    t = sudarshana_tanks(store, clock)
    assert t.levels()["spare"] == pytest.approx(0.90)


def test_debt_gives_the_wait_and_the_three_answers():
    clock = Clock()
    t = Tanks({"a": Tank(rate_per_day=0.01 * DAY, cap=1.0)}, MemoryStore(), clock)  # 0.01/s
    assert t.check("a", 0) == Decision("allow", 0.0, 0.0)  # level 0 is allowed
    t.charge("a", 0.05)
    d = t.check("a", max_wait_s=5)
    assert d.action == "throttle" and d.wait_s == pytest.approx(5.0)  # wait == max_wait
    assert t.check("a", max_wait_s=4.9).action == "block"
    assert t.check("a", max_wait_s=0).action == "block"
    clock.step(5)
    assert t.check("a", 0).action == "allow"


def test_a_tank_that_never_refills_blocks_forever_once_negative():
    t = Tanks({"a": Tank(rate_per_day=0, cap=1.0)}, MemoryStore(), Clock())
    t.charge("a", 0.01)
    d = t.check("a", max_wait_s=1e9)
    assert d.action == "block" and math.isinf(d.wait_s)


def test_validation():
    with pytest.raises(ValueError):
        Tanks({"a": Tank(1, 1, "b"), "b": Tank(1, 1, "a")}, MemoryStore())  # loop
    with pytest.raises(ValueError):
        Tanks({"a": Tank(1, 1, "missing")}, MemoryStore())
    with pytest.raises(ValueError):
        Tanks({"a": Tank(-1, 1)}, MemoryStore())
    with pytest.raises(ValueError):
        Tanks({"a": Tank(1, 0)}, MemoryStore())
    t = sudarshana_tanks()
    with pytest.raises(ValueError):
        t.charge("own", -0.01)
    for call in (lambda: t.check("owm", 0), lambda: t.charge("owm", 0.01)):
        with pytest.raises(KeyError):
            call()


def test_overflow_order_puts_sources_before_targets_in_any_dict_order():
    clock = Clock()
    # Declared target-first; a -> b -> c chain.
    t = Tanks({"c": Tank(0, 5), "b": Tank(0, 1, "c"), "a": Tank(DAY * 3 / DAY, 1, "b")}, MemoryStore(), clock)
    t.levels()
    clock.step(DAY)
    assert t.levels() == pytest.approx({"a": 1, "b": 1, "c": 1})


def test_readers_only_write_a_new_tanks_start():
    store = MemoryStore()
    t = sudarshana_tanks(store)
    t.levels()
    # First sight saves each tank's start once; without it a tank nobody
    # has charged would restart at 0 on every read and never fill.
    assert store.saves == 1
    store.saves = 0
    t.check("own", 900)
    t.levels()
    assert store.saves == 0
    t.charge("own", 0.0)
    assert store.saves == 1


def test_an_old_reader_cannot_undo_a_newer_charge():
    clock = Clock()
    store = MemoryStore()
    reader, writer = sudarshana_tanks(store, clock), sudarshana_tanks(store, clock)
    reader.levels()
    clock.step(DAY)
    reader.levels()
    writer.charge("own", 0.5)
    reader.levels()
    reader.check("own", 0)
    assert store.states["own"].level == pytest.approx(0.4)


@pytest.mark.parametrize("split", [0.1, 0.5, 0.9])
def test_catch_up_is_the_same_however_it_is_split(split):
    c1, c2 = Clock(), Clock()
    s1, s2 = MemoryStore(), MemoryStore()
    one, two = sudarshana_tanks(s1, c1), sudarshana_tanks(s2, c2)
    for t in (one, two):
        t.charge("own", 0.3)  # start in debt
    c1.step(3 * DAY)
    c2.step(3 * DAY * split)
    two.charge("own", 0.0)  # persist the split point
    c2.step(3 * DAY * (1 - split))
    assert one.levels() == pytest.approx(two.levels())


def test_backwards_clock_adds_nothing():
    clock = Clock()
    t = sudarshana_tanks(clock=clock)
    clock.step(DAY / 4)
    t.charge("own", 0)
    before = t.levels()["own"]
    clock.step(-3600)
    assert t.levels()["own"] == pytest.approx(before)
    clock.step(3600)
    assert t.levels()["own"] == pytest.approx(before)


def test_json_round_trip_and_restart_keeps_filling(tmp_path):
    path = tmp_path / "budget" / "tanks.json"
    clock = Clock()
    t = sudarshana_tanks(JsonFileStore(str(path)), clock)
    t.levels()
    clock.step(DAY / 2)
    t.charge("own", 0.05)
    assert json.loads(path.read_text())["version"] == 1
    # A new process (a restart) on the same file carries on from updated_at.
    clock.step(DAY / 2)
    again = sudarshana_tanks(JsonFileStore(str(path)), clock)
    assert again.levels()["own"] == pytest.approx(0.90 - 0.05)


@pytest.mark.parametrize("body", ["", "{not json", '{"version": 99, "tanks": {}}', "[]"])
def test_missing_or_bad_file_starts_every_tank_at_zero(tmp_path, body):
    path = tmp_path / "tanks.json"
    if body:
        path.write_text(body)
    t = sudarshana_tanks(JsonFileStore(str(path)))
    assert t.levels() == {"own": 0, "public": 0, "spare": 0}


def test_callers_one_after_another_see_the_previous_debt():
    # Turns run one at a time: each charges before the next re-checks.
    clock = Clock()
    t = sudarshana_tanks(clock=clock)
    ran = 0
    for _ in range(5):
        if t.check("own", 900).action == "allow":
            ran += 1
            t.charge("own", 0.025)
    assert ran == 1
    d = t.check("own", 900)
    assert d.action == "block" and d.wait_s == pytest.approx(0.025 / (0.90 / DAY))


def test_ceiling_holds_over_thirty_days_of_random_demand():
    clock = Clock()
    t = sudarshana_tanks(clock=clock)
    rnd = random.Random(7)
    clock.step(60 * DAY)  # start with every tank full: the worst case
    spent, biggest = 0.0, 0.0
    end = clock() + 30 * DAY
    while clock() < end:
        clock.step(rnd.uniform(1, 600))
        name = rnd.choice(["own", "public"])
        if t.check(name, 0).action == "allow":
            cost = rnd.uniform(0, 0.12)
            t.charge(name, cost)
            spent += cost
            biggest = max(biggest, cost)
    assert spent <= (0.90 + 0.60) * 30 + (1.00 + 0.60 + 3.40) + 2 * biggest
    assert spent > 40  # demand far above supply: it really was throttled at the ceiling
