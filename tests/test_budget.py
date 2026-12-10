"""The spend budget's hookup (core/budget.py): every model call's real cost
is charged to its turn's tank, and a turn starts only when the tank allows.

Why: the tanks keep spending under $50 in any 30 days (src/sudarshana/tanks/SPEC.md).
That only works if every OpenRouter call is charged, a skipped check-in or a
throttled message never runs the model, and a re-checked message isn't
dropped as a Telegram duplicate.
"""
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from conftest import FakeStorage, fake_deps
from sudarshana.core import budget, turns
from sudarshana.core.agent import TurnResult
from sudarshana.infra.storage.local.stores import DictKV
from sudarshana.interfaces.telegram import turn as tg_turn
from sudarshana.interfaces.webchat import chat as webchat


def _result(cost=None):
    meta = {"model_provider": "openrouter"}
    if cost is not None:
        meta["cost"] = cost
    return LLMResult(generations=[[ChatGeneration(message=AIMessage("hi", response_metadata=meta))]])


class _Agent:
    a2a = object()


@pytest.fixture()
def env(monkeypatch):
    deps = fake_deps(lambda name: DictKV(), storage=FakeStorage())
    ran, sent, deferred = [], [], []

    def fake_run_turn(agent, message, trigger, turn_key=None):
        ran.append((message, trigger))
        return TurnResult(reply=f"reply to {message}", outcome="done")

    class _Telegram:
        def send(self, text):
            sent.append(text)

    monkeypatch.setattr(tg_turn, "run_turn", fake_run_turn)
    monkeypatch.setattr(turns, "run_turn", fake_run_turn)
    monkeypatch.setattr(webchat, "run_turn", fake_run_turn)
    monkeypatch.setattr(tg_turn, "TelegramNotifier", _Telegram)
    monkeypatch.setattr(turns, "_a2a_keep_alive", lambda store: ran.append(("keep_alive",)))
    return deps, ran, sent, lambda wait, n: deferred.append((round(wait), n)), deferred


def _owe(deps, dollars):
    budget.tanks_for(deps.storage.root).charge("own", dollars)


def test_call_cost_reads_openrouter_cost_and_zero_otherwise():
    assert budget.call_cost(_result(0.0123)) == pytest.approx(0.0123)
    assert budget.call_cost(_result()) == 0.0  # self-hosted: no cost reported
    assert budget.call_cost(_result("bad")) == 0.0
    assert budget.call_cost(LLMResult(generations=[])) == 0.0


def test_the_charger_charges_the_turns_tank_and_commits(env):
    deps = env[0]
    charger = budget.build_charger(deps, "telegram")
    charger.on_llm_end(_result(0.02))
    charger.on_llm_end(_result())  # free: no charge, no commit
    assert budget.tanks_for("").levels()["own"] == pytest.approx(-0.02, abs=1e-6)
    assert deps.storage.commits == 1


def test_a_failing_charge_never_breaks_the_turn(env, monkeypatch):
    deps = env[0]
    monkeypatch.setattr(budget, "tanks_for", lambda root: (_ for _ in ()).throw(OSError("disk")))
    budget.build_charger(deps, "hourly").on_llm_end(_result(0.02))


def test_the_hourly_turn_skips_when_the_tank_owes_but_keeps_a2a_alive(env):
    deps, ran, sent, *_ = env
    _owe(deps, 0.01)
    turns.hourly_turn(_Agent(), deps)
    assert ran == [("keep_alive",)] and sent == []
    assert budget.overview("")["events"][-1]["what"] == "skipped this check-in"


def _fill(deps, name, dollars):
    tanks = budget.tanks_for(deps.storage.root)
    tanks.levels()
    states = tanks._store.load()
    states[name].level = dollars
    tanks._store.save(states)


def test_a_scheduled_turn_leaves_the_reserve_for_the_owner(env):
    deps, ran, sent, defer, _ = env
    _fill(deps, "own", budget.RESERVE["hourly"] - 0.09)
    d = budget.check(deps, "hourly")
    assert d.action == "block"
    assert d.wait_s == pytest.approx(0.09 / 0.90 * 86_400, rel=1e-3)
    turns.hourly_turn(_Agent(), deps)
    tg_turn.telegram_turn(_Agent(), deps, "hello", 7, defer=defer)
    assert ran == [("keep_alive",), ("hello", "telegram")]


def test_a2a_spends_from_the_public_tank_only(env):
    deps = env[0]
    _owe(deps, 0.50)
    assert budget.check(deps, "a2a").action == "allow"
    budget.build_charger(deps, "a2a").on_llm_end(_result(0.02))
    assert budget.tanks_for("").levels()["public"] == pytest.approx(-0.02, abs=1e-6)
    assert budget.tanks_for("").levels()["own"] == pytest.approx(-0.50, abs=1e-6)
    assert budget.check(deps, "a2a").action == "block"


def test_the_hourly_turn_runs_when_the_tank_allows(env):
    deps, ran, *_ = env
    _fill(deps, "own", 0.50)
    turns.hourly_turn(_Agent(), deps)
    assert [r[1] for r in ran if len(r) == 2] == ["hourly"]


def test_a_throttled_message_says_so_once_and_comes_back(env):
    deps, ran, sent, defer, deferred = env
    _owe(deps, 0.005)  # ~8 min at $0.90/day: inside the 15-min wait
    tg_turn.telegram_turn(_Agent(), deps, "hello", 7, defer=defer)
    assert ran == [] and len(sent) == 1 and "about 8 min" in sent[0]
    assert deferred == [(480, 1)]
    # The re-check is the same update_id: it must not be dropped as a resend,
    # and a second throttle doesn't repeat the note.
    tg_turn.telegram_turn(_Agent(), deps, "hello", 7, defer=defer, attempt=1)
    assert len(sent) == 1 and deferred[-1][1] == 2


def test_a_rechecked_message_runs_once_the_tank_allows(env):
    deps, ran, sent, defer, _ = env
    tg_turn.telegram_turn(_Agent(), deps, "hello", 7, defer=defer, attempt=1)
    assert ran == [("hello", "telegram")] and sent == ["reply to hello"]


def test_a_long_wait_tells_the_owner_to_try_later(env):
    deps, ran, sent, defer, deferred = env
    _owe(deps, 0.05)  # 80 min: over the 15-min wait
    tg_turn.telegram_turn(_Agent(), deps, "a", 1, defer=defer)
    assert ran == [] and deferred == [] and "try again after" in sent[-1]


def test_out_of_rechecks_tells_the_owner_to_try_later(env):
    deps, ran, sent, defer, deferred = env
    _owe(deps, 0.005)  # throttle-sized, but this was the last re-check
    tg_turn.telegram_turn(_Agent(), deps, "b", 2, defer=defer, attempt=budget.MAX_RECHECKS)
    assert ran == [] and deferred == [] and "try again after" in sent[-1]


def test_without_a_deferrer_a_throttle_is_answered_as_a_block(env):
    deps, ran, sent, *_ = env
    _owe(deps, 0.005)
    tg_turn.telegram_turn(_Agent(), deps, "hello", 7)
    assert ran == [] and "try again after" in sent[-1]


def test_a_throttled_chat_message_comes_back(env):
    deps, ran, _, defer, deferred = env
    chat = webchat.WebChat()
    chat.turn_queued()
    _owe(deps, 0.005)
    webchat.chat_turn(_Agent(), deps, chat, "hello", defer=defer)
    assert ran == [] and deferred == [(480, 1)]
    assert "about 8 min" in chat.after(0)[-1]["text"]


def test_overview_is_none_until_a_turn_has_made_the_tanks(env):
    assert budget.overview("") is None
    _owe(env[0], 0.01)
    view = budget.overview("")
    assert view["levels"]["own"] < 0 and set(view["tanks"]) == {"own", "public", "spare"}


def test_the_settings_hold_spending_to_fifty_dollars_in_thirty_days():
    inflow = sum(t.rate_per_day for t in budget.TANKS.values()) * 30
    stored = sum(t.cap for t in budget.TANKS.values())
    assert inflow + stored == pytest.approx(50.0)
