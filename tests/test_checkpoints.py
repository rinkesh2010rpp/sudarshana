"""The checkpoint store and what run_turn does with it.

Why: on 2026-11-30 a turn crashed (OpenRouter 402) while SQLite was writing
straight into the 35 GB checkpoint file on the Volume. The Volume committed
it half-written, every later turn failed to open it, and nothing said so for
two days. These tests pin the fix: the file on the Volume is only ever
replaced whole, old checkpoints are trimmed so it stays small, a crashed
turn's work is still saved, and the crash comes back as a reply the caller
sends to the owner.
"""
import os
import sqlite3

from langgraph.checkpoint.base import empty_checkpoint

from sudarshana.infra.storage.sqlite.checkpoints import SqliteCheckpoints

THREAD = {"configurable": {"thread_id": "sudarshana", "checkpoint_ns": ""}}


def _put(saver, payload: str = "x"):
    cp = empty_checkpoint()
    cp["channel_values"] = {"blob": payload}
    saver.put(THREAD, cp, {"source": "test", "step": 0}, {})
    return cp["id"]


def _ids(path):
    con = sqlite3.connect(path)
    try:
        return [r[0] for r in con.execute("select checkpoint_id from checkpoints order by checkpoint_id")]
    finally:
        con.close()


def _store(tmp_path, keep=3):
    return SqliteCheckpoints(
        str(tmp_path / "volume" / "checkpoints.db"), local_path=str(tmp_path / "local.db"), keep=keep
    )


def test_the_live_database_is_not_the_volume_file(tmp_path):
    (tmp_path / "volume").mkdir()
    store = _store(tmp_path)
    saver = store.open()
    _put(saver)
    # Nothing reaches the Volume until save().
    assert not os.path.exists(store.path)
    store.save()
    assert len(_ids(store.path)) == 1
    assert not os.path.exists(store.path + ".tmp")


def test_save_keeps_only_the_newest_checkpoints(tmp_path):
    (tmp_path / "volume").mkdir()
    store = _store(tmp_path, keep=3)
    saver = store.open()
    ids = [_put(saver) for _ in range(10)]
    store.save()
    assert _ids(store.path) == ids[-3:]
    # The newest is still what a turn loads.
    assert saver.get_tuple(THREAD).checkpoint["id"] == ids[-1]


def test_trimmed_space_is_given_back(tmp_path):
    (tmp_path / "volume").mkdir()
    store = _store(tmp_path, keep=1)
    saver = store.open()
    for _ in range(20):
        _put(saver, "y" * 200_000)
    store.save()
    # 20 x 200 KB written, one kept: the file is about one checkpoint.
    assert os.path.getsize(store.path) < 600_000


def test_a_new_container_starts_from_the_saved_file(tmp_path):
    (tmp_path / "volume").mkdir()
    first = _store(tmp_path)
    kept = _put(first.open())
    first.save()

    second = SqliteCheckpoints(first.path, local_path=str(tmp_path / "other.db"))
    assert second.open().get_tuple(THREAD).checkpoint["id"] == kept


# --- run_turn ---------------------------------------------------------------


class _FakeCheckpoints:
    def __init__(self, fail_save=False):
        self.calls = []
        self.fail_save = fail_save

    def save(self):
        self.calls.append("save")
        if self.fail_save:
            raise OSError("disk full")


class _Graph:
    def __init__(self, raises=None):
        self.raises = raises

    def invoke(self, invoke_input, config=None, durability=None):
        if self.raises:
            raise self.raises
        return {"messages": [_Msg("done for now")]}


class _Msg:
    def __init__(self, content):
        self.content = content
        self.type = "ai"


def _run(monkeypatch, graph, checkpoints):
    from types import SimpleNamespace

    from sudarshana.core import agent as agent_mod

    for name in ("_asks_context", "_inbox_intake_context"):
        monkeypatch.setattr(agent_mod, name, lambda *a: "")
    monkeypatch.setattr(agent_mod, "_roadmap_context", lambda: "roadmap")
    monkeypatch.setattr(agent_mod, "_maintain_knowledge", lambda: None)
    monkeypatch.setattr(agent_mod, "_build_call_logger", lambda trigger: None)
    monkeypatch.setattr(agent_mod, "_build_timing_handler", lambda: None)
    monkeypatch.setattr(agent_mod, "_final_message", lambda msgs: msgs[-1].content)
    monkeypatch.setattr(agent_mod, "_format_blurb", lambda msgs: "")
    a = SimpleNamespace(graph=graph, deps=SimpleNamespace(checkpoints=checkpoints), turn_key=None)
    return agent_mod.run_turn(a, "hello", "hourly", "turn:1")


def test_a_good_turn_saves_its_thread(monkeypatch):
    cps = _FakeCheckpoints()
    result = _run(monkeypatch, _Graph(), cps)
    assert (result.outcome, result.reply) == ("done", "done for now")
    assert cps.calls == ["save"]


def test_a_crash_still_saves_and_says_what_broke(monkeypatch):
    from sudarshana.core.agent import CRASHED

    class PaymentRequired(Exception):
        pass

    cps = _FakeCheckpoints()
    result = _run(monkeypatch, _Graph(raises=PaymentRequired("requires more credits")), cps)
    assert result.outcome == CRASHED
    assert "PaymentRequired: requires more credits" in result.reply
    assert "kept in the thread" in result.reply
    # The calls before the crash did real work; the next turn must see it.
    assert cps.calls == ["save"]


def test_a_crash_whose_save_also_fails_says_so(monkeypatch):
    from sudarshana.core.agent import CRASHED

    result = _run(monkeypatch, _Graph(raises=RuntimeError("boom")), _FakeCheckpoints(fail_save=True))
    assert result.outcome == CRASHED
    assert "RuntimeError: boom" in result.reply
    assert "could not be saved" in result.reply


def test_a_crashed_turns_checkpoint_survives_a_save(tmp_path):
    """The real store: what a crashed turn wrote is what the Volume gets."""
    (tmp_path / "volume").mkdir()
    store = _store(tmp_path)
    saver = store.open()
    _put(saver)
    store.save()
    crashed = _put(saver, "calls 1-3 of a crashed turn")
    store.save()
    assert _ids(store.path)[-1] == crashed


def test_a_failed_save_is_reported_not_raised(monkeypatch):
    from sudarshana.core.agent import CRASHED

    result = _run(monkeypatch, _Graph(), _FakeCheckpoints(fail_save=True))
    assert result.outcome == CRASHED
    assert result.reply.startswith("done for now")
    assert "could not be saved" in result.reply
