"""The checkpoint store and what run_turn does with it.

Why: on 2026-11-30 a turn crashed (OpenRouter 402) while SQLite was writing
straight into the 35 GB checkpoint file on the Volume. The Volume committed
it half-written, every later turn failed to open it, and nothing said so for
two days. These tests pin the fix: the file on the Volume is only ever
replaced whole, old checkpoints are trimmed so it stays small, a crashed
turn's work is still saved, and the crash comes back as a reply the caller
sends to the owner.

The trim tests run a real LangGraph graph with deepagents' own messages
channel (a DeltaChannel: new messages per checkpoint plus periodic full
copies). A plain "keep the newest few" passes on plain checkpoints but
silently empties that history, which is how the first version of this fix
went wrong.
"""
import os
import sqlite3
from types import SimpleNamespace
from typing import Annotated

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from sudarshana.infra.storage.sqlite import checkpoints as cp_mod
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


def _journal_mode(path):
    """The mode the file itself carries, read on a connection that closes at once."""
    con = sqlite3.connect(path)
    try:
        return con.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        con.close()


def _store(tmp_path, name="local.db"):
    (tmp_path / "volume").mkdir(exist_ok=True)
    return SqliteCheckpoints(str(tmp_path / "volume" / "checkpoints.db"), local_path=str(tmp_path / name))


def _graph(saver, snapshot_frequency=3, pad=""):
    """A one-node agent whose messages channel is deepagents' DeltaChannel."""
    from deepagents.graph import _messages_delta_reducer

    class State(TypedDict):
        messages: Annotated[
            list[AnyMessage], DeltaChannel(_messages_delta_reducer, snapshot_frequency=snapshot_frequency)
        ]

    def model(state):
        return {"messages": [AIMessage(f"reply {len(state['messages'])}{pad}")]}

    g = StateGraph(State)
    g.add_node("model", model)
    g.add_edge(START, "model")
    g.add_edge("model", END)
    return g.compile(checkpointer=saver)


def _turn(graph, i):
    graph.invoke({"messages": [HumanMessage(f"turn {i}")]}, config=THREAD, durability="exit")


def _messages(graph):
    return [m.content for m in graph.get_state(THREAD).values["messages"]]


def _local_ids(store):
    return [r[0] for r in store._conn.execute("select checkpoint_id from checkpoints")]


def _head_is_a_note(store):
    meta = store._conn.execute(
        "select metadata from checkpoints order by checkpoint_id desc limit 1"
    ).fetchone()[0]
    return bool(cp_mod._counters(meta))


def test_the_live_database_is_not_the_volume_file(tmp_path):
    store = _store(tmp_path)
    saver = store.open()
    _put(saver)
    # Nothing reaches the Volume until save().
    assert not os.path.exists(store.path)
    store.save()
    assert len(_ids(store.path)) == 1
    assert not os.path.exists(store.path + ".tmp")


def test_the_volume_file_is_not_written_in_wal_mode(tmp_path):
    """WAL keeps its index in shared memory, which does not survive a container.

    The pragma has to be issued after SqliteSaver.setup(), because setup()
    turns WAL back on; issued before it, the mode is silently lost and the file
    handed to the Volume is a WAL database with -wal/-shm sidecars. The file on
    disk is the witness here, not the connection the store keeps open.
    """
    store = _store(tmp_path)
    _put(store.open())
    store.save()
    assert _journal_mode(store.path) == "delete"
    assert not os.path.exists(store.path + "-wal")
    assert not os.path.exists(store.path + "-shm")


def test_trimming_keeps_the_whole_conversation(tmp_path):
    store = _store(tmp_path)
    graph = _graph(store.open())
    for i in range(12):
        _turn(graph, i)
        store.save()
    msgs = _messages(graph)
    assert len(msgs) == 24
    assert msgs[0] == "turn 0" and msgs[-2] == "turn 11"
    # Old checkpoints went; only the chain back to the last full copy stays.
    assert len(_ids(store.path)) < 12


def test_a_new_container_rebuilds_the_conversation_from_the_trimmed_file(tmp_path):
    store = _store(tmp_path)
    graph = _graph(store.open())
    for i in range(10):
        _turn(graph, i)
        store.save()
    before = _messages(graph)

    second = SqliteCheckpoints(store.path, local_path=str(tmp_path / "other.db"))
    assert _messages(_graph(second.open())) == before


def test_trimmed_space_is_given_back(tmp_path):
    store = _store(tmp_path)
    graph = _graph(store.open(), snapshot_frequency=2, pad="y" * 50_000)
    for i in range(20):
        _turn(graph, i)
        store.save()
    # Untrimmed, the full copies alone would be about 20 x (20 x 50 KB) / 2,
    # around 10 MB. Trimmed, about one full copy (~1 MB) remains.
    assert os.path.getsize(store.path) < 3_000_000
    assert len(_messages(graph)) == 40


def test_a_wrong_trim_is_undone(tmp_path, monkeypatch):
    """The safety net: if the chain walk ever keeps too little, LangGraph's
    rebuild comes out different and the delete is rolled back."""
    store = _store(tmp_path)
    graph = _graph(store.open())
    i = 0
    while True:  # until the newest checkpoint is a note, not a full copy
        _turn(graph, i)
        i += 1
        if i > 3 and _head_is_a_note(store):
            break
    before = _messages(graph)
    rows_before = len(_local_ids(store))
    monkeypatch.setattr(cp_mod, "_needed_chain", lambda rows: {rows[0][0]})  # the naive keep-latest
    store.save()
    assert _messages(graph) == before
    assert len(_ids(store.path)) == rows_before


def test_a_thread_without_a_full_copy_yet_is_left_whole(tmp_path):
    store = _store(tmp_path)
    graph = _graph(store.open(), snapshot_frequency=1000)
    for i in range(5):
        _turn(graph, i)
        store.save()
    assert len(_ids(store.path)) == len(_local_ids(store)) >= 5
    assert len(_messages(graph)) == 10


def test_a_new_container_starts_from_the_saved_file(tmp_path):
    first = _store(tmp_path)
    kept = _put(first.open())
    first.save()

    second = SqliteCheckpoints(first.path, local_path=str(tmp_path / "other.db"))
    assert second.open().get_tuple(THREAD).checkpoint["id"] == kept


def test_an_unreadable_volume_file_does_not_kill_the_next_start(tmp_path):
    """The other half of 2026-11-30: the fix stops new corruption, but a file
    already broken (written before it, or by anything else) is unreadable and
    cannot be repaired by reading. open() runs inside the container's setup,
    so raising there means every later turn dies before it starts. It must
    start an empty thread instead, and keep the bad file."""
    store = _store(tmp_path)
    with open(store.path, "wb") as f:
        f.write(b"this is not a database" * 100)

    saver = store.open()  # must not raise

    kept = _put(saver, "after the break")
    assert saver.get_tuple(THREAD).checkpoint["id"] == kept

    aside = [p for p in os.listdir(os.path.dirname(store.path)) if ".corrupt-" in p]
    assert len(aside) == 1, aside
    with open(os.path.join(os.path.dirname(store.path), aside[0]), "rb") as f:
        assert f.read(10) == b"this is no"

    # And the empty thread saves back over the Volume file, so the next
    # container opens a working one.
    store.save()
    third = SqliteCheckpoints(store.path, local_path=str(tmp_path / "third.db"))
    assert third.open().get_tuple(THREAD).checkpoint["id"] == kept


def test_a_locked_database_is_not_quarantined(tmp_path, monkeypatch):
    """sqlite3.DatabaseError also covers "database is locked", disk I/O and
    "unable to open" — none of which mean the bytes are bad. Quarantining on
    those would move a healthy conversation aside for a passing glitch, so
    only SQLITE_CORRUPT (11) and SQLITE_NOTADB (26) may trigger it; the rest
    must propagate untouched and leave the file where it was."""
    store = _store(tmp_path)
    kept = _put(store.open(), "before the glitch")
    store.save()

    class _Locked(sqlite3.OperationalError):
        sqlite_errorcode = sqlite3.SQLITE_BUSY
        sqlite_errorname = "SQLITE_BUSY"

    def boom(self, conn):
        raise _Locked("database is locked")

    monkeypatch.setattr(SqliteCheckpoints, "_copy_volume_file", boom)

    second = SqliteCheckpoints(store.path, local_path=str(tmp_path / "second.db"))
    try:
        second.open()
    except _Locked:
        pass
    else:
        raise AssertionError("a locked database must not be swallowed")

    assert os.path.exists(store.path), "the healthy file was moved aside"
    assert not [p for p in os.listdir(tmp_path) if ".corrupt-" in p]
    monkeypatch.undo()
    third = SqliteCheckpoints(store.path, local_path=str(tmp_path / "third.db"))
    assert third.open().get_tuple(THREAD).checkpoint["id"] == kept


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

    def stream(self, invoke_input, config=None, stream_mode=None, durability=None):
        if self.raises:
            raise self.raises
        yield {"messages": [_Msg("done for now")]}


class _Msg:
    def __init__(self, content):
        self.content = content
        self.type = "ai"


def _run(monkeypatch, graph, checkpoints, owner_facing=True, **deps):
    from types import SimpleNamespace

    from sudarshana.core import agent as agent_mod

    for name in ("_asks_context", "_inbox_intake_context"):
        monkeypatch.setattr(agent_mod, name, lambda *a: "")
    monkeypatch.setattr(agent_mod, "_roadmap_context", lambda: "roadmap")
    monkeypatch.setattr(agent_mod, "_maintain_knowledge", lambda: None)
    from langchain_core.callbacks import BaseCallbackHandler

    monkeypatch.setattr(agent_mod, "_build_call_logger", lambda trigger: BaseCallbackHandler())
    monkeypatch.setattr(agent_mod, "_build_timing_handler", lambda: BaseCallbackHandler())
    monkeypatch.setattr(agent_mod, "_final_message", lambda msgs: msgs[-1].content)
    monkeypatch.setattr(agent_mod, "_format_blurb", lambda msgs: "")
    a = SimpleNamespace(graph=graph, deps=SimpleNamespace(checkpoints=checkpoints, **deps), turn_key=None)
    return agent_mod.run_turn(a, "hello", "hourly", "turn:1", owner_facing=owner_facing)


def test_a_reset_is_handed_out_once_then_forgotten(tmp_path):
    """An empty thread cannot report its own reset — nobody is left to
    remember it. The store holds the note instead, and hands it out exactly
    once; a store that never reset has nothing to say."""
    fresh = _store(tmp_path)
    fresh.open()
    assert fresh.take_reset_note() is None

    other = tmp_path / "other"
    other.mkdir()
    store = _store(other)
    with open(store.path, "wb") as f:
        f.write(b"this is not a database" * 100)
    store.open()

    note = store.take_reset_note()
    assert note is not None, "a reset must leave a note behind"
    assert "unreadable and was reset" in note
    assert store.path + ".corrupt-" in note, note
    assert store.take_reset_note() is None, "the note must not be repeated"


def test_a_reset_is_told_in_the_next_reply(monkeypatch):
    """A reset leaves an empty thread, so the turn after it has no way to
    know it happened — the reply has to say so, or it reaches Telegram as if
    nothing were wrong. It must say so once, and only once."""
    cps = _FakeCheckpoints()
    kept = "the conversation history was unreadable and was reset; the old file is kept at /vol/checkpoints.db.corrupt-20261205T060000"

    def take_reset_note():
        note, cps.reset = cps.reset, None
        return note

    cps.reset = kept
    cps.take_reset_note = take_reset_note

    first = _run(monkeypatch, _Graph(), cps)
    assert first.reply == f"done for now\n\n[{kept}]"

    second = _run(monkeypatch, _Graph(), cps)
    assert second.reply == "done for now", "the note must not be repeated"


def test_a_reset_note_waits_for_a_reply_to_the_owner(monkeypatch):
    """An A2A turn's reply goes to another agent. The note must not go with
    it: it stays in the store for the owner's next reply."""
    cps = _FakeCheckpoints()
    kept = "the conversation history was unreadable and was reset"

    def take_reset_note():
        note, cps.reset = cps.reset, None
        return note

    cps.reset = kept
    cps.take_reset_note = take_reset_note

    to_agent = _run(monkeypatch, _Graph(), cps, owner_facing=False)
    assert to_agent.reply == "done for now"
    to_owner = _run(monkeypatch, _Graph(), cps)
    assert to_owner.reply == "done for now\n\n[" + kept + "]"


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


def test_the_thread_is_on_the_volume_before_a_tool_runs(monkeypatch, tmp_path):
    """A turn Modal kills at its timeout runs no except or finally, so a
    save at turn end never happens. On 2026-12-06 four turns in a row were
    killed mid-gate, each started from the same thread and reran the same
    gate. The save before each tool call is what breaks that loop: while
    the tool runs, the Volume already holds the call that started it."""
    from langchain_core.messages import ToolMessage

    store = _store(tmp_path)
    seen_from_volume = []

    def model(state):
        if any(isinstance(m, ToolMessage) for m in state["messages"]):
            return {"messages": [AIMessage("gate finished", id="a2")]}
        return {"messages": [AIMessage("", id="a1", tool_calls=[{"name": "gate", "args": {}, "id": "c1"}])]}

    def tools(state):
        # The turn would be killed here. Read what the Volume holds now.
        fresh = SqliteCheckpoints(store.path, local_path=str(tmp_path / "reader.db"))
        msgs = _graph(fresh.open()).get_state(THREAD).values.get("messages", [])
        seen_from_volume.append([getattr(m, "tool_calls", None) and m.tool_calls[0]["id"] for m in msgs])
        return {"messages": [ToolMessage("ok", tool_call_id="c1")]}

    from deepagents.graph import _messages_delta_reducer

    class State(TypedDict):
        messages: Annotated[list[AnyMessage], DeltaChannel(_messages_delta_reducer, snapshot_frequency=3)]

    g = StateGraph(State)
    g.add_node("model", model)
    g.add_node("tools", tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    g.add_edge("tools", "model")
    graph = g.compile(checkpointer=store.open())

    commits = []
    storage = SimpleNamespace(commit=lambda: commits.append("commit"))
    monkeypatch.setattr("sudarshana.core.agent.CONVERSATION_THREAD", {"configurable": THREAD["configurable"]})
    result = _run(monkeypatch, graph, store, storage=storage)

    assert result.reply == "gate finished"
    # One look, from inside the one tool run: the thread on the Volume ends
    # with the call that started it (run_turn's own system and user
    # messages come before it).
    assert len(seen_from_volume) == 1 and seen_from_volume[0][-1] == "c1", seen_from_volume
    assert commits == ["commit"], "one save before the one tool round"
