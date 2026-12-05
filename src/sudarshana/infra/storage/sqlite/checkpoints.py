"""CheckpointStore port on a SQLite file (LangGraph's SqliteSaver).

The live database is a copy on the container's own disk, never the file on
the Volume. open() copies the Volume file in; save() trims old checkpoints
and puts the file back with one rename, after every turn, crashed or not.

Why: on 2026-11-30 a turn crashed (OpenRouter 402) while SQLite was writing
straight into the Volume file, and the Volume was committed mid-write. The
file was left pointing past its own end ("database disk image is malformed"),
and every turn after it failed for two days. With the rename, a Volume commit
sees either the old file or the new one, never half of one.

The file was also 35 GB, because no checkpoint was ever deleted. Most are
small: LangGraph stores the conversation (a "delta channel") as only the new
messages per turn, plus, every so often, a full copy of the whole history.
Loading the newest checkpoint starts from the nearest full copy and replays
the notes after it, so "keep the newest few" would silently empty the
history. save() keeps the newest checkpoint and every ancestor back to that
full copy, deletes the rest, and hands the freed pages back (auto_vacuum).
It asks LangGraph to rebuild the history before and after the delete, and
undoes the delete if the two differ.
"""
import json
import os
import sqlite3
import tempfile
import time
import traceback


# The two errors that mean the bytes themselves are unusable. Every other
# sqlite3.DatabaseError ("database is locked", disk I/O, "unable to open") is
# a condition of the moment, and open() re-raises it rather than quarantining.
_UNREADABLE = frozenset({sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB})


class SqliteCheckpoints:
    def __init__(self, path: str, local_path: str | None = None):
        self.path = path  # the durable copy, on the Volume
        self.local_path = local_path or os.path.join(
            tempfile.gettempdir(), f"sudarshana-checkpoints-{os.getpid()}.db"
        )
        self._conn = None
        self._saver = None
        # Set when open() had to quarantine an unreadable file; run_turn
        # takes it once and puts it in its reply (see take_reset_note).
        self.reset_note = None

    def open(self):
        """Open the conversation, and never let a corrupt file stop it.

        The rename in save() means this build cannot commit half a file, but a
        file written before that fix (or by anything else) can still be
        unreadable. Reading it cannot repair it, and raising here happens
        inside the container's setup: every later turn then dies before it
        starts and nothing says why — the two silent days of 2026-11-30. So a
        corrupt file is moved aside (kept, not deleted) and the thread starts
        empty; losing the history is the small loss.

        Only corruption is quarantined. sqlite3.DatabaseError is also what a
        locked database, a disk I/O failure or an unopenable path raise, and
        moving a healthy file aside for one of those would lose a good
        conversation for a passing glitch — so anything that is not
        SQLITE_CORRUPT or SQLITE_NOTADB is re-raised as before.
        """
        try:
            return self._open()
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            # An extended code keeps its primary one in the low byte
            # (SQLITE_CORRUPT_VTAB = 267, for instance).
            if code is None or (code & 0xFF) not in _UNREADABLE:
                raise
            traceback.print_exc()
            if os.path.exists(self.path):
                self._quarantine()
            return self._open()

    def _copy_volume_file(self, conn) -> None:
        """Copy the Volume file into the local one.

        The backup API, not a file copy: it reads a consistent snapshot. This
        is the step that reads somebody else's bytes, so it is also the step
        that raises when those bytes are unreadable.
        """
        src = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            src.backup(conn)
        finally:
            src.close()

    def _open(self):
        from langgraph.checkpoint.sqlite import SqliteSaver

        _remove(self.local_path)
        conn = sqlite3.connect(self.local_path, check_same_thread=False)
        try:
            if os.path.exists(self.path):
                self._copy_volume_file(conn)
            # Takes effect only on a new file. An old file without it still gets
            # trimmed; it just never shrinks (VACUUM it once by hand).
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            checkpointer = SqliteSaver(conn)
            checkpointer.setup()
            # After setup(), never before: setup() turns WAL back on, silently
            # undoing this pragma. WAL keeps its index in shared memory (-wal and
            # -shm files beside the database), which means nothing across a
            # container boundary, and save() hands the Volume a backup of whichever
            # mode is in force here. Measured: mode is wal after setup() and delete
            # once this line runs; the file written by save() then carries delete.
            conn.execute("PRAGMA journal_mode=DELETE")
        except BaseException:
            # Leave no half-built handle behind for a retry to trip over.
            conn.close()
            _remove(self.local_path)
            raise
        self._conn = conn
        self._saver = checkpointer
        return checkpointer

    def _quarantine(self) -> None:
        """Move the unreadable Volume file aside, keeping it for inspection."""
        aside = f"{self.path}.corrupt-{time.strftime('%Y%m%dT%H%M%S')}"
        try:
            os.replace(self.path, aside)
        except OSError:
            traceback.print_exc()
            # Nothing left to open: an empty database is better than a dead
            # container, and the traceback above says what was lost.
            _remove(self.path)
            aside = "(could not be renamed; removed)"
        if aside.startswith("("):
            self.reset_note = (
                "the conversation history was unreadable and was reset; "
                "nothing of the old file could be kept"
            )
        else:
            self.reset_note = (
                f"the conversation history was unreadable and was reset; "
                f"the old file is kept at {aside}"
            )
        print(f"checkpoints: unreadable database {aside}; starting an empty thread")

    def take_reset_note(self) -> str | None:
        """The note from a reset, handed out once, then forgotten.

        A reset leaves an empty thread, so the turn that follows cannot know
        it happened — nobody is left to remember. The note has to travel
        outside the conversation: run_turn takes it and adds it to its reply,
        which reaches the owner on Telegram. Once taken it is cleared, so
        later turns do not repeat it.
        """
        note, self.reset_note = self.reset_note, None
        return note

    def save(self) -> None:
        """Trim old checkpoints and put the file back on the Volume in one
        rename. The caller's storage commit then makes it durable. A failed
        trim is logged and skipped: the file is saved untrimmed."""
        conn = self._conn
        try:
            _prune(self._saver, conn)
        except Exception:  # noqa: BLE001 — never lose a save over a trim
            traceback.print_exc()
            conn.rollback()  # drop a half-done trim, keep the turn's own save
        tmp = self.path + ".tmp"
        _remove(tmp)
        dst = sqlite3.connect(tmp)
        try:
            conn.backup(dst)
        finally:
            dst.close()
        os.replace(tmp, self.path)


def _prune(saver, conn) -> int:
    """Delete checkpoints the newest one no longer needs, per thread and
    namespace, plus their writes. Returns how many were deleted."""
    deleted = 0
    groups = conn.execute("SELECT DISTINCT thread_id, checkpoint_ns FROM checkpoints").fetchall()
    for thread_id, ns in groups:
        rows = conn.execute(
            "SELECT checkpoint_id, parent_checkpoint_id, metadata FROM checkpoints "
            "WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY checkpoint_id DESC",
            (thread_id, ns),
        ).fetchall()
        keep = _needed_chain(rows)
        drop = [r[0] for r in rows if r[0] not in keep]
        if not drop:
            continue
        head = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": rows[0][0]}}
        channels = list(_counters(rows[0][2]))
        before = _history_shape(saver, head, channels)
        conn.execute("SAVEPOINT prune")
        conn.executemany(
            "DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
            [(thread_id, ns, cid) for cid in drop],
        )
        conn.executemany(
            "DELETE FROM writes WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
            [(thread_id, ns, cid) for cid in drop],
        )
        if _history_shape(saver, head, channels) != before:
            # The walk was wrong somehow; keep everything rather than guess.
            conn.execute("ROLLBACK TO prune")
            conn.execute("RELEASE prune")
            print(f"[checkpoints] trim of {thread_id!r} would change the history — skipped")
            continue
        conn.execute("RELEASE prune")
        deleted += len(drop)
    conn.commit()
    # It frees one page per row stepped, so step through them all.
    conn.execute("PRAGMA incremental_vacuum").fetchall()
    return deleted


def _needed_chain(rows) -> set[str]:
    """The ids the newest checkpoint needs: itself, and its ancestors back
    to the one where every delta channel last wrote a full copy. A channel
    is missing from a checkpoint's `counters_since_delta_snapshot` exactly
    when its full copy was written there (or the thread predates delta
    channels, when every checkpoint holds full values). With no full copy
    on the chain, everything is needed."""
    by_id = {cid: (parent, meta) for cid, parent, meta in rows}
    head = rows[0][0]
    waiting = set(_counters(by_id[head][1]))
    keep, cid = {head}, by_id[head][0]
    while waiting:
        if cid is None or cid not in by_id:
            return set(by_id)  # chain ends before every full copy: keep all
        keep.add(cid)
        parent, meta = by_id[cid]
        waiting &= set(_counters(meta))
        cid = parent
    return keep


def _counters(metadata) -> dict:
    try:
        meta = json.loads(metadata) if metadata else {}
    except (TypeError, ValueError):
        return {}
    return meta.get("counters_since_delta_snapshot") or {}


def _history_shape(saver, config, channels):
    """What LangGraph rebuilds each delta channel from: whether it found a
    full copy, how big it is, and how many notes follow it."""
    if not channels:
        return None
    hist = saver.get_delta_channel_history(config=config, channels=channels)
    shape = {}
    for ch, h in hist.items():
        seed = h.get("seed")
        value = getattr(seed, "value", seed)
        shape[ch] = ("seed" in h, len(value) if hasattr(value, "__len__") else None, len(h["writes"]))
    return shape


def _remove(path: str) -> None:
    for p in (path, path + "-journal"):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
