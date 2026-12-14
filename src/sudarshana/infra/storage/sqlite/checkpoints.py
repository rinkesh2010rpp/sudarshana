"""CheckpointStore port on a SQLite file (LangGraph's SqliteSaver).

The live database is the file on the Volume. LangGraph writes a checkpoint
after every step (durability="sync" in run_turn) and Modal commits the
Volume in the background every few seconds, so a turn that Modal kills at
its timeout still leaves its steps in the thread. Until 2026-12-06 the live
file was a local copy saved only at turn end; killed turns then vanished
from the thread, and with Bonsai's long turns that was most turns: on
12-06 four in a row reran the same 25-minute gate and were killed again.

The cost of writing straight to the Volume: a background commit can land
mid-write and keep a torn file. That happened on 2026-11-30 (one write per
turn then, many now). So save(), at the end of every turn, puts a copy of
the file next to it (checkpoints.db.bak, replaced whole with one rename),
and open() restores that copy when the live file is unreadable. A torn file
then costs the turns since the last backup, not the whole history. A
timeout is far more common than a torn file, which is the trade.

The file was also 35 GB, because no checkpoint was ever deleted. Most are
small: LangGraph stores the conversation (a "delta channel") as only the new
messages per checkpoint, plus, every so often, a full copy of the whole
history. Loading the newest checkpoint starts from the nearest full copy and
replays the notes after it, so "keep the newest few" would silently empty
the history. save() keeps the newest checkpoint and every ancestor back to
that full copy, deletes the rest, and hands the freed pages back
(auto_vacuum). It asks LangGraph to rebuild the history before and after
the delete, and undoes the delete if the two differ.
"""
import json
import os
import sqlite3
import time
import traceback


# The two errors that mean the bytes themselves are unusable. Every other
# sqlite3.DatabaseError ("database is locked", disk I/O, "unable to open") is
# a condition of the moment, and open() re-raises it rather than quarantining.
_UNREADABLE = frozenset({sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB})


class _Corrupt(sqlite3.DatabaseError):
    """quick_check found damage that opening the file did not trip over."""
    sqlite_errorcode = sqlite3.SQLITE_CORRUPT


def _unreadable(exc: sqlite3.DatabaseError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    # An extended code keeps its primary one in the low byte
    # (SQLITE_CORRUPT_VTAB = 267, for instance).
    return code is not None and (code & 0xFF) in _UNREADABLE


class SqliteCheckpoints:
    def __init__(self, path: str, backup_path: str | None = None):
        self.path = path  # the live file, on the Volume
        self.backup_path = backup_path or path + ".bak"  # as of the last turn end
        self._conn = None
        self._saver = None
        # Set when open() found the file unreadable; run_turn takes it once
        # and puts it in its reply (see take_reset_note).
        self.reset_note = None

    def open(self):
        """Open the conversation, and never let a corrupt file stop it.

        An unreadable file is moved aside (kept, not deleted) and the backup
        from the last turn end takes its place; with no usable backup the
        thread starts empty. Raising here instead would happen inside the
        container's setup: every later turn would die before it starts and
        nothing would say why — the two silent days of 2026-11-30.

        Only corruption counts. sqlite3.DatabaseError is also what a locked
        database, a disk I/O failure or an unopenable path raise, and moving
        a healthy file aside for one of those would lose a good conversation
        for a passing glitch — so anything else is re-raised.
        """
        try:
            return self._open()
        except sqlite3.DatabaseError as exc:
            if not _unreadable(exc):
                raise
            traceback.print_exc()
        aside = self._quarantine(self.path)
        if self._restore_backup():
            try:
                saver = self._open()
            except sqlite3.DatabaseError as exc:
                if not _unreadable(exc):
                    raise
                traceback.print_exc()
                self._quarantine(self.path)
            else:
                self.reset_note = (
                    "the conversation history was unreadable and was restored from the copy "
                    f"saved at the end of the last finished turn; anything after that is lost. {aside}"
                )
                print(f"checkpoints: unreadable database; restored the backup. {aside}")
                return saver
        self.reset_note = f"the conversation history was unreadable and was reset; {aside}"
        print(f"checkpoints: unreadable database and no usable backup; starting an empty thread. {aside}")
        return self._open()

    def _open(self):
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(self.path, check_same_thread=False)
        try:
            # Takes effect only on a new file. An old file without it still gets
            # trimmed; it just never shrinks (VACUUM it once by hand).
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            checkpointer = SqliteSaver(conn)
            checkpointer.setup()
            # After setup(), never before: setup() turns WAL back on, silently
            # undoing this pragma. WAL keeps its index in shared memory (-wal and
            # -shm files beside the database), which means nothing across a
            # container boundary.
            conn.execute("PRAGMA journal_mode=DELETE")
            # A torn file can open fine and break only when a page is read,
            # mid-turn. Find it here, where it can still be restored.
            result = conn.execute("PRAGMA quick_check").fetchone()[0]
            if result != "ok":
                raise _Corrupt(f"quick_check: {result}")
        except BaseException:
            # Leave no half-built handle behind for a retry to trip over.
            conn.close()
            raise
        self._conn = conn
        self._saver = checkpointer
        return checkpointer

    def _restore_backup(self) -> bool:
        """Put the last turn-end copy in place of the live file. False when
        there is none or it cannot be read."""
        if not os.path.exists(self.backup_path):
            return False
        tmp = self.path + ".tmp"
        _remove(tmp)
        try:
            src = sqlite3.connect(f"file:{self.backup_path}?mode=ro", uri=True)
            dst = sqlite3.connect(tmp)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
        except sqlite3.DatabaseError:
            traceback.print_exc()
            _remove(tmp)
            return False
        os.replace(tmp, self.path)
        return True

    def _quarantine(self, path: str) -> str:
        """Move an unreadable file aside, keeping it for inspection. Returns
        a sentence saying where it went."""
        aside = f"{path}.corrupt-{time.strftime('%Y%m%dT%H%M%S')}"
        try:
            os.replace(path, aside)
        except OSError:
            traceback.print_exc()
            # Nothing left to open: an empty database is better than a dead
            # container, and the traceback above says what was lost.
            _remove(path)
            return "The broken file could not be renamed and was removed."
        _remove(path)  # its -journal belongs to the broken file, not the next one
        return f"The broken file is kept at {aside}."

    def take_reset_note(self) -> str | None:
        """The note from a reset, handed out once, then forgotten.

        A reset leaves a thread that cannot know it happened — nobody is left
        to remember. The note has to travel outside the conversation:
        run_turn takes it and adds it to its reply, which reaches the owner on
        their chat channel (an A2A turn sends it to the owner instead). Once
        taken it is cleared, so later turns do not repeat it.
        """
        note, self.reset_note = self.reset_note, None
        return note

    def save(self) -> None:
        """At turn end: trim old checkpoints, then replace the backup with a
        copy of the live file in one rename, so a torn live file costs only
        the turns since. A failed trim is logged and skipped: the file is
        backed up untrimmed."""
        conn = self._conn
        try:
            _prune(self._saver, conn)
        except Exception:  # noqa: BLE001 — never lose a save over a trim
            traceback.print_exc()
            conn.rollback()  # drop a half-done trim, keep the turn's own writes
        tmp = self.backup_path + ".tmp"
        _remove(tmp)
        dst = sqlite3.connect(tmp)
        try:
            conn.backup(dst)
        finally:
            dst.close()
        os.replace(tmp, self.backup_path)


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
