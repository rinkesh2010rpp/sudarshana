"""CheckpointStore port on a SQLite file (LangGraph's SqliteSaver).

The live database is a copy on the container's own disk, never the file on
the Volume. open() copies the Volume file in; save() trims old checkpoints
and puts the file back with one rename; discard() throws away what a failed
turn wrote.

Why: on 2026-11-30 a turn crashed (OpenRouter 402) while SQLite was writing
straight into the Volume file, and the Volume was committed mid-write. The
file was left pointing past its own end ("database disk image is malformed"),
and every turn after it failed for two days. With the rename, a Volume commit
sees either the old file or the new one, never half of one.

The file was also 35 GB: every turn added a checkpoint and none were ever
deleted, though a turn only ever loads the newest. save() keeps the last
KEEP_CHECKPOINTS and hands the freed pages back (auto_vacuum), so the file
stays at about the size of one checkpoint.
"""
import os
import sqlite3
import tempfile

# A turn loads only the newest checkpoint; the rest are spares in case the
# newest is ever bad.
KEEP_CHECKPOINTS = 3


class SqliteCheckpoints:
    def __init__(self, path: str, local_path: str | None = None, keep: int = KEEP_CHECKPOINTS):
        self.path = path  # the durable copy, on the Volume
        self.local_path = local_path or os.path.join(
            tempfile.gettempdir(), f"sudarshana-checkpoints-{os.getpid()}.db"
        )
        self.keep = keep
        self._conn = None

    def open(self):
        from langgraph.checkpoint.sqlite import SqliteSaver

        _remove(self.local_path)
        conn = sqlite3.connect(self.local_path, check_same_thread=False)
        if os.path.exists(self.path):
            # The backup API, not a file copy: it reads a consistent snapshot.
            src = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            try:
                src.backup(conn)
            finally:
                src.close()
        # Takes effect only on a new file. An old file without it still gets
        # trimmed; it just never shrinks (VACUUM it once by hand).
        conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        conn.execute("PRAGMA journal_mode=DELETE")
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()
        self._conn = conn
        return checkpointer

    def save(self) -> None:
        """Trim old checkpoints and put the file back on the Volume in one
        rename. The caller's storage commit then makes it durable."""
        conn = self._conn
        _prune(conn, self.keep)
        tmp = self.path + ".tmp"
        _remove(tmp)
        dst = sqlite3.connect(tmp)
        try:
            conn.backup(dst)
        finally:
            dst.close()
        os.replace(tmp, self.path)

    def discard(self) -> None:
        """Roll the local copy back to the last saved file, dropping what a
        failed turn wrote. The live connection stays open (the graph holds
        it), so the old file is restored into it."""
        conn = self._conn
        if os.path.exists(self.path):
            src = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            try:
                src.backup(conn)
            finally:
                src.close()


def _prune(conn, keep: int) -> None:
    """Delete all but the newest `keep` checkpoints of each thread, and their
    pending writes. Checkpoint ids sort by time, as LangGraph relies on."""
    with conn:
        conn.execute(
            """DELETE FROM checkpoints WHERE rowid IN (
                 SELECT rowid FROM (
                   SELECT rowid, ROW_NUMBER() OVER (
                     PARTITION BY thread_id, checkpoint_ns ORDER BY checkpoint_id DESC
                   ) AS n FROM checkpoints
                 ) WHERE n > ?
               )""",
            (keep,),
        )
        conn.execute(
            """DELETE FROM writes WHERE NOT EXISTS (
                 SELECT 1 FROM checkpoints c
                 WHERE c.thread_id = writes.thread_id
                   AND c.checkpoint_ns = writes.checkpoint_ns
                   AND c.checkpoint_id = writes.checkpoint_id
               )"""
        )
    # It frees one page per row stepped, so step through them all.
    conn.execute("PRAGMA incremental_vacuum").fetchall()


def _remove(path: str) -> None:
    for p in (path, path + "-journal"):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
