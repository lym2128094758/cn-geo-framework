"""Atomic stage records and durable, append-only attempt history."""

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(dump(row) + "\n")
    os.replace(temp, path)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@contextmanager
def run_lock(work):
    """Release automatically even if the worker is killed."""
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Store:
    def __init__(self, work, fingerprint):
        self.work = work
        self.db = sqlite3.connect(work / "state.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS epoch(fingerprint TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS attempts(
                id INTEGER PRIMARY KEY, stage TEXT, task TEXT, started TEXT,
                finished TEXT, status TEXT, request TEXT, result TEXT);
            CREATE INDEX IF NOT EXISTS by_task ON attempts(stage, task, id);
        """)
        prior = self.db.execute("SELECT fingerprint FROM epoch").fetchone()
        if prior and prior[0] != fingerprint:
            self.db.close()
            raise ValueError("登记信息、输入清单或规范已变化，请为新一轮指定新的 work")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO epoch VALUES(?)", (fingerprint,))

    def latest(self, stage, key):
        row = self.db.execute(
            "SELECT * FROM attempts WHERE stage=? AND task=? ORDER BY id DESC LIMIT 1",
            (stage, dump(key)),
        ).fetchone()
        return self.unpack(row) if row else None

    @staticmethod
    def unpack(row):
        result = dict(row)
        for name in ("task", "request", "result"):
            result[name] = json.loads(result[name]) if result[name] else None
        return result

    def records(self, stage):
        rows = self.db.execute(
            """
            SELECT * FROM attempts WHERE id IN
            (SELECT max(id) FROM attempts WHERE stage=? GROUP BY task) ORDER BY id
        """,
            (stage,),
        )
        return [self.unpack(row) for row in rows]

    def record(self, stage, key, request, action, *, retry=False, renew=False):
        prior = self.latest(stage, key)
        if prior:
            if (
                not renew
                and prior["status"] != "running"
                and not (retry and prior["status"] in ("failed", "returned", "warning"))
            ):
                return prior
            if prior["status"] == "running":
                self.finish(prior["id"], "failed", {"reason": "interrupted"})
        with self.db:
            attempt = self.db.execute(
                "INSERT INTO attempts(stage,task,started,status,request) VALUES(?,?,?,?,?)",
                (stage, dump(key), now(), "running", dump(request)),
            ).lastrowid
        try:
            status, result = action(attempt)
        except Exception as exc:
            self.finish(attempt, "failed", {"reason": str(exc)})
            raise
        self.finish(attempt, status, result)
        return self.latest(stage, key)

    def finish(self, attempt, status, result):
        with self.db:
            self.db.execute(
                "UPDATE attempts SET finished=?,status=?,result=? WHERE id=?",
                (now(), status, dump(result), attempt),
            )

    def export(self):
        for name, where, args in (
            ("attempts", "", ()),
            ("failures", "WHERE status='failed'", ()),
            ("returns", "WHERE status='returned'", ()),
            ("warnings", "WHERE status='warning'", ()),
        ):
            rows = self.db.execute(
                "SELECT * FROM attempts " + where + " ORDER BY id", args
            )
            write_rows(self.work / (name + ".jsonl"), (self.unpack(r) for r in rows))

    def material_revision(self):
        rows = self.db.execute(
            "SELECT id, status, finished FROM attempts WHERE stage != 'search' ORDER BY id"
        )
        return digest([tuple(row) for row in rows])
