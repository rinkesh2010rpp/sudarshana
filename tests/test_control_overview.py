"""/api/control/overview: the assembled health view the panel reads.

Builds the real control app (interfaces/http/control.py) with fake deps and
forward-auth stubbed to the owner, against a temp directory. No network, no Modal.

Why: the endpoint joins four sources — the status Dict, asks.json, the logs and
the roadmap — and each has a failure mode in which "I could not read this"
stands in for "there is nothing here": a quiet, healthy-looking panel while the
agent has gone blind. These pin the shape, the health verdict, and the error
field that keeps a blind read from rendering as zeros and an empty list.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from conftest import fake_deps
from sudarshana.interfaces.http import control

AUTH = {"Authorization": "Bearer t"}


class _Store:
    """deps.status_kv: turn:* records plus `current`; `fail` makes the read raise."""

    def __init__(self):
        self.data = {}
        self.fail = False

    def get(self, key, default=None):
        if self.fail:
            raise RuntimeError("status store did not answer")
        return self.data.get(key, default)

    def put(self, key, value):
        self.data[key] = value

    def items(self):
        if self.fail:
            raise RuntimeError("status store did not answer")
        return list(self.data.items())


class _Resp:
    status_code = 200

    def json(self):
        return {"email": "owner@example.com"}


def _ago(seconds: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat(timespec="seconds")


@pytest.fixture()
def env(monkeypatch, patch_all, tmp_path):
    from fastapi.testclient import TestClient
    import requests

    monkeypatch.setenv("CONTROL_OWNER_EMAIL", "owner@example.com")
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp())
    root = tmp_path.as_posix()
    for name, val in {
        "VOLUME_PATH": root,
        "ROADMAP_PATH": f"{root}/memory/roadmap.json",
        "ASKS_PATH": f"{root}/memory/asks.json",
        "ACTIONS_DIR": f"{root}/actions",
        "ACTIONS_ARCHIVE_DIR": f"{root}/actions/archive",
    }.items():
        patch_all(name, val)
    store = _Store()
    deps = fake_deps(lambda name: store if name == "sudarshana-status" else _Store())
    client = TestClient(control.create_control_app(deps))
    return SimpleNamespace(root=tmp_path, store=store, deps=deps, client=client)


def _overview(env) -> dict:
    resp = env.client.get("/api/control/overview", headers=AUTH)
    assert resp.status_code == 200
    return resp.json()


def test_the_overview_needs_the_owner(env):
    assert env.client.get("/api/control/overview").status_code == 401
    assert env.client.get("/api/control/overview", headers={"Authorization": "Basic t"}).status_code == 401


def test_shape_and_a_healthy_verdict(env):
    env.store.put("current", {"state": "running-hourly", "since": _ago(1800)})
    env.store.put("turn:1", {"started": _ago(400), "ended": _ago(100), "outcome": "done"})
    env.store.put("turn:2", {"started": _ago(60), "ended": None, "outcome": "running"})
    body = _overview(env)
    assert body["ok"] is True
    assert set(body) >= {
        "ok", "generated_at", "health", "asks", "asks_error",
        "recent_work", "recent_work_error", "report",
    }
    health = body["health"]
    assert set(health) >= {
        "ok", "state", "since", "last_cycle", "last_outcome",
        "turns_today", "errors_24h", "records_error",
    }
    assert health["ok"] is True
    assert health["state"] == "running-hourly"
    # A live turn inside the zombie TTL is running, not an error.
    assert health["errors_24h"] == 0
    assert health["turns_today"] == 2
    assert health["records_error"] is None
    assert health["last_outcome"] == "running"


def test_errors_24h_counts_died_and_failed_turns_only(env):
    env.store.put("turn:1", {"started": _ago(600), "ended": _ago(300), "outcome": "done"})
    env.store.put("turn:2", {"started": _ago(3000), "ended": None, "outcome": "running"})  # past TTL: dead
    env.store.put("turn:3", {"started": _ago(400), "ended": _ago(100), "outcome": "step-limit"})
    env.store.put("turn:4", {"started": _ago(30), "ended": None, "outcome": "running"})  # live
    env.store.put("turn:5", {"started": _ago(90000), "ended": _ago(89900), "outcome": "failed"})  # >24h ago
    health = _overview(env)["health"]
    assert health["errors_24h"] == 2
    assert health["ok"] is False


def test_a_status_store_that_does_not_answer_says_so(env):
    env.store.fail = True
    body = _overview(env)
    health = body["health"]
    assert health["records_error"]  # a reason, never None
    assert health["ok"] is False
    assert body["report"] is None
    assert health["turns_today"] == 0


def test_an_empty_store_is_not_a_blind_one(env):
    body = _overview(env)
    health = body["health"]
    assert health["records_error"] is None
    assert health["ok"] is False  # no turns at all is not "ok"
    assert health["turns_today"] == 0
    assert (body["report"] or {}).get("run") is None


def test_a_broken_asks_file_is_not_an_empty_list(env):
    p = env.root / "memory" / "asks.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    body = _overview(env)
    assert body["asks"] is None and body["asks_error"]
    p.unlink()
    body = _overview(env)
    assert body["asks"] == [] and body["asks_error"] is None


def test_a_report_shows_a_roadmap_failure_instead_of_empty_progress(env):
    env.store.put("turn:1", {
        "started": _ago(400), "ended": _ago(100), "outcome": "done", "state": "running-hourly",
        "report": {"doing": "d", "why": "w", "worked_on": ["gate-axe/t1"]},
    })
    p = env.root / "memory" / "roadmap.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    rep = _overview(env)["report"]
    assert rep is not None and rep["roadmap_error"]
    # The id is flagged missing, not silently dropped into an empty row set.
    assert rep["worked_on_detail"] == [
        {"ref": "gate-axe/t1", "initiative": "gate-axe", "missing": True}
    ]
    assert rep["project"] == ""
    p.write_text('{"initiatives": []}', encoding="utf-8")
    rep = _overview(env)["report"]
    assert rep["roadmap_error"] is None
    assert rep["worked_on_detail"][0]["missing"] is True


def test_a_log_dir_that_cannot_be_read_is_not_an_empty_timeline(env):
    body = _overview(env)
    assert body["recent_work"] is None and body["recent_work_error"]
    logs = env.root / "logs"
    logs.mkdir()
    (logs / "2026-12-19.md").write_text("## 08:0x — wrote overview tests\n", encoding="utf-8")
    body = _overview(env)
    assert body["recent_work_error"] is None
    assert body["recent_work"][0]["text"] == "wrote overview tests"
    assert body["recent_work"][0]["date"] == "2026-12-19"
