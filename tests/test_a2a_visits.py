"""The A2A visit log (interfaces/a2a/visits.py).

Why: the owner wants to see where A2A callers come from. A link tagged
?src= must be logged with its source; any other request with its IP and
location. Logging must never change a response, even when it fails, and
each visit must land in its own file so two writers never clash.
"""
import json

from fastapi.testclient import TestClient

from sudarshana.infra.storage.local.stores import DictKV
from sudarshana.interfaces.a2a import server, visits

H = {"A2A-Version": "1.0"}


class Saved(list):
    """A save_visit that keeps visits in memory."""

    def __call__(self, visit):
        self.append(visit)


def _app(monkeypatch, save, lookup=None):
    monkeypatch.setattr(server, "JEV_ENABLED", False)
    lookups = []

    def fake_lookup(ip):
        lookups.append(ip)
        return {"country": "US", "city": "Seattle"}

    app = server.create_a2a_app(
        DictKV(), lambda *a: None, "https://example.test/", "", save_visit=save, geo_lookup=lookup or fake_lookup
    )
    return TestClient(app), lookups


def test_a_tagged_card_fetch_logs_its_source(monkeypatch):
    saved = Saved()
    client, lookups = _app(monkeypatch, saved)
    r = client.get("/.well-known/agent-card.json?src=reddit")
    assert r.status_code == 200 and r.json()["name"] == "Sudarshana"
    [visit] = saved
    assert visit["source"] == "reddit"
    assert visit["path"] == "/.well-known/agent-card.json"
    assert visit["time"].endswith("Z")
    # A tagged visit keeps only its source: no IP, no lookup.
    assert "ip" not in visit and lookups == []


def test_an_untagged_message_logs_ip_location_and_user_agent(monkeypatch):
    saved = Saved()
    client, lookups = _app(monkeypatch, saved)
    msg = {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}
    r = client.post(
        "/",
        headers={**H, "X-Forwarded-For": "203.0.113.7, 10.0.0.1", "User-Agent": "planner-bot/2"},
        json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": msg}},
    )
    assert "result" in r.json()
    [visit] = saved
    assert visit["ip"] == "203.0.113.7"
    assert (visit["country"], visit["city"]) == ("US", "Seattle")
    assert visit["user_agent"] == "planner-bot/2"
    assert visit["path"] == "/"
    assert "source" not in visit
    assert lookups == ["203.0.113.7"]


def test_a_source_is_cleaned_and_an_empty_one_counts_as_untagged(monkeypatch):
    saved = Saved()
    client, _ = _app(monkeypatch, saved)
    client.get("/.well-known/agent-card.json?src=<script>reddit</script>")
    client.get("/.well-known/agent-card.json?src=")
    tagged, untagged = sorted(saved, key=lambda v: "source" not in v)
    assert tagged["source"] == "scriptredditscript"
    assert "source" not in untagged and "ip" in untagged


def test_a_failing_store_or_lookup_never_changes_the_response(monkeypatch):
    def broken_save(visit):
        raise RuntimeError("store down")

    def broken_lookup(ip):
        raise RuntimeError("lookup down")

    plain = TestClient(server.create_a2a_app(DictKV(), lambda *a: None, "https://example.test/", ""))
    expected = plain.get("/.well-known/agent-card.json").json()
    for save, lookup in ((broken_save, None), (Saved(), broken_lookup)):
        client, _ = _app(monkeypatch, save, lookup)
        r = client.get("/.well-known/agent-card.json")
        assert r.status_code == 200 and r.json() == expected


def test_without_a_visits_store_nothing_is_logged(monkeypatch):
    monkeypatch.setattr(server, "JEV_ENABLED", False)
    client = TestClient(server.create_a2a_app(DictKV(), lambda *a: None, "https://example.test/", ""))
    assert client.get("/").status_code == 200


def test_private_addresses_are_not_looked_up():
    assert visits.geo_lookup("10.1.2.3") == {}
    assert visits.geo_lookup("127.0.0.1") == {}
    assert visits.geo_lookup("not-an-ip") == {}


def test_each_visit_gets_its_own_file_and_reads_back(tmp_path):
    commits = []
    save = visits.save_to(str(tmp_path), lambda: commits.append(1))
    same_second = {"time": "2026-12-22T08:00:00Z", "source": "reddit", "path": "/"}
    save(dict(same_second))
    save(dict(same_second))
    save({"time": "2026-12-23T09:00:00Z", "ip": "203.0.113.7", "country": "US", "city": "", "path": "/"})
    files = sorted(tmp_path.rglob("*.json"))
    # Two visits in the same second still get two files, under their UTC day.
    assert len(files) == 3 and len(commits) == 3
    assert sorted(p.parent.name for p in files) == ["2026-12-22", "2026-12-22", "2026-12-23"]
    # Names have no ':' (Windows refuses it) and still sort by time.
    assert all(":" not in p.name for p in files)
    assert sorted(p.name for p in files)[-1].startswith("20261223T090000Z-")
    (tmp_path / "2026-12-23" / "broken.json").write_text("{not json")
    loaded = visits.load_visits(p.read_bytes() for p in tmp_path.rglob("*.json"))
    assert [v.get("source") for v in loaded] == ["reddit", "reddit", None]


def test_report_counts_by_source_and_lists_the_latest():
    vs = [
        {"time": "2026-12-22T08:00:00Z", "source": "reddit", "path": "/"},
        {"time": "2026-12-22T09:00:00Z", "source": "reddit", "path": "/"},
        {"time": "2026-12-22T10:00:00Z", "ip": "203.0.113.7", "country": "US", "city": "Seattle", "path": "/", "user_agent": "x"},
    ]
    text = visits.report(vs, recent=2)
    assert "reddit: 2" in text and "(no source): 1" in text and "US: 1" in text
    assert "Seattle, US" in text
    assert "2026-12-22T08:00:00Z" not in text.split("Latest")[1]
    assert visits.report([]) == "No visits logged yet."


def test_outside_modal_visits_go_to_the_workspace_folder(monkeypatch, tmp_path):
    from sudarshana.core import config

    monkeypatch.setattr(config, "VOLUME_PATH", str(tmp_path))
    assert visits.local_visits_dir() == str(tmp_path / "a2a-visits")


def test_the_server_runtime_logs_visits_to_a_folder_the_script_reads(monkeypatch, tmp_path):
    from conftest import fake_deps
    from sudarshana.infra.runtime.server import app as runtime

    monkeypatch.setattr(server, "JEV_ENABLED", False)
    root = str(tmp_path / "a2a-visits")
    web = runtime.create_app(fake_deps(lambda name: DictKV()), lambda job: None, a2a_kv=DictKV(), save_visit=visits.save_to(root))
    client = TestClient(web)
    assert client.get("/a2a/.well-known/agent-card.json?src=reddit").status_code == 200
    [visit] = visits.read_dir(root)
    assert visit["source"] == "reddit" and visit["path"] == "/a2a/.well-known/agent-card.json"
    assert visits.read_dir(root, visit["time"][:10]) == [visit]
    assert visits.read_dir(root, "2000-01-01") == []
