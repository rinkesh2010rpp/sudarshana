"""The A2A visit log (interfaces/a2a/visits.py).

Why: the owner wants to see where A2A callers come from. A link tagged
?src= must be logged with its source; any other request with its IP and
location. Logging must never change a response, even when it fails, and
earlier days must be folded and kept alive so the Dict's 7-day expiry
doesn't eat them.
"""
import json
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from sudarshana.infra.storage.local.stores import DictKV
from sudarshana.interfaces.a2a import server, visits

H = {"A2A-Version": "1.0"}


def _app(monkeypatch, visits_kv, lookup=None):
    monkeypatch.setattr(server, "JEV_ENABLED", False)
    lookups = []

    def fake_lookup(ip):
        lookups.append(ip)
        return {"country": "US", "city": "Seattle"}

    app = server.create_a2a_app(
        DictKV(), lambda *a: None, "https://example.test/", "", visits_kv=visits_kv, geo_lookup=lookup or fake_lookup
    )
    return TestClient(app), lookups


def _logged(kv):
    return [json.loads(v) for k, v in kv.items() if k.startswith("visit:")]


def test_a_tagged_card_fetch_logs_its_source(monkeypatch):
    kv = DictKV()
    client, lookups = _app(monkeypatch, kv)
    r = client.get("/.well-known/agent-card.json?src=reddit")
    assert r.status_code == 200 and r.json()["name"] == "Sudarshana"
    [visit] = _logged(kv)
    assert visit["source"] == "reddit"
    assert visit["path"] == "/.well-known/agent-card.json"
    assert visit["time"].endswith("Z")
    # A tagged visit keeps only its source: no IP, no lookup.
    assert "ip" not in visit and lookups == []


def test_an_untagged_message_logs_ip_location_and_user_agent(monkeypatch):
    kv = DictKV()
    client, lookups = _app(monkeypatch, kv)
    msg = {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}
    r = client.post(
        "/",
        headers={**H, "X-Forwarded-For": "203.0.113.7, 10.0.0.1", "User-Agent": "planner-bot/2"},
        json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": msg}},
    )
    assert "result" in r.json()
    [visit] = _logged(kv)
    assert visit["ip"] == "203.0.113.7"
    assert (visit["country"], visit["city"]) == ("US", "Seattle")
    assert visit["user_agent"] == "planner-bot/2"
    assert visit["path"] == "/"
    assert "source" not in visit
    assert lookups == ["203.0.113.7"]


def test_a_source_is_cleaned_and_an_empty_one_counts_as_untagged(monkeypatch):
    kv = DictKV()
    client, _ = _app(monkeypatch, kv)
    client.get("/.well-known/agent-card.json?src=<script>reddit</script>")
    client.get("/.well-known/agent-card.json?src=")
    tagged, untagged = sorted(_logged(kv), key=lambda v: "source" not in v)
    assert tagged["source"] == "scriptredditscript"
    assert "source" not in untagged and "ip" in untagged


def test_a_failing_store_or_lookup_never_changes_the_response(monkeypatch):
    class BrokenKV(DictKV):
        def __setitem__(self, key, value):
            raise RuntimeError("store down")

    def broken_lookup(ip):
        raise RuntimeError("lookup down")

    plain = TestClient(server.create_a2a_app(DictKV(), lambda *a: None, "https://example.test/", ""))
    expected = plain.get("/.well-known/agent-card.json").json()
    for kv, lookup in ((BrokenKV(), None), (DictKV(), broken_lookup)):
        client, _ = _app(monkeypatch, kv, lookup)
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


def test_roll_up_folds_earlier_days_and_keeps_today():
    kv = DictKV()
    visits.record(kv, {"time": "2026-12-20T10:00:00Z", "source": "reddit", "path": "/"})
    visits.record(kv, {"time": "2026-12-21T09:00:00Z", "ip": "203.0.113.7", "country": "US", "city": "", "path": "/"})
    visits.record(kv, {"time": "2026-12-22T08:00:00Z", "source": "hn", "path": "/"})
    now = datetime(2026, 12, 22, 12, tzinfo=timezone.utc)
    assert visits.roll_up(kv, now) == 2
    assert sorted(k.split(":")[0] for k in kv.keys()) == ["day", "day", "visit"]
    assert json.loads(kv.get("day:2026-12-20"))["visits"][0]["source"] == "reddit"
    # A second run folds nothing and adds to nothing.
    assert visits.roll_up(kv, now) == 0
    assert len(visits.all_visits(kv)) == 3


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
