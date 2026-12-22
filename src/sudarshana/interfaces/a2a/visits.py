"""Who reaches the A2A endpoint, and from where.

Every request to the A2A app (card fetches, messages, the how-to page) is
logged once its response has gone out. A link tagged with `?src=<name>` is
logged with its source; any other request with its IP, the country and
city that IP looks up to, and the caller's user agent. Both keep the time
and the path.

Storage is its own named modal.Dict (`sudarshana-a2a-visits`), beside the
tasks Dict. Keys:
  visit:<time>-<rand>  one visit, as JSON (today's visits)
  day:<YYYY-MM-DD>     that day's visits, as a JSON list (folded by roll_up)

A modal.Dict drops entries after 7 days without a read or write, so the
hourly cron calls `roll_up`: it folds every visit from before today into
its day's list and reads each day list, which keeps them all alive. Only
the cron writes day lists, so two writers never race on one.

Logging must never break or slow a request: it runs after the response is
sent, in a thread, with a time limit, and every failure is swallowed.
"""
import asyncio
import ipaddress
import json
import secrets
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import parse_qs

from sudarshana.interfaces.a2a.stores import clean_label

A2A_VISITS_DICT_NAME = "sudarshana-a2a-visits"
# Most visits kept per day; anything past it is only counted.
DAY_CAP = 5000
LOOKUP_TIMEOUT_S = 2.0
RECORD_TIMEOUT_S = 5.0
_GEO_CACHE_MAX = 1000


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


# --- what one request tells us ------------------------------------------------


def _header(scope, name: bytes) -> str:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value.decode("latin-1")
    return ""


def source_of(scope) -> str:
    """The `src` query value, cleaned like a caller label; "" if absent."""
    query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
    values = query.get("src") or [""]
    return clean_label(values[0], limit=60, default="")


def client_ip(scope) -> str:
    """The caller's address: the first X-Forwarded-For hop (Modal's proxy
    sets it), else the socket peer. "" when neither is a valid IP."""
    forwarded = _header(scope, b"x-forwarded-for").split(",")[0].strip()
    peer = (scope.get("client") or ("", 0))[0] or ""
    for candidate in (forwarded, peer):
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            continue
    return ""


_geo_cache: dict[str, dict] = {}


def geo_lookup(ip: str) -> dict:
    """{"country": .., "city": ..} for a public IP, from ipinfo.io; {} for a
    private address or when the lookup fails. Cached per container."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return {}
    if not addr.is_global:
        return {}
    if ip in _geo_cache:
        return _geo_cache[ip]
    import requests

    try:
        r = requests.get(f"https://ipinfo.io/{ip}/json", timeout=LOOKUP_TIMEOUT_S)
        data = r.json() if r.ok else {}
    except Exception:
        return {}
    geo = {k: str(data[k])[:80] for k in ("country", "city") if data.get(k)}
    if len(_geo_cache) >= _GEO_CACHE_MAX:
        _geo_cache.clear()
    _geo_cache[ip] = geo
    return geo


def visit_of(scope, lookup=geo_lookup, now: datetime | None = None) -> dict:
    """The line to keep for one request."""
    when = _iso(now or _utc_now())
    path = (scope.get("root_path") or "") + (scope.get("path") or "/")
    source = source_of(scope)
    if source:
        return {"time": when, "source": source, "path": path}
    ip = client_ip(scope)
    visit = {"time": when, "ip": ip, "country": "", "city": "", "user_agent": _header(scope, b"user-agent")[:200], "path": path}
    visit.update(lookup(ip) if ip else {})
    return visit


def record(kv, visit: dict) -> None:
    kv[f"visit:{visit['time']}-{secrets.token_hex(3)}"] = json.dumps(visit)


# --- the middleware -----------------------------------------------------------


class VisitLogger:
    """ASGI middleware: serve the request, then log it. The response has
    already gone out when logging starts, so a slow lookup or a failed write
    never reaches the caller."""

    def __init__(self, app, kv, lookup=geo_lookup):
        self.app = app
        self.kv = kv
        self.lookup = lookup

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        try:
            await self.app(scope, receive, send)
        finally:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(lambda: record(self.kv, visit_of(scope, self.lookup))),
                    timeout=RECORD_TIMEOUT_S,
                )
            except Exception as e:
                print(f"[a2a-visits] not logged: {e!r}")


# --- keeping and reading them ------------------------------------------------


def _day_key(day: str) -> str:
    return f"day:{day}"


def _read_day(kv, day: str) -> dict:
    raw = kv.get(_day_key(day))
    return json.loads(raw) if raw else {"visits": [], "dropped": 0}


def roll_up(kv, now: datetime | None = None) -> int:
    """Fold visits from before today (UTC) into their day lists, and read
    every day list so none expires. Returns how many visits were folded."""
    today = (now or _utc_now()).strftime("%Y-%m-%d")
    by_day: dict[str, list[tuple[str, dict]]] = {}
    day_keys = []
    for key in list(kv.keys()):
        key = str(key)
        if key.startswith("day:"):
            day_keys.append(key)
        elif key.startswith("visit:") and key[len("visit:"):][:10] < today:
            raw = kv.get(key)
            if raw:
                by_day.setdefault(key[len("visit:"):][:10], []).append((key, json.loads(raw)))
    folded = 0
    for day, entries in sorted(by_day.items()):
        stored = _read_day(kv, day)
        for _, visit in sorted(entries, key=lambda e: e[1].get("time", "")):
            if len(stored["visits"]) < DAY_CAP:
                stored["visits"].append(visit)
            else:
                stored["dropped"] += 1
        kv[_day_key(day)] = json.dumps(stored)
        for key, _ in entries:
            del kv[key]
        folded += len(entries)
    for key in day_keys:
        kv.get(key)  # a read keeps the entry alive
    return folded


def all_visits(kv) -> list[dict]:
    """Every visit kept, oldest first."""
    visits = []
    for key in list(kv.keys()):
        key = str(key)
        raw = kv.get(key)
        if not raw:
            continue
        if key.startswith("day:"):
            visits.extend(json.loads(raw)["visits"])
        elif key.startswith("visit:"):
            visits.append(json.loads(raw))
    return sorted(visits, key=lambda v: v.get("time", ""))


def report(visits: list[dict], recent: int = 20) -> str:
    """Counts by source (untagged ones by country), then the latest visits."""
    if not visits:
        return "No visits logged yet."
    sources = Counter(v["source"] for v in visits if v.get("source"))
    untagged = [v for v in visits if not v.get("source")]
    countries = Counter(v.get("country") or "unknown" for v in untagged)
    lines = [f"{len(visits)} visits, {visits[0]['time']} to {visits[-1]['time']} (UTC)", "", "By source:"]
    lines += [f"  {name}: {n}" for name, n in sources.most_common()]
    lines.append(f"  (no source): {len(untagged)}")
    if untagged:
        lines += ["", "Untagged, by country:"]
        lines += [f"  {name}: {n}" for name, n in countries.most_common()]
    lines += ["", f"Latest {min(recent, len(visits))}:"]
    for v in reversed(visits[-recent:]):
        if v.get("source"):
            lines.append(f"  {v['time']}  src={v['source']}  {v.get('path', '')}")
        else:
            where = ", ".join(p for p in (v.get("city"), v.get("country")) if p) or "unknown"
            lines.append(f"  {v['time']}  {v.get('ip') or '?'}  {where}  {v.get('path', '')}  {v.get('user_agent', '')}")
    return "\n".join(lines)
