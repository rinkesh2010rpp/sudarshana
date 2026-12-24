"""Who reaches the A2A endpoint, and from where.

Every request to the A2A app (card fetches, messages, the how-to page) is
logged once its response has gone out. A link tagged with `?src=<name>` is
logged with its source; any other request with its IP, the country and
city that IP looks up to, and the caller's user agent. Both keep the time
and the path.

Each visit is its own small JSON file on a Volume used only for visits
(`sudarshana-a2a-visits`), at `<YYYY-MM-DD>/<YYYYMMDDTHHMMSSZ>-<rand>.json`
(no colons, so the names work on Windows too, and they sort by time). Files on
a Volume never expire, and every file has its own name, so two containers
never write the same one; a commit after each write makes it visible.

Outside Modal (the server runtime) the same files go to a plain folder,
`<SUDARSHANA_DATA>/a2a-visits/` (`/data/a2a-visits/` when unset), with no
commit; `local_visits_dir()` gives it.

Logging must never break or slow a request: it runs after the response is
sent, in a thread, with a time limit, and every failure is swallowed.
"""
import asyncio
import ipaddress
import json
import os
import secrets
import threading
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import parse_qs

from sudarshana.interfaces.a2a.stores import clean_label

A2A_VISITS_VOLUME_NAME = "sudarshana-a2a-visits"
A2A_VISITS_DIRNAME = "a2a-visits"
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
    # The full path: under a mount (the server runtime's /a2a) it already
    # starts with the mount's root_path.
    path = scope.get("path") or "/"
    source = source_of(scope)
    if source:
        return {"time": when, "source": source, "path": path}
    ip = client_ip(scope)
    visit = {"time": when, "ip": ip, "country": "", "city": "", "user_agent": _header(scope, b"user-agent")[:200], "path": path}
    visit.update(lookup(ip) if ip else {})
    return visit


_commit_lock = threading.Lock()


def visit_path(visit: dict) -> str:
    """Where one visit's file goes, relative to the Volume's root: its UTC
    day's folder, then the time in compact form (no ':', which Windows
    refuses in a file name) and a random ending."""
    stamp = visit["time"].replace("-", "").replace(":", "")
    return os.path.join(visit["time"][:10], f"{stamp}-{secrets.token_hex(4)}.json")


def save_to(root: str, commit=None):
    """A `save(visit)` that writes each visit as its own file under `root`,
    then calls `commit` (the Volume's), one commit at a time per container."""

    def save(visit: dict) -> None:
        path = os.path.join(root, visit_path(visit))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(visit, f)
        if commit is not None:
            with _commit_lock:
                commit()

    return save


# --- the middleware -----------------------------------------------------------


class VisitLogger:
    """ASGI middleware: serve the request, then log it. The response has
    already gone out when logging starts, so a slow lookup or a failed write
    never reaches the caller."""

    def __init__(self, app, save, lookup=geo_lookup):
        self.app = app
        self.save = save
        self.lookup = lookup

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        try:
            await self.app(scope, receive, send)
        finally:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(lambda: self.save(visit_of(scope, self.lookup))),
                    timeout=RECORD_TIMEOUT_S,
                )
            except Exception as e:
                print(f"[a2a-visits] not logged: {e!r}")


def local_visits_dir() -> str:
    """The visits folder outside Modal: a2a-visits/ in the workspace folder."""
    from sudarshana.core.config import VOLUME_PATH

    return os.path.join(VOLUME_PATH, A2A_VISITS_DIRNAME)


# --- reading them ------------------------------------------------------------


def load_visits(files) -> list[dict]:
    """Every visit in `files` (an iterable of each file's bytes), oldest first.
    A file that isn't valid JSON is skipped."""
    visits = []
    for raw in files:
        try:
            visits.append(json.loads(raw))
        except ValueError:
            continue
    return sorted(visits, key=lambda v: v.get("time", ""))


def read_dir(root: str, day: str = "") -> list[dict]:
    """Every visit in a local visits folder (or one UTC day of it)."""
    base = os.path.join(root, day) if day else root
    paths = [
        os.path.join(folder, name)
        for folder, _, names in os.walk(base)
        for name in names
        if name.endswith(".json")
    ]

    def contents():
        for path in paths:
            with open(path, "rb") as f:
                yield f.read()

    return load_visits(contents())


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
