"""Callers' webhooks: refuse ones that point inside, and send the finished
task to the rest.

The check runs twice: when the webhook is registered (the SDK calls
safe_push_url) and when the task is sent. The send connects to the exact
address it checked, so the name can't be pointed at an internal host in
between (spec 5.3 step 7).
"""
import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit

import httpx
from a2a.utils import to_stream_response
from google.protobuf.json_format import MessageToDict

PUSH_TIMEOUT_S = 10.0


def _public(ip: str) -> bool:
    return ipaddress.ip_address(ip).is_global


def public_addresses(url: str) -> tuple[str, int, list[str]] | None:
    """(host, port, addresses) for an https URL whose host resolves only to
    public addresses; None for anything else. Blocking (DNS)."""
    try:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            return None
        port = parts.port or 443
        infos = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
        addrs = sorted({info[4][0] for info in infos})
        if not addrs or not all(_public(a) for a in addrs):
            return None
        return parts.hostname, port, addrs
    except (ValueError, OSError):
        return None


async def safe_push_url(url: str) -> bool:
    """The SDK's push_url_validator: turn bad webhooks away at registration."""
    return await asyncio.to_thread(public_addresses, url) is not None


def send_push(task, configs) -> int:
    """POST the task to each webhook, best effort; returns how many got it.
    Connects to the checked IP while TLS and the Host header still use the
    real name. No redirects."""
    body = MessageToDict(to_stream_response(task))
    sent = 0
    for config in configs:
        checked = public_addresses(config.url)
        if checked is None:
            print(f"[a2a-server] push refused for task {task.id}: not a public https URL")
            continue
        host, port, addrs = checked
        parts = urlsplit(config.url)
        ip = addrs[0]
        ip_host = f"[{ip}]" if ":" in ip else ip
        target = parts._replace(netloc=f"{ip_host}:{port}").geturl()
        headers = {"Host": host if port == 443 else f"{host}:{port}"}
        if config.token:
            headers["X-A2A-Notification-Token"] = config.token
        if config.HasField("authentication") and config.authentication.scheme and config.authentication.credentials:
            headers["Authorization"] = f"{config.authentication.scheme} {config.authentication.credentials}"
        try:
            with httpx.Client(timeout=PUSH_TIMEOUT_S, follow_redirects=False) as client:
                resp = client.post(target, json=body, headers=headers, extensions={"sni_hostname": host})
                resp.raise_for_status()
            sent += 1
        except Exception as e:  # best effort: the caller can still poll
            print(f"[a2a-server] push failed for task {task.id}: {e!r}")
    return sent
