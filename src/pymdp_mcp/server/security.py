"""Loopback request boundary checks shared by the SSE and REST servers."""
from __future__ import annotations

import ipaddress
import json
from urllib.parse import urlsplit

LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _normalise_host(value: str) -> str:
    value = value.strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return ""
        host = value[1:end]
        remainder = value[end + 1:]
        if remainder and not remainder.startswith(":"):
            return ""
        return host
    if value.count(":") == 1:
        host, port = value.split(":", 1)
        if not port.isdigit():
            return ""
        return host
    return value


def _is_loopback(host: str) -> bool:
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def allowed_hosts(configured: str | None = None) -> set[str]:
    hosts = set(LOOPBACK_HOSTS)
    if configured:
        host = _normalise_host(configured)
        if host and host not in {"0.0.0.0", "::"}:
            hosts.add(host)
    return hosts


def host_allowed(header: str | None, configured: str | None = None) -> bool:
    host = _normalise_host(header or "")
    return bool(host) and host in allowed_hosts(configured)


def origin_allowed(header: str | None, configured: str | None = None) -> bool:
    if header is None:
        return True
    origin = header.strip()
    if not origin or origin.lower() == "null":
        return False
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or parsed.path not in {"", "/"}:
        return False
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").lower()
    return bool(host) and (host in allowed_hosts(configured) or _is_loopback(host))


def is_json_content_type(value: str | None) -> bool:
    return bool(value) and value.split(";", 1)[0].strip().lower() == "application/json"


class LoopbackBoundary:
    """Pure ASGI host/origin/media-type boundary without buffering responses.

    Using a class instead of ``@app.middleware("http")`` keeps SSE streaming
    and ``http.disconnect`` propagation intact.
    """

    def __init__(
        self,
        app,
        *,
        host: str | None,
        json_paths: set[str] | None,
        nested: bool,
    ) -> None:
        self.app = app
        self.host = host
        self.json_paths = json_paths
        self.nested = nested

    def _error(self, code: str, message: str) -> dict:
        if self.nested:
            return {"error": {"code": code, "message": message}}
        return {"error": message}

    async def _reject(self, send, status: int, code: str, message: str) -> None:
        body = json.dumps(self._error(code, message)).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        if not host_allowed(headers.get("host"), self.host):
            await self._reject(send, 403, "forbidden", "invalid host header")
            return
        origin = headers.get("origin")
        if origin is not None and not origin_allowed(origin, self.host):
            await self._reject(send, 403, "forbidden", "invalid origin")
            return
        if scope.get("method") == "POST":
            path = scope.get("path", "")
            if (
                (self.json_paths is None or path in self.json_paths)
                and not is_json_content_type(headers.get("content-type"))
            ):
                await self._reject(
                    send,
                    415,
                    "unsupported_media_type",
                    "content-type must be application/json",
                )
                return
        await self.app(scope, receive, send)
