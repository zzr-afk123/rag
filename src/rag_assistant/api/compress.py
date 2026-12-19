"""最省事的一层传输优化：凡是"一次性生成、体积不小"的响应就 gzip。

为什么不用 Starlette 自带的 ``GZipMiddleware``：
它也会去包 SSE（``text/event-stream``），而流式回答一旦被压缩，代理/浏览器要凑够
一块才会吐字，"逐字输出"的手感会变差、首字延迟变高。这里的规则是：

* 只压 ``Accept-Encoding`` 里有 gzip 的请求；
* 只压白名单里的 content-type（HTML / CSS / JS / JSON / 纯文本 / SVG）；
* 只压**一次发完**的响应（``more_body`` 为假）——FileResponse 虽然分块，但块内有长度，
  这里保守起见，分块响应直接放行不压，宁可少压也不冒险破坏流式；
* 体积小于 ``MIN_SIZE`` 的不压（省不了多少，反而多一层 CPU）。

Cloudflare 隧道那一跳对字节数很敏感（跨境 RTT 大），页面 HTML 约 60-70 KB，
压完通常只剩 15-20 KB，手机端首屏能明显快一点。
"""

from __future__ import annotations

import gzip
from typing import Iterable

from starlette.types import ASGIApp, Message, Receive, Scope, Send

MIN_SIZE = 700

_COMPRESSIBLE = (
    "text/html",
    "text/css",
    "text/plain",
    "text/markdown",
    "application/javascript",
    "application/json",
    "application/xml",
    "image/svg+xml",
)


def _accepts_gzip(scope: Scope) -> bool:
    for key, value in scope.get("headers", []):
        if key.lower() == b"accept-encoding":
            return b"gzip" in value.lower()
    return False


def _should_compress(content_type: str, body_len: int) -> bool:
    if body_len < MIN_SIZE:
        return False
    ctype = content_type.split(";", 1)[0].strip().lower()
    return any(ctype == item or ctype.startswith(item) for item in _COMPRESSIBLE)


class GzipOnceMiddleware:
    """把一次性响应 gzip 掉的最薄一层中间件（不碰流式）。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _accepts_gzip(scope):
            await self.app(scope, receive, send)
            return

        start_message: Message | None = None
        body_parts: list[bytes] = []
        streaming = False

        async def send_wrapper(message: Message) -> None:
            nonlocal start_message, streaming
            if message["type"] == "http.response.start":
                start_message = message
                return
            if message["type"] == "http.response.body":
                if message.get("more_body"):
                    # 分块（SSE、大文件）：原样放行，且把已经攒下的头先发出去
                    streaming = True
                    if start_message is not None:
                        await send(start_message)
                        start_message = None
                    if body_parts:
                        await send({"type": "http.response.body", "body": b"".join(body_parts)})
                        body_parts.clear()
                    await send(message)
                    return
                body_parts.append(message.get("body", b""))
                if streaming:
                    await send({"type": "http.response.body", "body": message.get("body", b"")})
                return
            await send(message)

        await self.app(scope, receive, send_wrapper)

        if streaming or start_message is None:
            return

        raw = b"".join(body_parts)
        headers = list(start_message.get("headers") or [])
        content_type = ""
        already_encoded = False
        for key, value in headers:
            lowered = key.lower()
            if lowered == b"content-type":
                content_type = value.decode("latin-1")
            elif lowered == b"content-encoding":
                already_encoded = True

        if already_encoded or not _should_compress(content_type, len(raw)):
            await send(start_message)
            await send({"type": "http.response.body", "body": raw})
            return

        packed = gzip.compress(raw, compresslevel=6)
        if len(packed) >= len(raw):
            await send(start_message)
            await send({"type": "http.response.body", "body": raw})
            return

        headers = [
            (key, value)
            for key, value in headers
            if key.lower() not in (b"content-length", b"content-encoding")
            and key.lower() != b"vary"
        ]
        headers.append((b"content-encoding", b"gzip"))
        headers.append((b"vary", b"Accept-Encoding"))
        headers.append((b"content-length", str(len(packed)).encode()))
        await send({"type": "http.response.start", "status": start_message["status"], "headers": headers})
        await send({"type": "http.response.body", "body": packed})


def compressible_types() -> Iterable[str]:
    """给测试用的白名单快照。"""
    return _COMPRESSIBLE
