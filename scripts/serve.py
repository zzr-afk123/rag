"""用双栈 socket 起 uvicorn：同一个端口同时吃 IPv4 与 IPv6。

为什么需要这个脚本：Windows 上 uvicorn 用 ``--host ::`` 只会创建 AF_INET6 socket，
而 Windows 的 ``IPV6_V6ONLY`` 默认为 1，于是 IPv4 连接被拒（Linux 默认是 0，所以
在 Linux 上 ``--host ::`` 天然双栈）。校园网里 IPv6 直连最稳，但评委/老师的设备
未必都有 IPv6，所以这里自己把 ``IPV6_V6ONLY`` 关掉再交给 uvicorn。

用法（启动器就是这么调的）::

    python scripts/serve.py --host :: --port 8000 --proxy-headers --forwarded-allow-ips 127.0.0.1
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def make_dualstack_socket(host: str, port: int) -> socket.socket:
    """建一个 ``IPV6_V6ONLY=0`` 的监听 socket；IPv4 会以 ::ffff:x.x.x.x 的形式进来。"""
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    except OSError:
        pass  # 平台不支持就算了，退回纯 IPv6
    sock.bind((host, port))
    sock.listen(2048)
    sock.set_inheritable(True)
    return sock


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="dual-stack uvicorn launcher")
    parser.add_argument("--host", default="::", help="IPv6 绑定地址（默认 ::）")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--app", default="rag_assistant.api.main:app")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--proxy-headers", action="store_true")
    parser.add_argument("--forwarded-allow-ips", default="")
    parser.add_argument("--timeout-keep-alive", type=int, default=120)
    parser.add_argument("--log-level", default="info")
    args, unknown = parser.parse_known_args(argv)

    import uvicorn

    from rag_assistant.api.netinfo import build_urls

    sock = make_dualstack_socket(args.host, args.port)
    bound = sock.getsockname()[1]
    print("Uvicorn running on dual-stack socket (IPv4 + IPv6)", flush=True)
    for url in build_urls("::", bound):
        print(f"  {url}", flush=True)

    config = uvicorn.Config(
        args.app,
        port=bound,
        log_level=args.log_level,
        proxy_headers=args.proxy_headers,
        forwarded_allow_ips=args.forwarded_allow_ips or None,
        timeout_keep_alive=args.timeout_keep_alive,
        workers=args.workers,
    )
    server = uvicorn.Server(config)
    server.run(sockets=[sock])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
