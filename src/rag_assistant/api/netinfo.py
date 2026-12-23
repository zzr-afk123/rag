"""局域网地址探测（服务器模式用）。

不依赖第三方库；两条路子互补：
1. ``gethostbyname_ex`` 拿主机名解析出的所有 IPv4；
2. UDP "连接" 8.8.8.8 只是让内核选一条出口路由（**不会真的发包**），
   拿到的就是主网卡地址——最常用的那条。

过滤掉回环、169.254（DHCP 失败）、以及 docker/wsl 常见的 172.17/172.18 段，
避免把容器网桥地址当成可访问地址打印给用户。

IPv6 单独处理：校园网 / 手机流量通常直接给公网 IPv6（``2408:`` / ``2001:da8:``），
设备之间可以直接互访、不经过 NAT，也不需要公网隧道——这是校内演示最稳的一条路。
IPv6 字面上必须加方括号（``http://[2408::1]:8000/``），否则 URL 解析会把冒号当端口分隔。
"""

from __future__ import annotations

import socket
import time

_VIRTUAL_PREFIXES = ("172.17.", "172.18.", "172.19.", "172.2", "169.254.")


def _is_usable(ip: str) -> bool:
    if not ip or ip.startswith(("127.", "0.")):
        return False
    if any(ip.startswith(prefix) for prefix in _VIRTUAL_PREFIXES):
        return False
    return True


def lan_ipv4_addresses() -> list[str]:
    """返回本机可被局域网访问的 IPv4 列表（可能为空）。"""
    addresses: set[str] = set()

    for target in ("8.8.8.8", "1.1.1.1"):
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((target, 80))
            candidate = probe.getsockname()[0]
            if _is_usable(candidate):
                addresses.add(candidate)
            break
        except OSError:
            continue
        finally:
            probe.close()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            candidate = info[4][0]
            if _is_usable(candidate):
                addresses.add(candidate)
    except OSError:
        pass

    return sorted(addresses)


def _is_usable_ipv6(ip: str) -> bool:
    """挑出可以给别的设备直接访问的 IPv6。"""
    if not ip:
        return False
    lowered = ip.lower().split("%", 1)[0]  # 去掉 fe80::1%12 这种 scope id
    if lowered in {"::1", "::"}:
        return False
    if lowered.startswith(("fe80", "ff", "2001:db8")):
        return False  # 链路本地 / 组播 / 文档用地址
    if lowered.startswith(("fc", "fd")):
        return True  # 唯一本地地址：同一局域网内也能用
    return True


def lan_ipv6_addresses() -> list[str]:
    """返回本机可被访问的 IPv6 列表（可能为空）。"""
    addresses: set[str] = set()
    for target in ("2001:4860:4860::8888", "2400:3200::1", "2001:da8::1"):
        probe = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        try:
            probe.connect((target, 80))
            candidate = probe.getsockname()[0]
            if _is_usable_ipv6(candidate):
                addresses.add(candidate.split("%", 1)[0])
                break
        except OSError:
            continue
        finally:
            probe.close()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET6):
            candidate = str(info[4][0]).split("%", 1)[0]
            if _is_usable_ipv6(candidate):
                addresses.add(candidate)
    except OSError:
        pass

    return sorted(addresses)


_URL_CACHE: dict[tuple[str, int], tuple[float, list[str]]] = {}
_URL_TTL = 30.0


def build_urls(host: str, port: int) -> list[str]:
    """按绑定地址生成可访问 URL。

    ``host`` 为 ``0.0.0.0`` / ``::`` 时返回全部局域网地址（IPv4 在前、IPv6 在后）；
    否则只返回该地址。

    结果缓存 30 秒：探测要查一次主机名的地址（走 DNS/解析器，实测几十到上百毫秒），
    而 ``/health`` 是最常被轮询的接口，不缓存会白白把每次探活拖慢一个数量级。
    """
    key = (host, port)
    now = time.monotonic()
    hit = _URL_CACHE.get(key)
    if hit and now - hit[0] < _URL_TTL:
        return list(hit[1])

    if host in {"0.0.0.0", "::", ""}:
        urls = [f"http://{ip}:{port}/" for ip in lan_ipv4_addresses()]
        urls += [f"http://[{ip}]:{port}/" for ip in lan_ipv6_addresses()]
        urls = urls or [f"http://127.0.0.1:{port}/"]
    elif ":" in host:  # 直接绑 IPv6 时同样要加方括号
        urls = [f"http://[{host}]:{port}/"]
    else:
        urls = [f"http://{host}:{port}/"]

    _URL_CACHE[key] = (now, urls)
    return list(urls)
