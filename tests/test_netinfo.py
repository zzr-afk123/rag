"""局域网地址探测的单测：重点是 IPv6 也要能拼成可点的 URL。"""

from __future__ import annotations

import pytest

from rag_assistant.api import netinfo


@pytest.fixture(autouse=True)
def _clear_url_cache() -> None:
    """build_urls 有 30 秒缓存，用例之间必须清掉，否则前一个用例的地址会被复用。"""
    netinfo._URL_CACHE.clear()
    yield
    netinfo._URL_CACHE.clear()


def test_build_urls_for_loopback_stays_loopback() -> None:
    assert netinfo.build_urls("127.0.0.1", 8000) == ["http://127.0.0.1:8000/"]


def test_build_urls_brackets_ipv6_host() -> None:
    # uvicorn 直接绑 IPv6 时，URL 里的地址必须带方括号，否则冒号会被当成端口分隔
    assert netinfo.build_urls("2408:8220:143:fe11::1", 8000) == [
        "http://[2408:8220:143:fe11::1]:8000/"
    ]


def test_build_urls_wildcard_lists_ipv4_then_ipv6(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(netinfo, "lan_ipv4_addresses", lambda: ["192.168.3.97"])
    monkeypatch.setattr(
        netinfo, "lan_ipv6_addresses", lambda: ["2408:8220:143:fe11:30e8:898c:7e1d:2d6a"]
    )
    assert netinfo.build_urls("::", 8000) == [
        "http://192.168.3.97:8000/",
        "http://[2408:8220:143:fe11:30e8:898c:7e1d:2d6a]:8000/",
    ]


def test_build_urls_wildcard_falls_back_to_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(netinfo, "lan_ipv4_addresses", lambda: [])
    monkeypatch.setattr(netinfo, "lan_ipv6_addresses", lambda: [])
    assert netinfo.build_urls("0.0.0.0", 8000) == ["http://127.0.0.1:8000/"]


def test_usable_ipv6_filters_link_local_and_loopback() -> None:
    assert netinfo._is_usable_ipv6("2408:8220:143:fe11::1") is True
    assert netinfo._is_usable_ipv6("fe80::1%12") is False
    assert netinfo._is_usable_ipv6("::1") is False
    assert netinfo._is_usable_ipv6("ff02::1") is False
    assert netinfo._is_usable_ipv6("") is False
