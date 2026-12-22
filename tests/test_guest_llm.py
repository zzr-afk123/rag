"""访客走云端、登录用户走本地：模型选择与缓存隔离。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from rag_assistant.chat_service import ChatService
from rag_assistant.config import Settings, build_settings
from rag_assistant.kb import KnowledgeBase
from rag_assistant.llm import get_guest_llm
from rag_assistant.llm.base import LLMClient, LLMMessage, LLMResponse

ANSWER = "学生可以休学一年，累计不超过两年[1]。"


class CountingLLM(LLMClient):
    """可区分来源的桩：记录调用次数，并按 ``tag`` 拼出不同答案。"""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.model = f"stub-{tag}"
        self.calls = 0

    def complete(
        self, messages: Sequence[LLMMessage], *, temperature: float | None = None, max_tokens: int | None = None
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=f"{self.tag}：{ANSWER}", model=self.model)

    def stream(
        self, messages: Sequence[LLMMessage], *, temperature: float | None = None, max_tokens: int | None = None
    ) -> object:
        self.calls += 1
        yield f"{self.tag}：{ANSWER}"


@pytest.fixture()
def kb(mock_settings: Settings, sample_raw_dir: Path) -> KnowledgeBase:
    store = KnowledgeBase(mock_settings)
    store.sync()
    return store


def test_guest_llm_is_off_without_config() -> None:
    """没有配置 guest_* 时返回 None，访客自动回落到主模型。"""
    settings = build_settings({"llm": {"provider": "mock"}}, env={})
    assert settings.llm.has_guest is False
    assert get_guest_llm(settings) is None


def test_guest_llm_builds_cloud_client(mock_settings: Settings) -> None:
    """配了 guest_* 且拿到 Key 时构造独立客户端，参数来自 guest_* 而非主模型。"""
    data = {
        "llm": {
            "provider": "mock",
            "model": "local-model",
            "guest_provider": "deepseek",
            "guest_model": "deepseek-flash",
            "guest_base_url": "https://api.deepseek.com/v1",
            "guest_api_key_env": "DEEPSEEK_GUEST_API_KEY",
            "guest_max_tokens": 600,
            "guest_model_kwargs": {"thinking": {"type": "disabled"}},
        }
    }
    settings = build_settings(data, env={"DEEPSEEK_GUEST_API_KEY": "sk-test"})
    client = get_guest_llm(settings)

    assert client is not None
    assert client.model == "deepseek-flash"
    assert "deepseek-flash" in client.note


def test_guest_llm_missing_key_returns_none(mock_settings: Settings) -> None:
    """配了模型却没给 Key：宁可回落主模型，也不让访客看到 401。"""
    data = {
        "llm": {
            "provider": "mock",
            "guest_provider": "deepseek",
            "guest_model": "deepseek-flash",
            "guest_api_key_env": "DEEPSEEK_GUEST_API_KEY",
        }
    }
    settings = build_settings(data, env={})
    assert get_guest_llm(settings) is None


def test_guest_requests_use_guest_model(kb: KnowledgeBase, mock_settings: Settings) -> None:
    """role=guest 走云端客户端，登录用户仍走本地。"""
    local = CountingLLM("local")
    cloud = CountingLLM("cloud")
    service = ChatService(mock_settings, kb=kb, llm=local, guest_llm=cloud)
    try:
        guest = service.chat("g1", "休学最长可以多久", threshold=0.0, role="guest")
        user = service.chat("u1", "休学最长可以多久", threshold=0.0, role="student")
    finally:
        service.close()

    assert guest.answer.startswith("cloud：")
    assert user.answer.startswith("local：")
    assert cloud.calls >= 1 and local.calls >= 1


def test_cache_is_separated_by_audience(kb: KnowledgeBase, mock_settings: Settings) -> None:
    """同一句话，访客与登录用户不能复用彼此的缓存答案。"""
    local = CountingLLM("local")
    cloud = CountingLLM("cloud")
    service = ChatService(mock_settings, kb=kb, llm=local, guest_llm=cloud)
    question = "休学最长可以多久"
    try:
        first_guest = service.chat("g1", question, threshold=0.0, role="guest")
        second_guest = service.chat("g2", question, threshold=0.0, role="guest")
        first_user = service.chat("u1", question, threshold=0.0, role="student")
    finally:
        service.close()

    assert second_guest.cached is True, "访客的第二问应当命中缓存"
    assert second_guest.answer == first_guest.answer
    assert first_user.cached is False, "登录用户不能复用访客的缓存"
    assert first_user.answer.startswith("local：")
