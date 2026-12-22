"""答案缓存与排队估算：同一批问题被很多人同时问时，只算一次。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from rag_assistant.chat_service import ChatService
from rag_assistant.config import Settings
from rag_assistant.generation.cache import AnswerCache, CacheStats, normalize_question
from rag_assistant.generation.queue import QueueGauge
from rag_assistant.kb import KnowledgeBase


# ---------------------------------------------------------------- 纯单元
def test_normalize_question_ignores_spacing_and_punctuation() -> None:
    assert normalize_question("在读证明 怎么办？") == normalize_question("在读证明怎么办")
    assert normalize_question("  A B C。 ") == "abc"


def test_cache_key_separates_thresholds() -> None:
    assert AnswerCache.key("休学多久", None) != AnswerCache.key("休学多久", 0.45)
    assert AnswerCache.key("休学多久", 0.45) == AnswerCache.key("休学多久 ？", 0.45)


def test_cache_hit_returns_a_copy() -> None:
    cache = AnswerCache()
    payload = {"answer": "两年", "citations": [{"index": 1}]}
    cache.set("k", payload)
    hit = cache.get("k")
    assert hit == payload
    hit["answer"] = "被调用方改坏了"  # type: ignore[index]
    again = cache.get("k")
    assert again is not None and again["answer"] == "两年"


def test_cache_expires_after_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = AnswerCache(ttl_seconds=10.0)
    cache.set("k", {"answer": "x"})
    assert cache.get("k") is not None

    base = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: base + 11.0)
    assert cache.get("k") is None


def test_cache_is_lru_and_bounded() -> None:
    cache = AnswerCache(max_entries=2)
    cache.set("a", {"answer": "1"})
    cache.set("b", {"answer": "2"})
    cache.get("a")  # a 变成最近使用
    cache.set("c", {"answer": "3"})
    assert cache.get("b") is None, "最久未使用的应当被淘汰"
    assert cache.get("a") is not None
    assert cache.get("c") is not None


def test_cache_stats_counts_hits_and_misses() -> None:
    cache = AnswerCache()
    cache.set("k", {"answer": "x"})
    cache.get("k")
    cache.get("miss")
    stats: CacheStats = cache.stats()
    assert (stats.hits, stats.misses, stats.size) == (1, 1, 1)
    assert stats.to_dict()["size"] == 1


def test_cache_clear_reports_how_many() -> None:
    cache = AnswerCache()
    cache.set("a", {"answer": "1"})
    cache.set("b", {"answer": "2"})
    assert cache.clear() == 2
    assert cache.get("a") is None


def test_queue_gauge_reports_position_and_eta() -> None:
    gauge = QueueGauge(capacity=2, avg_seconds=6.0)
    first = gauge.enter()
    second = gauge.enter()
    third = gauge.enter()
    assert (first.position, second.position, third.position) == (0, 1, 2)
    assert first.eta_seconds == 0.0
    assert third.eta_seconds > 0.0
    assert third.waiting is True and first.waiting is False

    gauge.leave(4000)
    gauge.leave(4000)
    gauge.leave(4000)
    assert gauge.inflight == 0
    snapshot = gauge.snapshot()
    assert snapshot["capacity"] == 2
    assert snapshot["samples"] == 3
    # 真实耗时 4 秒会把初始 6 秒的平均值拉下来
    assert snapshot["avg_seconds"] < 6.0


def test_queue_gauge_ignores_cache_fast_and_broken_samples() -> None:
    gauge = QueueGauge(capacity=2, avg_seconds=5.0)
    gauge.leave(20)  # 缓存命中，几毫秒
    gauge.leave(999_000)  # 冷启动异常样本
    gauge.leave(None)  # 没有耗时
    assert gauge.snapshot()["samples"] == 0
    assert gauge.snapshot()["avg_seconds"] == pytest.approx(5.0, abs=0.01)


# ---------------------------------------------------------------- 端到端
@pytest.fixture()
def service(mock_settings: Settings, sample_raw_dir: Path):
    kb = KnowledgeBase(mock_settings)
    kb.sync()
    chat = ChatService(mock_settings, kb=kb)
    yield chat
    chat.close()


def test_same_question_twice_is_served_from_cache(service: ChatService) -> None:
    first = service.chat("c1", "在读证明在哪里办", threshold=0.0)
    assert first.cached is False

    second = service.chat("c2", "在读证明 在哪里办？", threshold=0.0)
    assert second.cached is True
    assert second.answer == first.answer
    assert [c.chunk_id for c in second.citations] == [c.chunk_id for c in first.citations]
    assert second.latency_ms == 0.0


def test_cache_is_skipped_when_there_is_history(service: ChatService) -> None:
    service.chat("m1", "休学最长可以多久", threshold=0.0)
    follow = service.chat("m1", "休学最长可以多久", threshold=0.0)
    assert follow.cached is False, "有上下文时同一句话的答案可能不同，不能复用"


def test_stream_replays_cached_answer(service: ChatService) -> None:
    list(service.chat_stream("s1", "图书馆周五几点开门", threshold=0.0))
    events = list(service.chat_stream("s2", "图书馆周五几点开门", threshold=0.0))

    kinds = [event["type"] for event in events]
    assert kinds == ["meta", "token", "done"]
    assert events[0]["cached"] is True
    assert events[2]["cached"] is True
    assert events[2]["answer"] == events[1]["text"]


def test_sync_clears_the_cache(service: ChatService) -> None:
    service.chat("k1", "在读证明在哪里办", threshold=0.0)
    assert service.cache is not None
    assert service.cache.stats().size == 1

    service.kb.sync()  # 索引同步完成 → 旧答案作废
    assert service.cache.stats().size == 0


def test_queue_counter_drops_back_to_zero(service: ChatService) -> None:
    service.chat("q1", "会议费的报销标准", threshold=0.0)
    assert service.queue.inflight == 0, "请求结束后必须释放位置，否则 ETA 会越估越长"
    # mock 链路几十毫秒就答完，低于取样下限，所以平均耗时仍是初始值
    assert service.queue.snapshot()["samples"] == 0

    service.queue.enter()
    service.queue.leave(2500)
    assert service.queue.snapshot()["samples"] == 1
