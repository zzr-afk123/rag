"""答案缓存：同一批问题别让模型算两遍。

现场演示时最常见的画面是十几个人同时点同一个问题（"在读证明怎么办"）。
检索 + 生成一次要 1.5–4 秒，而第二个人开始问的时候答案往往一字不差，
所以缓存能把这些重复请求从"排队几秒"变成"毫秒返回"，也不影响答案口径：
**缓存里存的仍然是"真实模型 + 真实检索"的产物**，只是复用一次。

几条刻意的取舍：

* 只在**没有多轮历史**时命中：有上下文时同一个问句的答案可能不同；
* key 里带阈值：阈值是判定"有没有依据"的开关，不同阈值不能共享答案；
* 索引一变就整体失效（:meth:`ChatService` 里挂 ``kb.on_sync_done``）：
  知识库更新后还发旧答案，比慢更糟；
* 命中时**深拷贝**返回：调用方会往里塞会话/日志字段，不能污染缓存对象。
"""

from __future__ import annotations

import copy
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

#: 归一化时丢掉的东西：空白、标点、全角符号。问句的"意思"不在这些字符上。
_NOISE = re.compile(r"[\s　，。！？、；：\"'“”‘’（）()\[\]{}【】…—\-–_.,!?;:/\\]+")


def normalize_question(question: str) -> str:
    """把"在读证明 怎么办？"和"在读证明怎么办"折叠成同一个 key。"""
    return _NOISE.sub("", (question or "").strip().lower())


@dataclass(frozen=True)
class CacheStats:
    """给运维台/日志看的计数。"""

    size: int
    hits: int
    misses: int
    ttl_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "hits": self.hits,
            "misses": self.misses,
            "ttl_seconds": self.ttl_seconds,
        }


@dataclass
class _Entry:
    value: dict[str, Any]
    stored_at: float


class AnswerCache:
    """带 TTL 的 LRU 缓存。线程安全：多个 worker 线程会同时读写。"""

    def __init__(self, *, max_entries: int = 256, ttl_seconds: float = 900.0) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = float(ttl_seconds)
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # ---- key ----
    @staticmethod
    def key(question: str, threshold: float | None = None) -> str:
        """问句 + 阈值 → 缓存键。"""
        level = "auto" if threshold is None else f"{float(threshold):.2f}"
        return f"{normalize_question(question)}|{level}"

    # ---- 读写 ----
    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            if now - entry.stored_at > self.ttl_seconds:
                # 过期就当没有：顺手删掉，免得越攒越多
                self._entries.pop(key, None)
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(entry.value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = _Entry(copy.deepcopy(value), time.monotonic())
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> int:
        """清空并返回清掉的条数（索引更新后调用）。"""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(len(self._entries), self._hits, self._misses, self.ttl_seconds)
