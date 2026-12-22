"""排队估算：告诉用户"前面还有几个人、大概等多久"。

模型同一时刻只算得动 ``--parallel`` 条（本项目默认 2）。第 3 个人开始问的时候
并没有失败，只是排在后面，体感上却和"卡住了"一模一样——所以要么给个位置提示，
要么就会被当成坏了。

这里只做一件事：数一下**进来时已经有几个人在跑**，用最近几次的真实耗时估个 ETA。
刻意做得简单：

* 只统计真实生成（>0.3 秒）且没超时的样本，缓存命中的毫秒返回不参与平均；
* 平均用 EWMA，机器忙闲变化时能跟上，又不被个别 30 秒的冷启动样本带跑；
* 估算只用于展示，不参与任何调度——超时/限流是另外的机制。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

#: 低于这个耗时的样本不参与平均（缓存命中、参数校验失败等）
_MIN_SAMPLE_MS = 300.0
#: 超过这个耗时的样本不参与平均（冷启动、模型重载）
_MAX_SAMPLE_MS = 60_000.0


@dataclass(frozen=True)
class Ticket:
    """一次请求的排队凭据。``position`` 是"我前面还有几个人"。"""

    position: int
    eta_seconds: float

    @property
    def waiting(self) -> bool:
        return self.position > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "eta_seconds": round(self.eta_seconds, 1),
            "waiting": self.waiting,
        }


class QueueGauge:
    """并发计数 + 等待时间估算。线程安全。"""

    def __init__(
        self, *, capacity: int = 2, avg_seconds: float = 6.0, alpha: float = 0.3
    ) -> None:
        self.capacity = max(1, int(capacity))
        self._avg_seconds = max(0.2, float(avg_seconds))
        self._alpha = min(1.0, max(0.05, float(alpha)))
        self._inflight = 0
        self._samples = 0
        self._lock = threading.Lock()

    # ---- 计数 ----
    def enter(self) -> Ticket:
        """登记一个请求，返回它前面的排队情况（``position == 0`` 表示直接算）。"""
        with self._lock:
            ahead = self._inflight
            self._inflight += 1
            # 前面的人每人占一条通道；超出并发能力的那部分才是真等待
            excess = max(0, ahead - (self.capacity - 1))
            eta = excess * self._avg_seconds / self.capacity
            return Ticket(position=ahead, eta_seconds=eta)

    def leave(self, latency_ms: float | None = None) -> None:
        """请求结束，登记耗时并释放一个位置。"""
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            if latency_ms is None:
                return
            try:
                value = float(latency_ms)
            except (TypeError, ValueError):
                return
            if value < _MIN_SAMPLE_MS or value > _MAX_SAMPLE_MS:
                return
            seconds = value / 1000.0
            self._avg_seconds = (1 - self._alpha) * self._avg_seconds + self._alpha * seconds
            self._samples += 1

    # ---- 只读 ----
    @property
    def inflight(self) -> int:
        with self._lock:
            return self._inflight

    @property
    def avg_seconds(self) -> float:
        with self._lock:
            return self._avg_seconds

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "inflight": self._inflight,
                "capacity": self.capacity,
                "avg_seconds": round(self._avg_seconds, 2),
                "samples": self._samples,
            }
