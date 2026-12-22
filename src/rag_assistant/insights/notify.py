"""出事给手机推一条告警，让手机响铃/震动。

为什么单独一个模块：告警是**外部副作用**，比周报更敏感——配错一次就是半夜把
人叫起来，或者该叫的时候没叫。所以这里把"发什么"和"什么时候发"分开：

* :func:`build_request` 只负责把一条告警翻译成某个通道的 HTTP 请求（纯函数，好测）；
* :class:`AlertState` 只负责节流：同一个故障不刷屏，持续故障按间隔重发，恢复了
  发一条"已恢复"；
* :class:`Notifier` 把两者接起来，并且**任何通道失败都不抛异常**，只记日志。

支持的通道（都能在国内直连，实测 0.4–1.1 s）：

=========  ==================================================================
``ntfy``   手机装 ntfy App，订阅一个随机 topic 即可，不需要注册（默认）
``bark``   iOS，App 里拿到 key 填进来
``wecom``  企业微信群机器人 webhook
``dingtalk`` 钉钉群机器人 webhook
``pushdeer`` PushDeer 的 pushkey
=========  ==================================================================

配置文件默认 ``config/notify.yaml``（**不进仓库**，里面是 topic/key）：

.. code-block:: yaml

    notify:
      enabled: true
      cooldown_seconds: 300      # 同一类告警最短间隔
      repeat_seconds: 1800       # 故障一直没好，多久再提醒一次
      notify_recovery: true      # 恢复时发一条"已恢复"
      channels:
        - kind: ntfy
          topic: ragzzdx-xxxxxxxx
          server: https://ntfy.sh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import quote

import yaml

from ..logging_setup import get_logger

logger = get_logger("insights.notify")

#: 告警等级 -> 各通道的"最吵"程度
PRIORITIES = ("low", "default", "high", "urgent")

#: ntfy 的 priority 取值（4=high, 5=max，max 会突破免打扰并震动）
_NTFY_PRIORITY = {"low": 2, "default": 3, "high": 4, "urgent": 5}

#: 状态严重度：用来判断"这条告警是不是升级了"（升级的必须发出去，不能被冷却吞掉）。
_STATE_SEVERITY = {"OK": 0, "WARN": 1, "DOWN": 2}


def _severity(state: str) -> int:
    """未知状态按 WARN 处理，避免把新状态误当成"最严重"。"""
    return _STATE_SEVERITY.get(state, 1)

DEFAULT_CONFIG_PATH = "config/notify.yaml"
DEFAULT_TIMEOUT = 8.0


@dataclass(frozen=True)
class Channel:
    """一个推送通道。``options`` 里放该通道自己的字段（topic / webhook / key）。"""

    kind: str
    options: Mapping[str, str] = field(default_factory=dict)
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or f"{self.kind}:{self.options.get('topic') or self.options.get('key') or 'default'}"


@dataclass(frozen=True)
class NotifyConfig:
    """整份配置。缺文件/坏文件一律当作"没配"，绝不让告警把主流程带崩。"""

    enabled: bool = False
    channels: tuple[Channel, ...] = ()
    cooldown_seconds: float = 300.0
    repeat_seconds: float = 1800.0
    notify_recovery: bool = True
    timeout_seconds: float = DEFAULT_TIMEOUT

    @property
    def usable(self) -> bool:
        return self.enabled and bool(self.channels)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "NotifyConfig":
        raw = dict((data or {}).get("notify") or {})
        channels: list[Channel] = []
        for item in raw.get("channels") or []:
            if not isinstance(item, Mapping):
                continue
            kind = str(item.get("kind") or "").strip().lower()
            if not kind or item.get("enabled") is False:
                continue
            options = {
                str(key): str(value)
                for key, value in item.items()
                if key not in {"kind", "name", "enabled"} and value is not None
            }
            channels.append(Channel(kind=kind, options=options, name=str(item.get("name") or "")))
        return cls(
            enabled=bool(raw.get("enabled", False)),
            channels=tuple(channels),
            cooldown_seconds=_positive(raw.get("cooldown_seconds"), 300.0),
            repeat_seconds=_positive(raw.get("repeat_seconds"), 1800.0),
            notify_recovery=bool(raw.get("notify_recovery", True)),
            timeout_seconds=_positive(raw.get("timeout_seconds"), DEFAULT_TIMEOUT),
        )

    @classmethod
    def load(cls, path: str | Path) -> "NotifyConfig":
        target = Path(path)
        if not target.exists():
            return cls()
        try:
            data = yaml.safe_load(target.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - 配置坏了只能退化，不能崩
            logger.warning("告警配置读取失败（%s）：%s", target, exc)
            return cls()
        if not isinstance(data, Mapping):
            logger.warning("告警配置格式不对（%s）：顶层应该是 mapping", target)
            return cls()
        return cls.from_dict(data)


def _positive(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if number > 0 else fallback


@dataclass(frozen=True)
class Request:
    """一次 HTTP 推送：够简单，纯函数造出来就能断言。"""

    method: str
    url: str
    body: bytes = b""
    headers: Mapping[str, str] = field(default_factory=dict)


def build_request(channel: Channel, title: str, body: str, *, priority: str = "high") -> Request:
    """把一条告警翻译成该通道的请求。未知通道抛 :class:`ValueError`。"""
    level = priority if priority in PRIORITIES else "high"
    text = f"{title}\n{body}".strip()
    ot = channel.options

    if channel.kind == "ntfy":
        topic = ot.get("topic", "").strip()
        if not topic:
            raise ValueError("ntfy 通道缺少 topic")
        server = (ot.get("server") or "https://ntfy.sh").rstrip("/")
        payload = {
            "topic": topic,
            "title": title,
            "message": body,
            "priority": _NTFY_PRIORITY[level],
            "tags": ["rotating_light"] if level in {"high", "urgent"} else ["warning"],
        }
        return Request("POST", server, _json_bytes(payload), {"Content-Type": "application/json"})

    if channel.kind == "bark":
        key = ot.get("key", "").strip()
        if not key:
            raise ValueError("bark 通道缺少 key")
        server = (ot.get("server") or "https://api.day.app").rstrip("/")
        query = "?sound=alarm&group=rag&level=timeSensitive" if level in {"high", "urgent"} else "?group=rag"
        return Request("GET", f"{server}/{key}/{quote(title, safe='')}/{quote(body, safe='')}{query}")

    if channel.kind in {"wecom", "dingtalk"}:
        webhook = (ot.get("webhook") or ot.get("url") or "").strip()
        if not webhook:
            raise ValueError(f"{channel.kind} 通道缺少 webhook")
        payload = {"msgtype": "text", "text": {"content": text}}
        return Request("POST", webhook, _json_bytes(payload), {"Content-Type": "application/json"})

    if channel.kind == "pushdeer":
        key = (ot.get("key") or ot.get("pushkey") or "").strip()
        if not key:
            raise ValueError("pushdeer 通道缺少 key")
        server = (ot.get("server") or "https://api2.pushdeer.com").rstrip("/")
        payload = {"pushkey": key, "text": title, "desp": body, "type": "markdown"}
        return Request("POST", f"{server}/message/push", _json_bytes(payload), {"Content-Type": "application/json"})

    raise ValueError(f"不认识的告警通道：{channel.kind}")


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


Opener = Callable[[Request, float], int]


def default_opener(request: Request, timeout: float) -> int:
    """真发一次请求，返回 HTTP 状态码。用 urllib，不额外引入运行期依赖。"""
    data = request.body or None
    http_request = urllib.request.Request(  # noqa: S310 - 目标来自配置，不是用户输入
        request.url,
        data=data,
        method=request.method,
        headers=dict(request.headers),
    )
    with urllib.request.urlopen(http_request, timeout=timeout) as response:  # noqa: S310
        response.read(200)
        return int(response.status)


@dataclass
class AlertState:
    """节流状态机：什么时候该真的发一条。"""

    cooldown_seconds: float = 300.0
    repeat_seconds: float = 1800.0
    notify_recovery: bool = True
    state: str = ""
    _last_sent: float = 0.0
    _sent_any: bool = False

    def observe(self, state: str, now: float | None = None) -> str | None:
        """输入当前状态，返回 ``"alert"`` / ``"repeat"`` / ``"recover"`` / ``None``。"""
        moment = time.monotonic() if now is None else now
        previous, self.state = self.state, state

        if state == "OK":
            if previous and previous != "OK" and self.notify_recovery:
                return "recover"
            return None

        if previous != state:
            # 状态变化本身就是一条新信息：立刻发，但别突破冷却（防止抖动刷屏）。
            # 例外：严重度升级（WARN → DOWN）必须发出去——现场最想收到的就是这条，
            # 而它通常发生在首次告警后十几秒，正好落在冷却窗口里被吞掉过。
            escalated = _severity(state) > _severity(previous) and previous != ""
            floor = 10.0 if escalated else min(self.cooldown_seconds, 30.0)
            if not self._sent_any or moment - self._last_sent >= floor:
                self._last_sent = moment
                self._sent_any = True
                return "alert"
            return None

        if moment - self._last_sent >= self.repeat_seconds:
            self._last_sent = moment
            self._sent_any = True
            return "repeat"
        return None


@dataclass
class NotifyDelivery:
    """一个通道的投递结果。"""

    channel: str
    ok: bool
    status: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"channel": self.channel, "ok": self.ok}
        if self.status:
            payload["status"] = self.status
        if self.error:
            payload["error"] = self.error
        return payload


class Notifier:
    """按配置把告警发出去；内部维护节流状态。"""

    def __init__(
        self,
        config: NotifyConfig,
        *,
        opener: Opener | None = None,
        now: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self._opener = opener or default_opener
        self._now = now or time.monotonic
        self.state = AlertState(
            cooldown_seconds=config.cooldown_seconds,
            repeat_seconds=config.repeat_seconds,
            notify_recovery=config.notify_recovery,
        )
        self.sent = 0
        self.failures = 0

    def send(self, title: str, body: str, *, priority: str = "high") -> list[NotifyDelivery]:
        """发给所有通道。任何异常都吞掉，只记日志与计数。"""
        results: list[NotifyDelivery] = []
        for channel in self.config.channels:
            try:
                request = build_request(channel, title, body, priority=priority)
            except ValueError as exc:
                logger.warning("告警通道配置不完整（%s）：%s", channel.label, exc)
                results.append(NotifyDelivery(channel.label, False, error=str(exc)))
                self.failures += 1
                continue
            try:
                status = self._opener(request, self.config.timeout_seconds)
            except urllib.error.HTTPError as exc:  # 4xx/5xx 也会抛
                self.failures += 1
                results.append(NotifyDelivery(channel.label, False, status=int(exc.code), error=str(exc)))
                logger.warning("告警发送失败（%s）：HTTP %s", channel.label, exc.code)
                continue
            except Exception as exc:  # noqa: BLE001 - 网络/超时/编码都算失败
                self.failures += 1
                results.append(NotifyDelivery(channel.label, False, error=f"{type(exc).__name__}: {exc}"))
                logger.warning("告警发送失败（%s）：%s: %s", channel.label, type(exc).__name__, exc)
                continue
            self.sent += 1
            results.append(NotifyDelivery(channel.label, True, status=status))
            logger.info("告警已推送（%s）：%s", channel.label, title)
        return results

    def handle_state(self, state: str, detail: str = "", *, url: str = "") -> list[NotifyDelivery]:
        """心跳每轮调用：该发就发，不该发就什么都不做。"""
        action = self.state.observe(state, self._now())
        if action is None:
            return []
        if action == "recover":
            return self.send(
                "RAG 助手已恢复",
                f"服务状态回到 OK。{detail}".strip(),
                priority="default",
            )
        title = "RAG 助手 DOWN" if state == "DOWN" else "RAG 助手告警"
        prefix = "持续异常" if action == "repeat" else "状态异常"
        body = "\n".join(
            part
            for part in (
                f"{prefix}：{state}",
                detail.strip(),
                f"地址：{url}" if url else "",
                time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            if part
        )
        return self.send(title, body, priority="urgent" if state == "DOWN" else "high")


def notify_config_path(root: str | Path, configured: str = DEFAULT_CONFIG_PATH) -> Path:
    """配置路径：相对路径按仓库根解析（脚本从任意目录被调用也能找到）。"""
    path = Path(configured)
    return path if path.is_absolute() else Path(root) / path


def send_test(config: NotifyConfig, *, opener: Opener | None = None) -> list[NotifyDelivery]:
    """发一条测试告警，用来确认手机那头真的会响。"""
    notifier = Notifier(config, opener=opener)
    return notifier.send(
        "RAG 助手告警测试",
        "这条是测试消息：收到说明手机端配置好了。\n" + time.strftime("%Y-%m-%d %H:%M:%S"),
        priority="urgent",
    )


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 助手告警通道自检")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="告警配置文件")
    parser.add_argument("--test", action="store_true", help="发一条测试告警")
    parser.add_argument("--list", action="store_true", help="只打印当前配置")
    args = parser.parse_args(list(argv) if argv is not None else None)

    # src/rag_assistant/insights/notify.py → 仓库根
    root = Path(__file__).resolve().parents[3]
    config = NotifyConfig.load(notify_config_path(root, args.config))
    print(f"配置：{notify_config_path(root, args.config)}")
    print(f"启用：{config.enabled}　通道：{len(config.channels)}　冷却 {config.cooldown_seconds:.0f}s / 重发 {config.repeat_seconds:.0f}s")
    for channel in config.channels:
        print(f"  - {channel.label}")
    if args.list or not args.test:
        return 0
    if not config.usable:
        print("没有可用通道（检查 enabled 与 channels），未发送。", file=sys.stderr)
        return 1
    results = send_test(config)
    for item in results:
        print(f"  {'OK ' if item.ok else 'ERR'} {item.channel} {item.status or item.error}")
    return 0 if any(item.ok for item in results) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
