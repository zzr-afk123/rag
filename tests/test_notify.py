"""手机告警：请求构造、节流状态机、失败不炸主流程。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_assistant.insights import notify as notify_module
from rag_assistant.insights.notify import (
    AlertState,
    Channel,
    Notifier,
    NotifyConfig,
    build_request,
    notify_config_path,
)


def _ntfy(**options: str) -> Channel:
    return Channel(kind="ntfy", options={"topic": "ragzzdx-test", **options})


def test_ntfy_request_uses_json_publish() -> None:
    request = build_request(_ntfy(), "RAG 助手 DOWN", "连续 2 次探活失败", priority="urgent")

    assert request.method == "POST"
    assert request.url == "https://ntfy.sh"
    payload = json.loads(request.body)
    assert payload["topic"] == "ragzzdx-test"
    assert payload["title"] == "RAG 助手 DOWN"
    assert "探活失败" in payload["message"]
    assert payload["priority"] == 5  # urgent 才能突破免打扰


def test_ntfy_request_honours_custom_server() -> None:
    request = build_request(
        _ntfy(server="https://ntfy.example.com/"), "标题", "正文", priority="low"
    )

    assert request.url == "https://ntfy.example.com"
    assert json.loads(request.body)["priority"] == 2


def test_bark_request_uses_alarm_sound() -> None:
    channel = Channel(kind="bark", options={"key": "abc123"})
    request = build_request(channel, "RAG 告警", "服务 DOWN", priority="urgent")

    assert request.method == "GET"
    assert "/abc123/" in request.url
    assert "sound=alarm" in request.url
    assert "level=timeSensitive" in request.url


def test_wecom_and_dingtalk_send_text() -> None:
    for kind in ("wecom", "dingtalk"):
        channel = Channel(kind=kind, options={"webhook": f"https://example.com/{kind}"})
        request = build_request(channel, "标题", "正文")

        assert request.method == "POST"
        assert request.url == f"https://example.com/{kind}"
        payload = json.loads(request.body)
        assert payload["msgtype"] == "text"
        assert "标题" in payload["text"]["content"]
        assert "正文" in payload["text"]["content"]


def test_pushdeer_request() -> None:
    channel = Channel(kind="pushdeer", options={"key": "pd-1"})
    request = build_request(channel, "标题", "正文")

    payload = json.loads(request.body)
    assert payload["pushkey"] == "pd-1"
    assert payload["text"] == "标题"
    assert "pushdeer.com/message/push" in request.url


def test_missing_options_raise() -> None:
    with pytest.raises(ValueError):
        build_request(Channel(kind="ntfy", options={}), "标题", "正文")
    with pytest.raises(ValueError):
        build_request(Channel(kind="bark", options={}), "标题", "正文")
    with pytest.raises(ValueError):
        build_request(Channel(kind="telegram", options={}), "标题", "正文")


def test_config_loads_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "notify.yaml"
    path.write_text(
        """
notify:
  enabled: true
  cooldown_seconds: 60
  repeat_seconds: 600
  channels:
    - kind: ntfy
      topic: t1
    - kind: wecom
      webhook: https://example.com/hook
    - kind: bark
      enabled: false
      key: nope
""",
        encoding="utf-8",
    )

    config = NotifyConfig.load(path)

    assert config.usable is True
    assert [channel.kind for channel in config.channels] == ["ntfy", "wecom"]
    assert config.cooldown_seconds == 60
    assert config.repeat_seconds == 600


def test_config_missing_or_broken_degrades(tmp_path: Path) -> None:
    assert NotifyConfig.load(tmp_path / "nope.yaml").usable is False

    broken = tmp_path / "broken.yaml"
    broken.write_text("notify: [unclosed", encoding="utf-8")
    assert NotifyConfig.load(broken).usable is False

    empty = tmp_path / "empty.yaml"
    empty.write_text("notify:\n  enabled: true\n", encoding="utf-8")
    assert NotifyConfig.load(empty).usable is False  # 没通道等于没配


def test_alert_state_alerts_once_then_repeats() -> None:
    state = AlertState(cooldown_seconds=30, repeat_seconds=100, notify_recovery=True)

    assert state.observe("OK", now=0) is None
    assert state.observe("WARN", now=10) == "alert"
    assert state.observe("WARN", now=20) is None  # 冷却中不刷屏
    assert state.observe("WARN", now=110) == "repeat"  # 持续异常按间隔重发
    assert state.observe("DOWN", now=200) == "alert"  # 恶化算新事件
    assert state.observe("OK", now=300) == "recover"
    assert state.observe("OK", now=310) is None


def test_alert_state_escalation_ignores_the_cooldown() -> None:
    """首次告警 27 秒后恶化成 DOWN：冷却没到，也必须发出去。"""
    state = AlertState(cooldown_seconds=300, repeat_seconds=1800, notify_recovery=True)

    assert state.observe("WARN", now=0) == "alert"
    assert state.observe("DOWN", now=27) == "alert"  # 升级：不受 300s 冷却限制
    assert state.observe("WARN", now=30) is None  # 抖动回去不重复发
    assert state.observe("DOWN", now=40) == "alert"  # 再次升级，间隔 > 10s 就发


def test_alert_state_can_stay_quiet_on_recovery() -> None:
    state = AlertState(cooldown_seconds=30, repeat_seconds=100, notify_recovery=False)

    assert state.observe("OK", now=0) is None
    assert state.observe("DOWN", now=10) == "alert"
    assert state.observe("OK", now=20) is None


def test_notifier_sends_to_every_channel() -> None:
    sent: list[str] = []

    def opener(request, timeout):  # noqa: ANN001, ANN202
        sent.append(request.url)
        return 200

    config = NotifyConfig(
        enabled=True,
        channels=(
            Channel(kind="ntfy", options={"topic": "t1"}),
            Channel(kind="bark", options={"key": "k1"}),
        ),
    )
    notifier = Notifier(config, opener=opener)

    results = notifier.send("标题", "正文", priority="urgent")

    assert [item.ok for item in results] == [True, True]
    assert len(sent) == 2
    assert notifier.sent == 2
    assert notifier.failures == 0


def test_notifier_swallows_failures() -> None:
    def opener(request, timeout):  # noqa: ANN001, ANN202
        raise TimeoutError("网络又不行了")

    config = NotifyConfig(enabled=True, channels=(Channel(kind="ntfy", options={"topic": "t1"}),))
    notifier = Notifier(config, opener=opener)

    results = notifier.send("标题", "正文")

    assert results[0].ok is False
    assert "TimeoutError" in results[0].error
    assert notifier.failures == 1


def test_notifier_keeps_going_when_one_channel_is_misconfigured() -> None:
    def opener(request, timeout):  # noqa: ANN001, ANN202
        return 200

    config = NotifyConfig(
        enabled=True,
        channels=(Channel(kind="ntfy", options={}), Channel(kind="bark", options={"key": "k"})),
    )
    notifier = Notifier(config, opener=opener)

    results = notifier.send("标题", "正文")

    assert [item.ok for item in results] == [False, True]


def test_handle_state_produces_alert_and_recovery() -> None:
    sent: list[dict] = []

    def opener(request, timeout):  # noqa: ANN001, ANN202
        sent.append(json.loads(request.body) if request.body else {"url": request.url})
        return 200

    config = NotifyConfig(enabled=True, channels=(Channel(kind="ntfy", options={"topic": "t"}),))
    clock = [0.0]
    notifier = Notifier(config, opener=opener, now=lambda: clock[0])

    assert notifier.handle_state("OK", "") == []
    clock[0] = 10
    first = notifier.handle_state("DOWN", "连续 2 次探活失败", url="http://127.0.0.1:8000")
    assert len(first) == 1
    assert sent[0]["title"] == "RAG 助手 DOWN"
    assert sent[0]["priority"] == 5
    assert "127.0.0.1:8000" in sent[0]["message"]

    clock[0] = 20
    assert notifier.handle_state("DOWN", "") == []  # 冷却中

    clock[0] = 2000
    assert len(notifier.handle_state("OK", "")) == 1
    assert sent[-1]["title"] == "RAG 助手已恢复"


def test_notify_config_path_resolves_against_repo_root(tmp_path: Path) -> None:
    assert notify_config_path(tmp_path) == tmp_path / "config" / "notify.yaml"
    absolute = tmp_path / "custom.yaml"
    assert notify_config_path(tmp_path, str(absolute)) == absolute


def test_default_opener_uses_urllib(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        status = 200

        def read(self, size: int) -> bytes:  # noqa: ARG002
            return b"{}"

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_urlopen(request, timeout):  # noqa: ANN001, ANN202
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(notify_module.urllib.request, "urlopen", fake_urlopen)

    status = notify_module.default_opener(
        build_request(_ntfy(), "标题", "正文"), timeout=3.0
    )

    assert status == 200
    assert captured["url"] == "https://ntfy.sh"
    assert captured["timeout"] == 3.0
