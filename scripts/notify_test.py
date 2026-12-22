"""发一条测试告警，确认手机那头会响。

用法：
    .venv\\Scripts\\python.exe scripts\\notify_test.py
    .venv\\Scripts\\python.exe scripts\\notify_test.py --config config/notify.yaml
    .venv\\Scripts\\python.exe scripts\\notify_test.py --list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_assistant.insights.notify import (  # noqa: E402
    NotifyConfig,
    notify_config_path,
    send_test,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 助手手机告警自检")
    parser.add_argument("--config", default="config/notify.yaml", help="告警配置文件（相对仓库根）")
    parser.add_argument("--list", action="store_true", help="只打印配置，不发消息")
    args = parser.parse_args()

    path = notify_config_path(REPO_ROOT, args.config)
    config = NotifyConfig.load(path)
    print(f"配置：{path}")
    print(
        f"启用：{config.enabled}　通道：{len(config.channels)}　"
        f"冷却 {config.cooldown_seconds:.0f}s / 重发 {config.repeat_seconds:.0f}s"
    )
    for channel in config.channels:
        print(f"  - {channel.label}")

    if args.list:
        return 0
    if not config.usable:
        print("没有可用通道：检查 enabled 与 channels，或先复制 config/notify.yaml.example")
        return 1

    results = send_test(config)
    for item in results:
        print(f"  {'OK ' if item.ok else 'ERR'} {item.channel} {item.status or item.error}")
    if any(item.ok for item in results):
        print("已发出：手机上应该收到一条『RAG 助手告警测试』，按通道设置响铃/震动。")
        return 0
    print("全部失败：检查网络、topic/webhook 是否正确。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
