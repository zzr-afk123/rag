"""给老的 qa.jsonl 补 `refusal_reason` 字段（离线重放检索判定，不调用模型）。

早期版本只记录"是否拒答"，没记原因，于是部门看板的「补料清单」分不清
"知识库缺文件"和"本来就跑题"——跑题问题被拒答是设计行为，不该让科室去补文件。

这个脚本对缺字段的拒答记录重跑一次**检索**（不生成、不调 LLM），按当前口径补上：

- ``off_topic``         —— 问题内容词不在召回片段里，属跑题
- ``below_threshold``   —— 有召回但相关度不够
- ``claim_unsupported`` —— 检索有依据，当时是逐句校验/引用闸门拦下的

原始文件先备份成 ``qa.jsonl.bak-<时间戳>``，只加字段、不改其他内容。

用法::

    python scripts/backfill_qa_reason.py --dry-run
    python scripts/backfill_qa_reason.py
    python scripts/backfill_qa_reason.py --log logs/qa.jsonl.2026-11-20
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_assistant.kb import KnowledgeBase  # noqa: E402
from rag_assistant.logging_setup import setup_logging  # noqa: E402

_OFF_TOPIC = "off_topic"
_BELOW = "below_threshold"
_UNSUPPORTED = "claim_unsupported"


def needs_backfill(record: dict) -> bool:
    if not record.get("refused"):
        return False
    if str(record.get("refusal_reason") or "").strip():
        return False
    return bool(str(record.get("question") or "").strip())


def classify(kb: KnowledgeBase, question: str) -> str:
    result = kb.search(question, top_n=1)
    reason = str(result.diagnostics.get("reason") or "")
    if reason == _OFF_TOPIC:
        return _OFF_TOPIC
    if not result.has_evidence:
        return _BELOW
    return _UNSUPPORTED


def make_deep_classifier(kb: KnowledgeBase) -> Callable[[str], str]:
    """走完整问答链路（含三层闸门）重判一次，答案能出就记 ``ok``。"""
    from rag_assistant.chat_service import ChatService

    service = ChatService(kb=kb)

    def classify_deep(question: str) -> str:
        try:
            result = service.chat("__recheck__", question, owner="__recheck__")
        except Exception as exc:  # noqa: BLE001 - 单题失败不该中断整批
            print(f"  重判失败：{question[:30]}（{type(exc).__name__}）", file=sys.stderr)
            return _BELOW
        if not result.refused:
            reason = "ok"
        else:
            reason = str(result.refusal_reason or "refused")
        print(f"  重判 {question[:24]} -> {reason}", file=sys.stderr, flush=True)
        return reason

    return classify_deep


def backfill(
    path: Path,
    *,
    kb: KnowledgeBase,
    dry_run: bool = False,
    recheck: bool = False,
    classify_fn: Callable[[str], str] | None = None,
    cache: dict[str, str] | None = None,
) -> dict[str, int | str]:
    """recheck=True 时按「现在能不能答上」重判所有拒答记录，写进 recheck_reason。

    ``cache`` 可跨文件共享：同一个问题在多个轮转文件里出现时只重判一次
    （``--deep`` 每题都要调模型，跨文件复用能把 169 条压到 60 多条）。
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    stats: dict[str, int | str] = {"file": str(path), "lines": len(lines), "patched": 0,
                                   _OFF_TOPIC: 0, _BELOW: 0, _UNSUPPORTED: 0, "ok": 0,
                                   "refused": 0, "skipped": 0}
    cache = cache if cache is not None else {}
    out: list[str] = []
    for line in lines:
        if not line.strip():
            out.append(line)
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            stats["skipped"] += 1
            out.append(line)
            continue
        if not isinstance(record, dict):
            out.append(line)
            continue
        target_field = "refusal_reason"
        if recheck:
            if not record.get("refused"):
                out.append(line)
                continue
            target_field = "recheck_reason"
        elif not needs_backfill(record):
            out.append(line)
            continue

        question = str(record.get("question") or "").strip()
        if not question:
            out.append(line)
            continue
        reason = cache.get(question)
        if reason is None:
            reason = classify_fn(question) if classify_fn else classify(kb, question)
            cache[question] = reason
        record[target_field] = reason
        record["reason_source"] = "recheck" if recheck else "backfill"
        if recheck:
            record["recheck_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        stats[reason] = int(stats.get(reason) or 0) + 1
        stats["patched"] = int(stats["patched"]) + 1
        out.append(json.dumps(record, ensure_ascii=False))

    if int(stats["patched"]) and not dry_run:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(path, path.with_name(f"{path.name}.bak-{stamp}"))
        tmp = path.with_name(f"{path.name}.tmp")
        tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
        tmp.replace(path)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="回填 qa.jsonl 的 refusal_reason")
    parser.add_argument("--log", default=str(PROJECT_ROOT / "logs" / "qa.jsonl"), help="问答日志路径")
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    parser.add_argument("--all", action="store_true", help="同时处理轮转出来的 qa.jsonl.* 文件")
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="按当前索引重判所有拒答记录（写 recheck_reason），用于清理「现在其实答得上」的历史缺口",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="重判时走完整问答链路（会调模型，慢但结论更接近真实体验）",
    )
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover - 老 Python/被重定向
            pass

    if args.deep:
        # 重判会产生问答记录，落到临时目录，别污染真实 qa.jsonl
        os.environ["RAG_LOG_DIR"] = tempfile.mkdtemp(prefix="rag-recheck-logs-")
    setup_logging()
    target = Path(args.log)
    if not target.exists():
        print(f"没找到日志：{target}")
        return 1

    files = [target]
    if args.all:
        files = sorted(target.parent.glob(f"{target.name}*"))
        files = [item for item in files if item.is_file() and ".bak-" not in item.name and not item.name.endswith(".tmp")]

    kb = KnowledgeBase()
    classify_fn = make_deep_classifier(kb) if args.deep else None
    total = 0
    totals: dict[str, int] = {_OFF_TOPIC: 0, _BELOW: 0, _UNSUPPORTED: 0, "ok": 0}
    shared_cache: dict[str, str] = {}
    for path in files:
        stats = backfill(
            path,
            kb=kb,
            dry_run=args.dry_run,
            recheck=args.recheck,
            classify_fn=classify_fn,
            cache=shared_cache,
        )
        total += int(stats["patched"])
        for key in totals:
            totals[key] += int(stats.get(key) or 0)
        head = "重判" if args.recheck else "需补"
        print(
            f"{path.name}: 共 {stats['lines']} 行，{head} {stats['patched']} 条"
            f"（跑题 {stats[_OFF_TOPIC]} / 低于门槛 {stats[_BELOW]} /"
            f" 有依据但没答好 {stats[_UNSUPPORTED]} / 现在答得上 {stats.get('ok', 0)}）",
            flush=True,
        )
    print(
        f"合计：跑题 {totals[_OFF_TOPIC]} / 低于门槛 {totals[_BELOW]} /"
        f" 有依据但没答好 {totals[_UNSUPPORTED]} / 现在答得上 {totals['ok']}"
    )
    if args.dry_run:
        print(f"dry-run：实际未写文件。合计需补 {total} 条。")
    else:
        print(f"完成：合计补了 {total} 条；原文件已备份为 *.bak-<时间戳>。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
