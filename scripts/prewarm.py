"""把演示用的高频问题先问一遍，让答案进缓存。

为什么要这个：现场 100 个人同时点"休学最长多久"，如果每个人都走一遍
检索 + 生成，排队会把 P95 顶到 40 秒；缓存命中后是毫秒级。

用法::

    python scripts/prewarm.py                           # 用内置 6 个演示问题
    python scripts/prewarm.py --questions q.txt         # 一行一个问题
    python scripts/prewarm.py --url http://127.0.0.1:8000 --user 20230001 --password xxx
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

DEMO_QUESTIONS = [
    "在读证明在哪里办？多久能拿到？",
    "休学最长可以多久？",
    "图书馆周五几点开门？",
    "复学需要提交什么材料？",
    "会议费的报销标准是多少？",
    "车辆进校怎么预约？",
]


def load_questions(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]


def login(client: httpx.Client, user: str, password: str) -> bool:
    if not user:
        response = client.post("/auth/guest")
    else:
        response = client.post("/auth/login", json={"id": user, "password": password})
    return response.status_code == 200


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="预热演示问题（写入答案缓存）")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", default="", help="问题文件，一行一条")
    parser.add_argument("--user", default="", help="登录账号；留空则用访客身份")
    parser.add_argument("--password", default="")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    questions = load_questions(args.questions) if args.questions else DEMO_QUESTIONS
    total = time.perf_counter()
    ok = 0
    with httpx.Client(base_url=args.url, timeout=args.timeout) as client:
        if not login(client, args.user, args.password):
            print("登录失败：检查账号或确认访客入口已开启", file=sys.stderr)
            return 1
        for index, question in enumerate(questions, 1):
            started = time.perf_counter()
            try:
                response = client.post("/chat", json={"question": question, "session_id": f"prewarm-{index}"})
                payload = response.json() if response.status_code == 200 else {}
            except Exception as exc:  # noqa: BLE001
                print(f"  {index}. 失败 {question}：{type(exc).__name__}: {exc}")
                continue
            took = (time.perf_counter() - started) * 1000
            if response.status_code != 200:
                print(f"  {index}. HTTP {response.status_code} {question}")
                continue
            ok += 1
            flag = "缓存" if payload.get("cached") else "生成"
            answer = (payload.get("answer") or "").replace("\n", " ")[:40]
            print(f"  {index}. [{flag}] {took:7.0f}ms  {question}  -> {answer}")
    print(f"\n完成 {ok}/{len(questions)}，用时 {time.perf_counter() - total:.1f}s")
    return 0 if ok == len(questions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
