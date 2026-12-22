"""对话服务：把知识库、会话、改写、生成串成"一次问答"。

为什么单独一层而不是塞进 API：
- 阶段 D 的 FastAPI、CLI 演示脚本、阶段 F 的评测脚本都需要"给问题拿答案"，
  但都不该关心 HTTP 或 SSE；
- 会话写入、日志落盘、usage 汇总这些"每次问答都要做"的副作用集中在这里，
  避免在路由里散落。

日志口径：写进 ``logs/qa.jsonl`` 的字段是固定的（问题、改写、召回 ID、耗时、
是否拒答、token 用量）。**不记录完整答案正文**，避免把制度原文与用户问题
长期堆积在日志里。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from .config import Settings, get_settings
from .departments import DepartmentDirectory
from .generation.answerer import Answerer, AnswerResult
from .generation.cache import AnswerCache
from .generation.citation import Citation
from .generation.queue import QueueGauge, Ticket
from .generation.rewriter import QueryRewriter
from .insights.live import LiveTracker
from .kb import KnowledgeBase
from .llm import LLMClient, get_guest_llm, get_llm
from .logging_setup import get_logger, log_qa
from .session.store import HistoryTurn, SessionManager

logger = get_logger("chat")


@dataclass
class ChatReply:
    """对外的一轮问答结果。"""

    session_id: str
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    rewritten_query: str = ""
    extra_queries: list[str] = field(default_factory=list)
    closest_docs: list[dict[str, object]] = field(default_factory=list)
    #: 命中的相关部门（含联系方式），前端渲染成卡片；不进入 answer 正文
    contacts: list[dict[str, object]] = field(default_factory=list)
    latency_ms: float = 0.0
    usage_prompt: int = 0
    usage_completion: int = 0
    #: 这次回答是不是直接复用了缓存（同一个问句、索引没变过）
    cached: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "question": self.question,
            "answer": self.answer,
            "citations": [citation.to_dict() for citation in self.citations],
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "rewritten_query": self.rewritten_query,
            "extra_queries": self.extra_queries,
            "closest_docs": self.closest_docs,
            "contacts": self.contacts,
            "latency_ms": round(self.latency_ms, 1),
            "usage": {"prompt_tokens": self.usage_prompt, "completion_tokens": self.usage_completion},
            "cached": self.cached,
        }


class ChatService:
    """问答门面。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        kb: KnowledgeBase | None = None,
        llm: LLMClient | None = None,
        guest_llm: LLMClient | None = None,
        sessions: SessionManager | None = None,
        live: LiveTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.kb = kb or KnowledgeBase(self.settings)
        self.llm = llm or get_llm(self.settings)
        self.sessions = sessions or SessionManager.from_settings(self.settings, self.llm)
        # 运维台的"此刻"数字：在线人数、正在生成的回答、最近的耗时
        self.live = live or LiveTracker()
        self.rewriter = QueryRewriter(self.settings, self.llm)
        self.departments = DepartmentDirectory.from_settings(self.settings)
        self.answerer = Answerer(self.settings, self.kb.retriever, self.llm, self.rewriter)
        # 访客走云端、登录用户走本地：两个后端各建一套 answerer/rewriter，
        # 请求进来时按身份选，模型侧完全不用关心调用方是谁。
        # 显式传入 llm（测试/自定义装配）时不再自动探测云端配置，避免意外联网。
        if guest_llm is not None:
            self.guest_llm: LLMClient | None = guest_llm
        elif llm is not None:
            self.guest_llm = None
        else:
            self.guest_llm = get_guest_llm(self.settings)
        self.guest_answerer: Answerer | None = None
        if self.guest_llm is not None:
            guest_rewriter = QueryRewriter(self.settings, self.guest_llm)
            self.guest_answerer = Answerer(
                self.settings, self.kb.retriever, self.guest_llm, guest_rewriter
            )
        # 现场演示时几十个人会点同一批问题：第一个算完，后面直接复用
        gen = self.settings.generation
        self.cache = (
            AnswerCache(max_entries=gen.cache_max_entries, ttl_seconds=gen.cache_ttl_seconds)
            if gen.cache_answers
            else None
        )
        # 排队估算：只用来告诉用户"前面还有几个人"，不参与调度
        self.queue = QueueGauge(capacity=gen.queue_capacity)
        # 索引一变，缓存里的答案就可能与知识库不一致：整体作废
        self.kb.on_sync_done(self._on_sync_done)

    # ---- 模型选择 ----
    def _pick(self, role: str | None) -> tuple[Answerer, str]:
        """按身份选后端：``guest`` 且有云端配置走云端，其余走主模型。

        返回 ``(answerer, audience)``；``audience`` 进缓存 key，避免访客的云端答案
        被登录用户复用（两边模型不同，答案措辞与耗时都不同）。
        """
        if role == "guest" and self.guest_answerer is not None:
            return self.guest_answerer, "guest"
        return self.answerer, "user"

    # ---- 同步问答 ----
    def chat(
        self,
        session_id: str,
        question: str,
        *,
        threshold: float | None = None,
        owner: str | None = None,
        role: str | None = None,
    ) -> ChatReply:
        """一问一答（阻塞）。``owner`` 非空时会话按用户隔离；``role=guest`` 走云端模型。"""
        started = time.perf_counter()
        answerer, audience = self._pick(role)
        key = self._session_key(session_id, owner)
        history = self.sessions.history_text(key)
        # 只有"没有上下文的第一问"才查缓存：多轮里的同一个问句答案可能不同
        cache_key = self._cache_key(question, threshold, history, audience=audience)
        if cache_key:
            cached = self.cache.get(cache_key) if self.cache else None
            if cached is not None:
                self.sessions.record(
                    key,
                    HistoryTurn(
                        question=question,
                        answer=str(cached.get("answer", "")),
                        rewritten_query=str(cached.get("rewritten_query", "")),
                        refused=bool(cached.get("refused", False)),
                    ),
                )
                logger.info("答案缓存命中：%r（%s）", question[:60], audience)
                return self._cached_reply(session_id, question, cached)

        ticket = self.queue.enter()
        if ticket.waiting:
            logger.info("排队中：前面还有 %d 个请求，预计 %.1fs", ticket.position, ticket.eta_seconds)
        self.live.begin(key)
        try:
            result = answerer.answer(question, history_text=history, threshold=threshold)
        except Exception as exc:  # noqa: BLE001 - 记一笔再抛给上层做异常映射
            self.live.record_error(type(exc).__name__, question[:200])
            raise
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            self.live.end(latency_ms=latency_ms)
            self.queue.leave(latency_ms)

        if cache_key:
            self._store(cache_key, self._payload_from_result(result))

        self.sessions.record(
            key,
            HistoryTurn(
                question=question,
                answer=result.answer,
                rewritten_query=result.rewritten_query,
                refused=result.refused,
            ),
        )
        self._log(key, result, latency_ms)

        return ChatReply(
            session_id=session_id,
            question=question,
            answer=result.answer,
            citations=result.citations,
            refused=result.refused,
            refusal_reason=result.refusal_reason,
            rewritten_query=result.rewritten_query,
            extra_queries=result.extra_queries,
            closest_docs=result.closest_docs,
            contacts=result.contacts,
            latency_ms=latency_ms,
            usage_prompt=result.usage.prompt_tokens,
            usage_completion=result.usage.completion_tokens,
        )

    # ---- 流式问答 ----
    def chat_stream(
        self,
        session_id: str,
        question: str,
        *,
        threshold: float | None = None,
        owner: str | None = None,
        role: str | None = None,
    ) -> Iterator[dict[str, object]]:
        """流式问答：原样转发 ``Answerer.stream`` 的事件，并在结束时记录会话与日志。"""
        started = time.perf_counter()
        answerer, audience = self._pick(role)
        key = self._session_key(session_id, owner)
        history = self.sessions.history_text(key)
        cache_key = self._cache_key(question, threshold, history, audience=audience)
        if cache_key:
            cached = self.cache.get(cache_key) if self.cache else None
            if cached is not None:
                logger.info("答案缓存命中（流式）：%r（%s）", question[:60], audience)
                self.sessions.record(
                    key,
                    HistoryTurn(
                        question=question,
                        answer=str(cached.get("answer", "")),
                        rewritten_query=str(cached.get("rewritten_query", "")),
                        refused=bool(cached.get("refused", False)),
                    ),
                )
                yield from self._cached_events(question, cached)
                return

        answer_text = ""
        refused = False
        refusal_reason: str | None = None
        rewritten = ""
        extra_queries: list[str] = []
        chunk_ids: list[str] = []
        contacts: list[dict[str, object]] = []
        support_rate: float | None = None
        final_event: dict[str, object] | None = None

        ticket = self.queue.enter()
        if ticket.waiting:
            # 先给一帧"我在排队"，前端能立刻显示位置而不是干等
            yield {"type": "queued", **ticket.to_dict()}

        self.live.begin(key)
        try:
            for event in answerer.stream(question, history_text=history, threshold=threshold):
                kind = event.get("type")
                if kind == "meta":
                    rewritten = str(event.get("rewritten_query", ""))
                    extra_queries = [str(item) for item in event.get("extra_queries") or []]
                    chunk_ids = [str(item) for item in event.get("retrieved_ids", [])]
                    if ticket.waiting:
                        event = {**event, "queue": ticket.to_dict()}
                elif kind in {"done", "retract"}:
                    final_event = event
                    answer_text = str(event.get("answer", ""))
                    refused = bool(event.get("refused", kind == "retract"))
                    refusal_reason = event.get("refusal_reason") if kind == "done" else event.get("reason")
                    contacts = list(event.get("contacts") or [])
                    claims = event.get("claims")
                    if isinstance(claims, dict):
                        value = claims.get("support_rate")
                        if isinstance(value, (int, float)):
                            support_rate = float(value)
                yield event
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            self.live.end(latency_ms=latency_ms)
            self.queue.leave(latency_ms)
            if answer_text:
                self.sessions.record(
                    key,
                    HistoryTurn(
                        question=question,
                        answer=answer_text,
                        rewritten_query=rewritten,
                        refused=refused,
                    ),
                )
                log_qa(
                    {
                        "session_id": key,
                        "question": question,
                        "rewritten_query": rewritten,
                        "retrieved_ids": chunk_ids,
                        "latency_ms": round(latency_ms, 1),
                        "refused": refused,
                        "refusal_reason": refusal_reason,
                        "departments": [str(item.get("id")) for item in contacts],
                        "claims_support": support_rate,
                        "stream": True,
                        "queue_position": ticket.position,
                    }
                )
                # 只缓存"真的答出来了"的完整帧：拒答也会变（知识库补上材料后），不缓存
                if cache_key and final_event is not None and final_event.get("type") == "done":
                    if not refused and refusal_reason != "llm_error":
                        self._store(
                            cache_key,
                            self._payload_from_event(
                                final_event, rewritten=rewritten, extra_queries=extra_queries
                            ),
                        )

    # ---- 辅助 ----
    @staticmethod
    def _session_key(session_id: str, owner: str | None) -> str:
        """会话按用户隔离。

        session_id 是浏览器自己生成的，可猜也可被抄走；在服务端拼上登录身份之后，
        同一个人刷新页面仍能续上上下文，换个人拿到同一个 id 也读不到别人的历史。
        """
        return f"{owner}::{session_id}" if owner else session_id

    # ---- 答案缓存 / 排队 ----
    def _cache_key(
        self,
        question: str,
        threshold: float | None,
        history: str,
        *,
        audience: str = "user",
    ) -> str | None:
        """只有"没有上下文的第一问"才查缓存：多轮里的同一句话答案可能不同。

        ``audience`` 区分"访客（云端模型）"与"登录用户（本地模型）"：
        两边后端不同，答案不能互相复用。
        """
        if self.cache is None or history:
            return None
        return f"{audience}|{self.cache.key(question, threshold)}"

    def _store(self, key: str, payload: dict[str, object]) -> None:
        if self.cache is not None:
            self.cache.set(key, payload)

    def _on_sync_done(self, report: object) -> None:
        """索引变了，旧答案就可能与知识库不一致——整体作废，宁慢勿错。"""
        if self.cache is None:
            return
        cleared = self.cache.clear()
        if cleared:
            logger.info(
                "知识库同步完成，清空答案缓存 %d 条（本次索引 %s 篇）",
                cleared,
                getattr(report, "indexed_docs", "?"),
            )

    @staticmethod
    def _citations(payload: dict[str, object]) -> list[Citation]:
        items = payload.get("citations") or []
        result: list[Citation] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                result.append(
                    Citation(
                        index=int(item.get("index", 0) or 0),
                        doc_id=str(item.get("doc_id", "")),
                        doc_name=str(item.get("doc_name", "")),
                        section_path=str(item.get("section_path", "")),
                        page=int(item.get("page", 0) or 0),
                        chunk_id=str(item.get("chunk_id", "")),
                        quote=str(item.get("quote", "")),
                        file_version=str(item.get("file_version", "")),
                        doc_type=str(item.get("doc_type", "")),
                    )
                )
            except (TypeError, ValueError):
                continue
        return result

    def _cached_reply(
        self, session_id: str, question: str, payload: dict[str, object]
    ) -> ChatReply:
        return ChatReply(
            session_id=session_id,
            question=question,
            answer=str(payload.get("answer", "")),
            citations=self._citations(payload),
            refused=bool(payload.get("refused", False)),
            refusal_reason=payload.get("refusal_reason"),  # type: ignore[arg-type]
            rewritten_query=str(payload.get("rewritten_query", "")),
            extra_queries=list(payload.get("extra_queries") or []),  # type: ignore[arg-type]
            closest_docs=list(payload.get("closest_docs") or []),  # type: ignore[arg-type]
            contacts=list(payload.get("contacts") or []),  # type: ignore[arg-type]
            latency_ms=0.0,
            usage_prompt=int(payload.get("usage_prompt", 0) or 0),
            usage_completion=int(payload.get("usage_completion", 0) or 0),
            cached=True,
        )

    def _cached_events(
        self, question: str, payload: dict[str, object]
    ) -> Iterator[dict[str, object]]:
        """把缓存的答案伪装成一串正常的 SSE 事件，前端无需区分。"""
        answer = str(payload.get("answer", ""))
        citations = [dict(item) for item in (payload.get("citations") or []) if isinstance(item, dict)]
        yield {
            "type": "meta",
            "question": question,
            "rewritten_query": str(payload.get("rewritten_query", "")),
            "extra_queries": list(payload.get("extra_queries") or []),
            "retrieval": {"cached": True},
            "retrieved_ids": [str(item.get("chunk_id")) for item in citations],
            "closest_docs": list(payload.get("closest_docs") or []),
            "cached": True,
        }
        yield {"type": "token", "text": answer}
        yield {
            "type": "done",
            "answer": answer,
            "refused": bool(payload.get("refused", False)),
            "refusal_reason": payload.get("refusal_reason"),
            "citations": citations,
            "contacts": list(payload.get("contacts") or []),
            "claims": {"support_rate": payload.get("claims_support")},
            "cached": True,
            "latency_ms": 0.0,
            "usage": {
                "prompt_tokens": int(payload.get("usage_prompt", 0) or 0),
                "completion_tokens": int(payload.get("usage_completion", 0) or 0),
            },
        }

    @staticmethod
    def _payload_from_result(result: AnswerResult) -> dict[str, object]:
        retrieval = result.diagnostics.get("retrieval") or {}
        claims = result.diagnostics.get("claims") or {}
        return {
            "answer": result.answer,
            "refused": result.refused,
            "refusal_reason": result.refusal_reason,
            "rewritten_query": result.rewritten_query,
            "extra_queries": list(result.extra_queries),
            "closest_docs": list(result.closest_docs),
            "contacts": list(result.contacts),
            "citations": [citation.to_dict() for citation in result.citations],
            "claims_support": claims.get("support_rate"),
            "usage_prompt": result.usage.prompt_tokens,
            "usage_completion": result.usage.completion_tokens,
        }

    @staticmethod
    def _payload_from_event(
        event: dict[str, object], *, rewritten: str, extra_queries: list[str]
    ) -> dict[str, object]:
        claims = event.get("claims") or {}
        usage = event.get("usage") or {}
        citations = [dict(item) for item in (event.get("citations") or []) if isinstance(item, dict)]
        support = claims.get("support_rate") if isinstance(claims, dict) else None
        return {
            "answer": str(event.get("answer", "")),
            "refused": bool(event.get("refused", False)),
            "refusal_reason": event.get("refusal_reason"),
            "rewritten_query": rewritten,
            "extra_queries": list(extra_queries),
            "closest_docs": list(event.get("closest_docs") or []),
            "contacts": list(event.get("contacts") or []),
            "citations": citations,
            "claims_support": support,
            "usage_prompt": int(usage.get("prompt_tokens", 0) or 0),  # type: ignore[union-attr]
            "usage_completion": int(usage.get("completion_tokens", 0) or 0),  # type: ignore[union-attr]
        }

    @staticmethod
    def _log(session_id: str, result: AnswerResult, latency_ms: float) -> None:
        retrieval = result.diagnostics.get("retrieval") or {}
        claims = result.diagnostics.get("claims") or {}
        log_qa(
            {
                "session_id": session_id,
                "question": result.question,
                "rewritten_query": result.rewritten_query,
                "extra_queries": result.extra_queries,
                "retrieved_ids": [citation.chunk_id for citation in result.citations],
                "latency_ms": round(latency_ms, 1),
                "refused": result.refused,
                "refusal_reason": result.refusal_reason,
                "departments": [str(item.get("id")) for item in result.contacts],
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "best_score": retrieval.get("best_score"),
                "claims_support": claims.get("support_rate"),
            }
        )

    def reset(self, session_id: str, *, owner: str | None = None) -> None:
        """清空某个会话的上下文。"""
        self.sessions.reset(self._session_key(session_id, owner))

    def close(self) -> None:
        """释放底层资源（会话存储、向量库）。"""
        store = self.sessions.store
        close = getattr(store, "close", None)
        if callable(close):
            close()
        self.kb.close()
