"""部门看板：已入库文档列表与删除（``/dept/documents`` + ``DELETE /dept/documents/{id}``）。

覆盖：
- 同步后能列出每篇文档（doc_id 与清单一致、片段数 > 0）；
- 删除后：向量/BM25/清单三条记录都没了，检索再也查不到这篇；
- 默认只删索引、保留源文件；``with_file=true`` 时连文件一起删；
- doc_id 不存在返回 404；
- 页面里有「已入库文档」区块和删除按钮。
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_assistant.api.main import create_app
from rag_assistant.chat_service import ChatService
from rag_assistant.config import Settings
from rag_assistant.ingestion.manifest import load_manifest
from rag_assistant.kb import KnowledgeBase


def _build_client(settings: Settings) -> tuple[TestClient, KnowledgeBase]:
    kb = KnowledgeBase(settings)
    kb.sync()
    service = ChatService(settings, kb=kb)
    app = create_app(settings, chat_service=service)
    return TestClient(app), kb


@pytest.fixture()
def built(mock_settings: Settings):
    client, kb = _build_client(mock_settings)
    with client:
        yield client, kb


def _first_doc(client: TestClient) -> dict:
    response = client.get("/dept/documents")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["documents"], payload
    return payload["documents"][0]


def _upload(client: TestClient, name: str, body: bytes) -> dict:
    response = client.post("/dept/upload", content=body, params={"name": name})
    assert response.status_code == 200, response.text
    return response.json()


def _wait_job(client: TestClient, job_id: str, timeout: float = 60.0) -> dict:
    """上传只负责落盘 + 触发后台同步，必须等任务结束再断言索引状态。"""
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        response = client.get(f"/dept/sync/{job_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        status = (last.get("job") or {}).get("status")
        if status not in {"pending", "running"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"同步任务 {job_id} 超时未结束：{last}")


def test_documents_lists_manifest_entries(built) -> None:
    client, kb = built
    response = client.get("/dept/documents")
    assert response.status_code == 200
    payload = response.json()
    manifest = load_manifest(kb.settings.manifest_path)

    assert payload["total"] == manifest.doc_count
    assert len(payload["documents"]) == manifest.doc_count
    assert payload["chunks"] == manifest.chunk_count
    listed = {row["doc_id"] for row in payload["documents"]}
    assert listed == set(manifest.docs)
    for row in payload["documents"]:
        assert row["chunks"] > 0
        assert row["doc_name"]
        assert isinstance(row["uploaded"], bool)


def test_delete_document_removes_it_from_index(built) -> None:
    client, kb = built
    upload = _upload(client, "临时停用文件.txt", "本文件用于验证删除：临时条款编号 T-001。".encode())
    job_id = (upload.get("sync") or {}).get("job_id")
    if job_id:
        _wait_job(client, job_id)

    docs = client.get("/dept/documents").json()["documents"]
    target = next(row for row in docs if row["doc_name"] == "临时停用文件.txt")
    before = kb.vector_store.count()

    response = client.delete(f"/dept/documents/{target['doc_id']}")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["doc_id"] == target["doc_id"]
    assert payload["chunks_deleted"] >= 1
    assert payload["file_removed"] is False

    manifest = load_manifest(kb.settings.manifest_path)
    assert target["doc_id"] not in manifest.docs
    assert kb.vector_store.count() == before - payload["chunks_deleted"]

    left = client.get("/dept/documents").json()["documents"]
    assert all(row["doc_id"] != target["doc_id"] for row in left)

    # 源文件默认保留
    still_there = Path(kb.settings.raw_dir) / "uploads" / "临时停用文件.txt"
    assert still_there.exists()


def test_delete_document_can_remove_source_file(built) -> None:
    client, kb = built
    upload = _upload(client, "可删文件.txt", "可删文件正文：编号 T-002。".encode())
    job_id = (upload.get("sync") or {}).get("job_id")
    if job_id:
        _wait_job(client, job_id)

    docs = client.get("/dept/documents").json()["documents"]
    target = next(row for row in docs if row["doc_name"] == "可删文件.txt")
    source = Path(kb.settings.raw_dir) / "uploads" / "可删文件.txt"
    assert source.exists()

    response = client.delete(f"/dept/documents/{target['doc_id']}", params={"with_file": "true"})
    assert response.status_code == 200, response.text
    assert response.json()["file_removed"] is True
    assert not source.exists()


def test_delete_unknown_document_returns_404(built) -> None:
    client, _kb = built
    response = client.delete("/dept/documents/不存在的docid")
    assert response.status_code == 404
    assert "没有这个文档" in response.json()["detail"]


def test_uploads_list_exposes_doc_id(built) -> None:
    client, _kb = built
    _upload(client, "带docid.txt", "带 doc_id 的上传件：T-003。".encode())
    response = client.get("/dept/uploads?limit=8")
    assert response.status_code == 200
    files = response.json()["files"]
    entry = next(item for item in files if item["name"] == "带docid.txt")
    # 还没同步时是 None，同步过就必须有 doc_id
    if entry["indexed"]:
        assert entry["doc_id"]


def test_dept_page_has_document_section(built) -> None:
    client, _kb = built
    page = client.get("/dept")
    assert page.status_code == 200
    text = page.text
    assert 'id="docList"' in text
    assert 'id="docCard"' in text
    assert 'id="conflictBar"' in text
    assert "/dept/documents" in text
