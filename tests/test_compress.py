"""GzipOnceMiddleware：一次性响应压缩，流式响应必须原样放行。"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from rag_assistant.api.compress import MIN_SIZE, GzipOnceMiddleware


def _app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(GzipOnceMiddleware)

    @app.get("/big")
    def big() -> JSONResponse:
        return JSONResponse({"text": "制度" * (MIN_SIZE // 2 + 100)})

    @app.get("/small")
    def small() -> JSONResponse:
        return JSONResponse({"ok": True})

    @app.get("/stream")
    def stream() -> StreamingResponse:
        def gen():
            for i in range(3):
                yield f"data: chunk-{i}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def test_large_json_is_gzipped_when_client_accepts() -> None:
    client = TestClient(_app())
    response = client.get("/big", headers={"Accept-Encoding": "gzip"})
    assert response.status_code == 200
    assert response.headers.get("content-encoding") == "gzip"
    assert "accept-encoding" in response.headers.get("vary", "").lower()
    # httpx 会自动解压，这里只能验证"带着 gzip 头且内容完整"
    assert "制度" in response.json()["text"]


def test_no_gzip_when_client_does_not_accept() -> None:
    client = TestClient(_app())
    response = client.get("/big", headers={"Accept-Encoding": "identity"})
    assert response.headers.get("content-encoding") is None
    assert "制度" in response.json()["text"]


def test_small_body_is_left_alone() -> None:
    client = TestClient(_app())
    response = client.get("/small", headers={"Accept-Encoding": "gzip"})
    assert response.headers.get("content-encoding") is None
    assert response.json() == {"ok": True}


def test_streaming_response_is_not_compressed() -> None:
    client = TestClient(_app())
    response = client.get("/stream", headers={"Accept-Encoding": "gzip"})
    assert response.status_code == 200
    assert response.headers.get("content-encoding") is None
    assert response.text.count("data: chunk-") == 3
