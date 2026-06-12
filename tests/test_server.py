"""Tests for liverag.server — auth, validation, limits, XSS safety, streaming.

create_app() reads env at call time and _get_rag() caches a module-global
LiveRAG, so every test gets a fresh LIVERAG_STORAGE_DIR and a reset _rag.
"""
import json

import pytest
from fastapi.testclient import TestClient

import liverag.server as server_mod

_DOC = (
    "NexCore is a cloud analytics company founded in 2019 in Berlin. "
    "NexCore builds the Pulse engine for real-time dashboards."
)


@pytest.fixture(autouse=True)
def server_env(tmp_path, monkeypatch):
    """Isolate server state: per-test storage dir + module-global _rag reset."""
    monkeypatch.setenv("LIVERAG_STORAGE_DIR", str(tmp_path / "server_data"))
    server_mod._rag = None
    yield
    server_mod._rag = None


def _client():
    return TestClient(server_mod.create_app())


# ─── AUTH ────────────────────────────────────────────────────────────────────


def test_auth_required_when_key_set(monkeypatch):
    monkeypatch.setenv("LIVERAG_API_KEY", "sekret-key")
    client = _client()

    assert client.get("/status").status_code == 401
    assert client.post("/query", json={"query": "hi"}).status_code == 401
    assert client.get(
        "/status", headers={"X-API-Key": "sekret-key"}
    ).status_code == 200
    assert client.get(
        "/status", headers={"Authorization": "Bearer sekret-key"}
    ).status_code == 200
    assert client.get(
        "/status", headers={"X-API-Key": "wrong-key"}
    ).status_code == 401


def test_healthz_needs_no_auth(monkeypatch):
    monkeypatch.setenv("LIVERAG_API_KEY", "sekret-key")
    client = _client()
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_open_access_without_key():
    client = _client()  # env guard removed LIVERAG_API_KEY
    assert client.get("/status").status_code == 200
    assert client.get("/healthz").status_code == 200


# ─── VALIDATION ──────────────────────────────────────────────────────────────


def test_query_validation_rejects_empty():
    client = _client()
    assert client.post("/query", json={"query": ""}).status_code == 422
    assert client.post("/query", json={}).status_code == 422
    # Whitespace passes pydantic min_length but is rejected by the handler.
    assert client.post("/query", json={"query": "   "}).status_code == 400


def test_ingest_validation_rejects_empty():
    client = _client()
    assert client.post("/ingest", json={"text": ""}).status_code == 422
    assert client.post("/ingest", json={"text": "   "}).status_code == 400


# ─── SIZE CAP ────────────────────────────────────────────────────────────────


def test_ingest_size_cap_returns_413(monkeypatch):
    # _MAX_INGEST_BYTES is a module constant read at import time — patch the
    # module attribute the endpoint closure actually reads.
    monkeypatch.setattr(server_mod, "_MAX_INGEST_BYTES", 64)
    client = _client()

    resp = client.post("/ingest", json={"text": "A" * 200})
    assert resp.status_code == 413
    assert "max ingest size" in resp.json()["error"]

    # Documents under the cap still ingest fine.
    resp = client.post("/ingest", json={"text": "Short doc about NexCore."})
    assert resp.status_code == 200


# ─── QUERY / INGEST ROUNDTRIP + XSS ──────────────────────────────────────────


def test_ingest_and_query_roundtrip():
    client = _client()
    resp = client.post("/ingest", json={"text": _DOC, "doc_id": "doc-nexcore"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_id"] == "doc-nexcore"
    assert body["chunks_created"] >= 1
    assert "NexCore" in body["entities_found"]

    resp = client.post("/query", json={"query": "When was NexCore founded?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "2019" in body["answer"]
    assert body["tier"] in {"instant", "standard", "deep", "cached"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["sources"], list)
    assert body["trust"] is not None


def test_xss_payload_stays_inert():
    client = _client()
    payload = "<script>alert(1)</script>"
    resp = client.post("/ingest", json={
        "text": f"{payload} NexCore is a cloud analytics company founded in 2019.",
        "doc_id": "doc-xss",
    })
    assert resp.status_code == 200

    resp = client.post("/query", json={"query": "Tell me about the NexCore company"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()  # JSON structure intact despite the script payload
    assert isinstance(body["answer"], str)

    # The built-in UI escapes everything it renders via the esc() helper.
    home = client.get("/")
    assert home.status_code == 200
    assert "const esc=" in home.text
    assert "esc(" in home.text


# ─── STREAMING ───────────────────────────────────────────────────────────────


def test_stream_returns_event_stream_with_done():
    client = _client()
    client.post("/ingest", json={"text": _DOC, "doc_id": "doc-nexcore"})

    resp = client.post("/query", json={"query": "What does NexCore build?",
                                       "stream": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = [
        json.loads(line[len("data: "):])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [e["event"] for e in events]
    assert "done" in kinds
    assert "token" in kinds
    done = next(e for e in events if e["event"] == "done")
    assert {"latency_ms", "confidence", "tier", "sources"} <= set(done)
