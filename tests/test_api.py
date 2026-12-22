"""API tests. These import the app but never start it, so no models are loaded."""
from fastapi.testclient import TestClient

from server.main import app


class _FakeGuardrails:
    def detect_emergency(self, query):
        return None


class _FakeRag:
    guardrails = _FakeGuardrails()


class _FakeGraph:
    def invoke(self, state, config):
        assert state["document_context"] == "Notice under Section 138."
        assert "thinking_mode" not in state
        return {
            **state,
            "answer": "Section 138 applies.",
            "confident": True,
            "mode": "advanced_rag",
            "reformulation": {
                "detected_language": "Hinglish",
                "reformulated_query": "Section 138 cheque dishonour",
            },
        }


def test_web_ui_and_chat_payload():
    client = TestClient(app)
    ui = client.get("/")
    assert ui.status_code == 200
    assert "KANOON" in ui.text
    # The Deep Search / Thinking switches are gone; retrieval depth is config.
    assert "Deep Search" not in ui.text
    assert "id=\"thinking\"" not in ui.text

    info = client.get("/api/info")
    assert info.status_code == 200
    assert "service" in info.json()

    app.state.rag_service = _FakeRag()
    app.state.legal_graph = _FakeGraph()
    response = client.post(
        "/api/chat",
        json={
            "query": "cheque bounce hone par kya case banta hai?",
            "document_context": "Notice under Section 138.",
            "document_name": "notice.txt",
        },
    )
    assert response.status_code == 200
    assert response.json()["reformulated_query"] == "Section 138 cheque dishonour"
    assert response.json()["mode"] == "advanced_rag"


def test_removed_endpoints_are_gone():
    client = TestClient(app)
    assert client.post("/api/chat/stream", json={"query": "x"}).status_code in (404, 405)
    assert client.post("/api/documents/upload").status_code in (404, 405)


def test_health_reports_the_index_that_exists():
    # No lifespan in this test, so nothing is indexed: health must say so
    # rather than echoing the ENABLE_BM25 / ENABLE_RERANKER env flags.
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["hybrid_search_enabled"] is False
    assert body["vector_database_count"] == 0
    assert body["status"] == "degraded"


def test_document_context_upload():
    client = TestClient(app)
    response = client.post(
        "/api/upload",
        files={"file": ("notice.txt", b"Section 138 notice text.", "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["filename"] == "notice.txt"
    assert response.json()["extracted_text"] == "Section 138 notice text."
