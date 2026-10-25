from server.db.hybrid_search import BM25Index, HybridSearchEngine, tokenize_legal_text
from server.evaluation.metrics import (
    calculate_mrr,
    calculate_precision_at_k,
    calculate_recall_at_k,
)
from server.services.guardrails import LegalGuardrails
from server.services.self_query_service import detect_query_language
from langgraph.checkpoint.memory import MemorySaver
from server.lc.graph import build_legal_graph
from unittest.mock import patch
from fastapi.testclient import TestClient

from server.main import app


def test_metrics():
    assert calculate_recall_at_k(["a", "b"], ["b"], 1) == 0.0
    assert calculate_precision_at_k(["a", "b"], ["b"], 2) == 0.5
    assert calculate_mrr([["x", "b"], ["a"]], [["b"], ["b"]]) == 0.25


def test_rrf():
    engine = HybridSearchEngine.__new__(HybridSearchEngine)
    engine.rrf_k = 60
    result = engine.reciprocal_rank_fusion(
        [{"id": "a"}, {"id": "b"}], [{"id": "b"}, {"id": "c"}], limit=3
    )
    assert [x["id"] for x in result] == ["b", "a", "c"]


def test_bm25_tokenizer():
    assert tokenize_legal_text("Section 138-A, NI_Act") == ["section", "138-a", "ni_act"]


def test_language_detection():
    assert detect_query_language("यह कानून क्या है") == "Hindi"
    assert detect_query_language("kya meri zameen par kabza hai") == "Hinglish"
    assert detect_query_language("What is a plaint?") == "English"


def test_guardrails():
    guard = LegalGuardrails()
    assert guard.detect_emergency("someone committed cyber fraud")["category"] == "Cyber Crime & Financial Fraud"
    confident, _ = guard.assess_retrieval_confidence([{"rerank_score": 1.0}])
    assert confident
    confident, message = guard.assess_retrieval_confidence([{"rerank_score": -3.0}])
    assert not confident
    assert message


def test_bm25_json_round_trip(tmp_path):
    path = tmp_path / "bm25_store.pkl"
    index = BM25Index(path)
    index.build_index([
        {"id": "a", "content": "Section 138", "metadata": {"x": "y"}},
        {"id": "b", "content": "Other statute", "metadata": {}},
    ])
    assert (tmp_path / "bm25_store.json").exists()
    loaded = BM25Index(path)
    assert loaded.corpus_ids == ["a", "b"]
    assert loaded.bm25 is not None


def _graph_fakes():
    class FakeSearch:
        def search(self, **kwargs):
            return [{
                "id": "doc-1",
                "content": "Section 138 applies to dishonoured cheques.",
                "metadata": {"instruction": "Cheque law", "response": "Section 138"},
                "rerank_score": 1.0,
            }]

    class FakeSelfQuery:
        def reformulate_and_extract(self, question):
            return {
                "reformulated_query": question,
                "detected_language": "English",
            }

    class FakeGroq:
        def generate_chat_completion(self, messages):
            return "The relevant provision is Section 138."

    class FakeGuardrails:
        def assess_retrieval_confidence(self, candidates):
            return True

        def attach_disclaimer(self, answer):
            return answer

    return FakeSearch(), FakeSelfQuery(), FakeGroq(), FakeGuardrails()


def test_graph_confident():
    search, self_query, groq, guardrails = _graph_fakes()
    with patch("server.lc.graph.KanoonRetriever.invoke") as invoke:
        invoke.return_value = []
        graph = build_legal_graph(
            search, groq, self_query, guardrails, MemorySaver()
        )
        result = graph.invoke(
            {
                "question": "What is Section 138?",
                "candidates": [],
                "reformulation": {},
                "confident": False,
                "rewrite_count": 0,
                "answer": "",
                "conversation_id": "test-confident",
                "timings": {},
                "mode": "low_confidence",
                "top_k": 5,
                "enable_rerank": True,
            },
            config={"configurable": {"thread_id": "test-confident"}},
        )
    assert result["mode"] == "advanced_rag"
    assert result["rewrite_count"] == 0


def test_graph_rewrite():
    search, self_query, groq, guardrails = _graph_fakes()
    confidence = iter([False, True])
    guardrails.assess_retrieval_confidence = lambda candidates: next(confidence)
    with patch("server.lc.graph.KanoonRetriever.invoke") as invoke:
        invoke.return_value = []
        graph = build_legal_graph(
            search, groq, self_query, guardrails, MemorySaver()
        )
        result = graph.invoke(
            {
                "question": "What is Section 138?",
                "candidates": [],
                "reformulation": {},
                "confident": False,
                "rewrite_count": 0,
                "answer": "",
                "conversation_id": "test-rewrite",
                "timings": {},
                "mode": "low_confidence",
                "top_k": 5,
                "enable_rerank": True,
            },
            config={"configurable": {"thread_id": "test-rewrite"}},
        )
    assert result["rewrite_count"] == 1


def test_web_ui_and_agentic_payload():
    client = TestClient(app)
    ui = client.get("/")
    assert ui.status_code == 200
    assert "KANOON" in ui.text
    assert "Cross-Encoder Rerank" not in ui.text
    info = client.get("/api/info")
    assert info.status_code == 200
    assert "service" in info.json()

    class FakeGuardrails:
        def detect_emergency(self, query):
            return None

    class FakeRag:
        guardrails = FakeGuardrails()

    class FakeGraph:
        def invoke(self, state, config):
            assert state["document_context"] == "Notice under Section 138."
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

    app.state.rag_service = FakeRag()
    app.state.legal_graph = FakeGraph()
    response = client.post(
        "/api/chat/agentic",
        json={
            "query": "cheque bounce hone par kya case banta hai?",
            "document_context": "Notice under Section 138.",
            "document_name": "notice.txt",
        },
    )
    assert response.status_code == 200
    assert response.json()["reformulated_query"] == "Section 138 cheque dishonour"


def test_document_context_upload():
    client = TestClient(app)
    response = client.post(
        "/api/upload",
        files={"file": ("notice.txt", b"Section 138 notice text.", "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["filename"] == "notice.txt"
    assert response.json()["extracted_text"] == "Section 138 notice text."
