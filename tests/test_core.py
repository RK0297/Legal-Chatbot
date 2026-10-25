from server.db.hybrid_search import BM25Index, HybridSearchEngine, tokenize_legal_text
from server.evaluation.metrics import (
    calculate_mrr,
    calculate_precision_at_k,
    calculate_recall_at_k,
)
from server.services.guardrails import LegalGuardrails
from server.services.self_query_service import detect_query_language
from server.lc.graph import build_legal_graph
from langgraph.checkpoint.memory import MemorySaver
from unittest.mock import Mock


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


def _graph_fakes(confidence):
    hybrid = HybridSearchEngine.__new__(HybridSearchEngine)
    hybrid.search = Mock()
    hybrid.search.return_value = [{
        "id": "a",
        "content": "Section 138 legal text",
        "metadata": {"title": "Section 138"},
        "rerank_score": 1.0,
    }]
    self_query = Mock()
    self_query.reformulate_and_extract.return_value = {
        "reformulated_query": "Section 138",
        "detected_language": "English",
    }
    guardrails = Mock()
    guardrails.assess_retrieval_confidence.side_effect = confidence
    guardrails.attach_disclaimer.side_effect = lambda answer: answer
    groq = Mock()
    groq.generate_chat_completion.return_value = "answer"
    return build_legal_graph(hybrid, groq, self_query, guardrails, MemorySaver())


def test_graph_confident():
    graph = _graph_fakes([True])
    result = graph.invoke({
        "question": "What is Section 138?",
        "candidates": [],
        "reformulation": {},
        "confident": False,
        "rewrite_count": 0,
        "answer": "",
        "conversation_id": "confident",
        "timings": {},
        "mode": "low_confidence",
    }, config={"configurable": {"thread_id": "confident"}})
    assert result["mode"] == "advanced_rag"
    assert result["rewrite_count"] == 0


def test_graph_rewrite():
    graph = _graph_fakes([False, True])
    result = graph.invoke({
        "question": "What is Section 138?",
        "candidates": [],
        "reformulation": {},
        "confident": False,
        "rewrite_count": 0,
        "answer": "",
        "conversation_id": "rewrite",
        "timings": {},
        "mode": "low_confidence",
    }, config={"configurable": {"thread_id": "rewrite"}})
    assert result["rewrite_count"] == 1
