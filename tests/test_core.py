"""Unit tests for retrieval, confidence gating and the LangGraph workflow.

These run without a vector index, without model weights and without a Groq key.
"""
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver

from server.db.hybrid_search import BM25Index, HybridSearchEngine, tokenize_legal_text
from server.evaluation.metrics import (
    calculate_mrr,
    calculate_precision_at_k,
    calculate_recall_at_k,
)
from server.lc.graph import MAX_REWRITE_WORDS, build_legal_graph
from server.services.guardrails import LegalGuardrails
from server.services.self_query_service import detect_query_language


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


def test_emergency_detection():
    guard = LegalGuardrails()
    assert guard.detect_emergency("someone committed cyber fraud")["category"] == "Cyber Crime & Financial Fraud"


def _candidate(cross_encoder_score=None, **extra):
    """A retrieved candidate shaped exactly like HybridSearchEngine returns."""
    candidate = {
        "id": "qa_1",
        "content": "Section 138 of the Negotiable Instruments Act, 1881.",
        "metadata": {"id": "1"},
        "rrf_score": 0.031,
        "rerank_score": 0.91,
    }
    if cross_encoder_score is not None:
        candidate["cross_encoder_score"] = cross_encoder_score
    candidate.update(extra)
    return candidate


def test_confidence_gate_refuses_off_topic_query():
    guard = LegalGuardrails()
    confident, message = guard.assess_retrieval_confidence([_candidate(-6.42)])
    assert not confident
    assert message


def test_confidence_gate_passes_on_topic_query():
    guard = LegalGuardrails()
    confident, message = guard.assess_retrieval_confidence([_candidate(4.18)])
    assert confident
    assert message is None


def test_confidence_gate_ignores_the_fused_blend():
    # rerank_score is min-max rescaled per query, so it always looks confident.
    # Only the raw cross-encoder logit may decide.
    guard = LegalGuardrails()
    confident, _ = guard.assess_retrieval_confidence([_candidate(rerank_score=0.99)])
    assert not confident


def test_confidence_threshold_is_read_from_env(monkeypatch):
    monkeypatch.setenv("RERANK_CONFIDENCE_THRESHOLD", "5.0")
    guard = LegalGuardrails()
    confident, _ = guard.assess_retrieval_confidence([_candidate(4.18)])
    assert not confident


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


class _FakeSearch:
    def search(self, **kwargs):
        return [_candidate(4.18)]


class _FakeSelfQuery:
    def reformulate_and_extract(self, question):
        return {
            "reformulated_query": "Section 138 dishonoured cheque notice period",
            "detected_language": "English",
        }


class _FakeGroq:
    """Returns queued responses in order and records what it was asked."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_chat_completion(self, messages, temperature=None, max_tokens=None):
        self.calls.append(messages)
        return self.responses.pop(0) if self.responses else ""


class _FakeGuardrails:
    def __init__(self, confident):
        self._confident = confident if isinstance(confident, list) else [confident]

    def assess_retrieval_confidence(self, candidates):
        return self._confident.pop(0) if len(self._confident) > 1 else self._confident[0], None

    def attach_disclaimer(self, answer):
        return answer


def _initial_state():
    return {
        "question": "What is Section 138?",
        "search_query": "",
        "candidates": [],
        "reformulation": {},
        "confident": False,
        "rewrite_count": 0,
        "answer": "",
        "conversation_id": "test-thread",
        "timings": {},
        "mode": "low_confidence",
        "top_k": 5,
        "enable_rerank": True,
        "document_context": "",
        "document_name": "Uploaded document",
        "response_language": "Auto",
    }


def test_graph_confident_searches_once_with_the_reformulated_query():
    groq = _FakeGroq(["The relevant provision is Section 138."])
    guardrails = _FakeGuardrails(True)
    graph = build_legal_graph(_FakeSearch(), groq, _FakeSelfQuery(), guardrails, MemorySaver())
    with patch("server.lc.graph.KanoonRetriever.invoke") as invoke:
        invoke.return_value = []
        result = graph.invoke(_initial_state(), config={"configurable": {"thread_id": "t1"}})

    assert result["mode"] == "advanced_rag"
    assert result["rewrite_count"] == 0
    assert invoke.call_count == 1
    # One query, not the question concatenated with the reformulation.
    assert invoke.call_args_list[0].args[0] == "Section 138 dishonoured cheque notice period"


def test_graph_rewrite_searches_with_the_rewritten_query_alone():
    rewrite = "cheque dishonour Section 138 NI Act legal notice limitation"
    groq = _FakeGroq([rewrite, "The relevant provision is Section 138."])
    guardrails = _FakeGuardrails([False, True])
    graph = build_legal_graph(_FakeSearch(), groq, _FakeSelfQuery(), guardrails, MemorySaver())
    with patch("server.lc.graph.KanoonRetriever.invoke") as invoke:
        invoke.return_value = []
        result = graph.invoke(_initial_state(), config={"configurable": {"thread_id": "t2"}})

    assert result["rewrite_count"] == 1
    assert invoke.call_count == 2
    assert invoke.call_args_list[1].args[0] == rewrite
    assert result["search_query"] == rewrite


def test_graph_rewrite_falls_back_to_the_question_when_the_model_rambles():
    runaway = " ".join(["statute"] * (MAX_REWRITE_WORDS + 5))
    groq = _FakeGroq([runaway, "The relevant provision is Section 138."])
    guardrails = _FakeGuardrails([False, True])
    graph = build_legal_graph(_FakeSearch(), groq, _FakeSelfQuery(), guardrails, MemorySaver())
    with patch("server.lc.graph.KanoonRetriever.invoke") as invoke:
        invoke.return_value = []
        result = graph.invoke(_initial_state(), config={"configurable": {"thread_id": "t3"}})

    assert invoke.call_args_list[1].args[0] == "What is Section 138?"
