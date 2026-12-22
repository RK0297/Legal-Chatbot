import time
from typing import Any, List, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from server.lc.prompts import (
    build_context_block,
    build_language_directive,
    build_rewrite_prompt,
    legal_chat_prompt,
)
from server.lc.retriever import KanoonRetriever

# A rewrite that runs longer than this is treated as a failed rewrite.
MAX_REWRITE_WORDS = 30


class LegalGraphState(TypedDict):
    """State carried through Kanoon's retrieval, grading, rewrite, and generation nodes."""

    question: str
    search_query: str
    candidates: List[Document]
    reformulation: dict
    confident: bool
    rewrite_count: int
    answer: str
    conversation_id: str
    timings: dict
    mode: str
    top_k: int
    enable_rerank: bool
    document_context: str
    document_name: str
    response_language: str


def build_legal_graph(
    hybrid_search: Any,
    groq_service: Any,
    self_query_service: Any,
    guardrails: Any,
    checkpointer: Any,
) -> Any:
    """Build and compile Kanoon's LangGraph legal workflow."""

    def retrieve(state: LegalGraphState) -> dict:
        started = time.perf_counter()
        # Reformulate once per question; a retry reuses the first reformulation
        # instead of spending a second LLM call on the same text.
        reformulation = state.get("reformulation") or self_query_service.reformulate_and_extract(
            state["question"]
        )
        # Search with one query, never a concatenation of two. A rewrite from the
        # rewrite node wins, otherwise the reformulated query, otherwise the
        # user's own words.
        search_query = (
            state.get("search_query")
            or reformulation.get("reformulated_query")
            or state["question"]
        )
        candidates = KanoonRetriever(
            hybrid_search=hybrid_search,
            top_k=state.get("top_k", 5),
            enable_rerank=state.get("enable_rerank", True),
        ).invoke(search_query)
        timings = dict(state.get("timings", {}))
        timings["retrieve_ms"] = (time.perf_counter() - started) * 1000
        return {
            "candidates": candidates,
            "reformulation": reformulation,
            "search_query": search_query,
            "timings": timings,
        }

    def grade(state: LegalGraphState) -> dict:
        candidate_dicts = [
            {
                "id": document.metadata.get("id"),
                "content": document.page_content,
                "metadata": document.metadata,
                "rrf_score": document.metadata.get("rrf_score"),
                "rerank_score": document.metadata.get("rerank_score"),
                "cross_encoder_score": document.metadata.get("cross_encoder_score"),
            }
            for document in state["candidates"]
        ]
        confident, _message = guardrails.assess_retrieval_confidence(candidate_dicts)
        return {
            "confident": confident,
            "mode": "advanced_rag" if confident else "low_confidence",
        }

    def rewrite(state: LegalGraphState) -> dict:
        """Ask the model for a different statute-focused search query."""
        retrieved_titles = [
            str(document.metadata.get("title") or document.page_content[:120])
            for document in state.get("candidates", [])[:3]
        ]
        rewritten = groq_service.generate_chat_completion(
            messages=build_rewrite_prompt(state["question"], retrieved_titles),
            temperature=0.0,
            max_tokens=120,
        )
        rewritten = (rewritten or "").strip().strip('"').strip()
        if not rewritten or len(rewritten.split()) > MAX_REWRITE_WORDS:
            # A failed or runaway rewrite must not poison the search: fall back to
            # the user's own words rather than the previous query.
            rewritten = state["question"]
        timings = dict(state.get("timings", {}))
        timings["rewrite_ms"] = 0.0
        return {
            "search_query": rewritten,
            "rewrite_count": state.get("rewrite_count", 0) + 1,
            "timings": timings,
        }

    def generate(state: LegalGraphState) -> dict:
        candidates = state["candidates"] if state["confident"] else []
        messages = legal_chat_prompt.format_messages(
            context_block=build_context_block(
                candidates,
                document_context=state.get("document_context", ""),
                document_name=state.get("document_name", "Uploaded document"),
            ),
            language_directive=build_language_directive(
                state.get("response_language")
                if state.get("response_language") in {"English", "Hindi"}
                else state["reformulation"].get("detected_language", "English")
            ),
            history=[],
            question=state["question"],
        )
        answer = groq_service.generate_chat_completion(
            messages=[
                {
                    "role": {"human": "user", "ai": "assistant"}.get(
                        message.type, message.type
                    ),
                    "content": message.content,
                }
                for message in messages
            ]
        )
        if not state["confident"]:
            answer = "No matching precedent was found in the indexed corpus.\n\n" + answer
        timings = dict(state.get("timings", {}))
        timings["total_ms"] = sum(timings.values())
        return {
            "answer": guardrails.attach_disclaimer(answer),
            "timings": timings,
        }

    def route_after_grade(state: LegalGraphState) -> str:
        if not state["confident"] and state.get("rewrite_count", 0) < 1:
            return "rewrite"
        return "generate"

    graph = StateGraph(LegalGraphState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route_after_grade)
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=checkpointer)
