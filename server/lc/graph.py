import time
from typing import Any, List, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from server.lc.prompts import (
    build_context_block,
    build_language_directive,
    legal_chat_prompt,
)
from server.lc.retriever import KanoonRetriever


class LegalGraphState(TypedDict):
    """State carried through Kanoon's retrieval, grading, rewrite, and generation nodes."""

    question: str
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
    thinking_mode: bool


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
        reformulation = self_query_service.reformulate_and_extract(state["question"])
        search_query = f"{state['question']} {reformulation['reformulated_query']}"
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
            }
            for document in state["candidates"]
        ]
        result = guardrails.assess_retrieval_confidence(candidate_dicts)
        confident = result[0] if isinstance(result, tuple) else bool(result)
        return {
            "confident": confident,
            "mode": "advanced_rag" if confident else "low_confidence",
        }

    def rewrite(state: LegalGraphState) -> dict:
        return {
            "question": "Rephrase for Indian legal statute search: " + state["question"],
            "rewrite_count": state.get("rewrite_count", 0) + 1,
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
                state.get("response_language") if state.get("response_language") in {"English", "Hindi"} else state["reformulation"].get("detected_language", "English")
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