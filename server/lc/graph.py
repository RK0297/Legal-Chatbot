import time
from typing import Any, List, NotRequired, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from server.lc.prompts import (
    build_context_block,
    build_language_directive,
    legal_chat_prompt,
)
from server.lc.retriever import KanoonRetriever


class LegalGraphState(TypedDict):
    """State carried through Kanoon's agentic retrieval and generation graph."""

    question: str
    candidates: List[Document]
    reformulation: dict
    confident: bool
    rewrite_count: int
    answer: str
    conversation_id: str
    timings: dict
    mode: str
    top_k: NotRequired[int]
    enable_rerank: NotRequired[bool]


def build_legal_graph(
    hybrid_search: Any,
    groq_service: Any,
    self_query_service: Any,
    guardrails: Any,
    checkpointer: Any,
) -> Any:
    """Builds the compiled Kanoon retrieval-grade-rewrite-generation graph."""

    def retrieve(state: LegalGraphState) -> dict:
        started = time.perf_counter()
        reformulation = self_query_service.reformulate_and_extract(state["question"])
        query = reformulation["reformulated_query"]
        retriever = KanoonRetriever(
            hybrid_search=hybrid_search,
            top_k=state.get("top_k", 5),
            enable_rerank=state.get("enable_rerank", True),
        )
        candidates = retriever.invoke(query)
        timings = dict(state.get("timings", {}))
        timings["retrieve_ms"] = (time.perf_counter() - started) * 1000
        return {"candidates": candidates, "reformulation": reformulation, "timings": timings}

    def grade(state: LegalGraphState) -> dict:
        candidates = [
            {
                "id": candidate.metadata.get("id"),
                "content": candidate.page_content,
                "metadata": candidate.metadata,
                **{
                    key: candidate.metadata.get(key)
                    for key in ("rrf_score", "rerank_score")
                },
            }
            for candidate in state["candidates"]
        ]
        confidence_result = guardrails.assess_retrieval_confidence(candidates)
        confident = (
            confidence_result[0]
            if isinstance(confidence_result, tuple)
            else bool(confidence_result)
        )
        return {"confident": confident}

    def rewrite(state: LegalGraphState) -> dict:
        return {
            "question": "Rephrase for Indian legal statute search: " + state["question"],
            "rewrite_count": state.get("rewrite_count", 0) + 1,
        }

    def generate(state: LegalGraphState) -> dict:
        context = build_context_block(state["candidates"])
        language = build_language_directive(
            state["reformulation"].get("detected_language", "English")
        )
        messages = legal_chat_prompt.format_messages(
            context_block=context,
            language_directive=language,
            history=[],
            question=state["question"],
        )
        answer = groq_service.generate_chat_completion(
            messages=[
                {"role": message.type, "content": message.content}
                for message in messages
            ]
        )
        return {
            "answer": guardrails.attach_disclaimer(answer),
            "mode": "advanced_rag" if state["confident"] else "low_confidence",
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
