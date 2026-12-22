import logging
from typing import Dict, List, Optional

from server.db.vector_store import VectorStore
from server.db.hybrid_search import HybridSearchEngine
from server.services.groq_service import GroqService
from server.services.self_query_service import SelfQueryService
from server.services.guardrails import LegalGuardrails

logger = logging.getLogger(__name__)


class RAGService:
    """Retrieval half of Kanoon: self-query reformulation plus hybrid search.

    Answer generation, confidence gating, the rewrite loop and source formatting
    live in the LangGraph workflow (server/lc/graph.py). This class exists so
    there is exactly one pipeline, and so retrieval can be exercised on its own
    by the evaluator and by the search endpoint.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        groq_service: GroqService,
        hybrid_search_engine: Optional[HybridSearchEngine] = None,
        self_query_service: Optional[SelfQueryService] = None,
    ):
        self.vector_store = vector_store
        self.groq_service = groq_service
        self.hybrid_search = hybrid_search_engine or HybridSearchEngine(vector_store=vector_store)
        self.self_query = self_query_service or SelfQueryService(groq_service=groq_service)
        self.guardrails = LegalGuardrails()

        logger.info(
            "RAGService initialized with model '%s' and hybrid search %s.",
            groq_service.model,
            "enabled" if self.hybrid_search else "disabled",
        )

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        enable_rerank: bool = True,
    ) -> Dict:
        """Execute Self-Querying followed by Multi-Stage Hybrid Retrieval."""
        sq_result = self.self_query.reformulate_and_extract(query)
        search_query = sq_result.get("reformulated_query") or query
        if sq_result.get("category"):
            logger.info("Self-query category retained for observability: %s", sq_result["category"])

        candidates = self.hybrid_search.search(
            query=search_query,
            top_k=top_k,
            enable_rerank=enable_rerank,
            filter_dict=None,
        )

        return {
            "search_query": search_query,
            "keywords": sq_result.get("keywords", []),
            "detected_language": sq_result.get("detected_language", "English"),
            "candidates": candidates,
        }

    def get_attached_document(self, document_id: str) -> Optional[Dict]:
        """Retrieve chunks and metadata for an attached document from the vector store."""
        if not document_id:
            return None
        try:
            res = self.vector_store.collection.get(where={"id": document_id})
            if res and res.get("documents") and len(res["documents"]) > 0:
                docs = res["documents"]
                metas = res.get("metadatas", [])
                title = metas[0].get("title", "Attached Document") if metas else "Attached Document"
                doc_type = metas[0].get("doc_type", "Document") if metas else "PDF"
                combined_text = "\n\n".join(docs)
                return {
                    "document_id": document_id,
                    "title": title,
                    "doc_type": doc_type,
                    "content": combined_text,
                    "chunk_count": len(docs),
                }
        except Exception as e:
            logger.warning("Failed to fetch attached document context for %s: %s", document_id, e)
        return None
