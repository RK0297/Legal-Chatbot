from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from server.db.hybrid_search import HybridSearchEngine


class KanoonRetriever(BaseRetriever):
    """Expose Kanoon's hybrid search engine through the LangChain retriever interface."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    hybrid_search: HybridSearchEngine
    top_k: int = 5
    enable_rerank: bool = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        candidates = self.hybrid_search.search(
            query=query,
            top_k=self.top_k,
            enable_rerank=self.enable_rerank,
        )
        return [
            Document(
                page_content=candidate["content"],
                metadata={
                    **candidate.get("metadata", {}),
                    "id": candidate.get("id"),
                    "rrf_score": candidate.get("rrf_score"),
                    "rerank_score": candidate.get("rerank_score"),
                },
            )
            for candidate in candidates
        ]