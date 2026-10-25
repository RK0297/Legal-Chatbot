from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from server.db.hybrid_search import HybridSearchEngine


class KanoonRetriever(BaseRetriever):
    """Adapts Kanoon's hybrid search engine to the LangChain retriever interface."""

    hybrid_search: HybridSearchEngine = Field(exclude=True)
    top_k: int = 5
    enable_rerank: bool = True
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        candidates = self.hybrid_search.search(
            query=query,
            top_k=self.top_k,
            enable_rerank=self.enable_rerank,
        )
        documents = []
        for candidate in candidates:
            documents.append(
                Document(
                    page_content=candidate["content"],
                    metadata={
                        **candidate.get("metadata", {}),
                        "id": candidate.get("id"),
                        "rrf_score": candidate.get("rrf_score"),
                        "rerank_score": candidate.get("rerank_score"),
                    },
                )
            )
        return documents
