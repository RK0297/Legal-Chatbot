import json
from pathlib import Path

import chromadb

from server.db.hybrid_search import HybridSearchEngine
from server.db.vector_store import VectorStore
from server.services.guardrails import LegalGuardrails
from server.services.rag_service import RAGService


vector_store = VectorStore(persist_directory=Path("server/data/vectordb"))
engine = HybridSearchEngine(vector_store=vector_store)

for value in (None, {"category": "Criminal Law"}):
    result = vector_store.search("What is criminal law?", n_results=25, filter_dict=value)
    print("dense_filter", value, "count", len(result.get("ids", [[]])[0]))

metas = vector_store.collection.get(include=["metadatas"]).get("metadatas", [])
print("collection_categories", sorted({m.get("category") for m in metas if m}))

stored = vector_store.collection.get(limit=1, include=["documents", "metadatas"])
document = stored["documents"][0]
exact = vector_store.search(document, n_results=1)
print("exact_document_distance", exact["distances"][0][0])
print("collection_metadata", vector_store.collection.metadata)
try:
    print("collection_configuration", vector_store.collection.configuration)
except Exception as exc:
    print("collection_configuration_error", type(exc).__name__, str(exc))

print("confidence_call_grep_required", "evaluate_confidence")
print("guardrails_method_exists", hasattr(LegalGuardrails, "evaluate_confidence"))

class DummyGroq:
    model = "diagnostic"
    def is_configured(self):
        return False

class DummySearch:
    def search(self, **kwargs):
        return [{"id": "qa_0", "content": "FULL CONTENT " + ("x" * 700), "metadata": {"instruction": "I" * 500, "response": "R" * 500}}]

rag = RAGService(vector_store, DummyGroq(), hybrid_search_engine=DummySearch())
prompt = rag.build_system_prompt([{"id": "qa_0", "content": "FULL CONTENT " + ("x" * 700), "metadata": {"instruction": "I" * 500, "response": "R" * 500}}])
print("prompt_full_content_marker", "FULL CONTENT" in prompt)
print("prompt_full_content_length", prompt.count("x"))
print("prompt_instruction_length", prompt.count("I"))
print("prompt_response_length", prompt.count("R"))
