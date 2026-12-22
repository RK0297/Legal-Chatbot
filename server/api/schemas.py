from pydantic import BaseModel, Field
from typing import List, Optional, Dict

class AgenticChatRequest(BaseModel):
    """Request body for the legal chat endpoint.

    Retrieval depth and re-ranking are configuration, not per-request switches.
    """

    query: str = Field(..., min_length=1, max_length=5000)
    conversation_id: Optional[str] = None
    document_context: Optional[str] = Field(None, max_length=15000)
    document_name: Optional[str] = None
    response_language: Optional[str] = Field("Auto", pattern="^(Auto|English|Hindi)$")

class AgenticChatResponse(BaseModel):
    """Response body returned by the LangGraph legal chat endpoint."""

    response: str
    sources: List[dict]
    conversation_id: str
    mode: str
    confident: bool
    rewrite_count: int
    detected_language: str
    reformulated_query: Optional[str] = None
    timings: Dict[str, float]
    emergency_alert: Optional[Dict] = None

class HealthResponse(BaseModel):
    status: str
    vector_database_status: str
    vector_database_count: int
    groq_status: str
    groq_model: str
    hybrid_search_enabled: bool = True
    bm25_count: int = 0
    timestamp: str

class StatsResponse(BaseModel):
    total_qa_pairs: int
    total_documents: int
    collection_name: str
    embedding_model: str
    categories: List[str]
    document_types: List[str]
    avg_instruction_length: Optional[int] = 0
    avg_response_length: Optional[int] = 0

class BuildRequest(BaseModel):
    reset: Optional[bool] = Field(False, description="Reset collection before indexing")
    max_items: Optional[int] = Field(None, description="Max records to index (for testing)")
    filename: Optional[str] = Field("legal_data_all.json", description="Source JSON file in server/data/raw")
    build_bm25: Optional[bool] = Field(True, description="Also build/update BM25 sparse index")

class SearchResultItem(BaseModel):
    id: Optional[str] = None
    instruction: Optional[str] = None
    response: Optional[str] = None
    content_preview: str
    score: Optional[float] = None
    retriever: Optional[str] = None

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultItem]
    count: int

class DocumentResponse(BaseModel):
    id: str
    document: Optional[str] = None
    metadata: Optional[Dict] = None

class EvaluateRequest(BaseModel):
    top_k: Optional[int] = Field(5, ge=1, le=10, description="Top K for Recall and Precision evaluation")
    evaluate_generation: Optional[bool] = Field(True, description="Run LLM-as-a-judge for Faithfulness & Relevance")

class AggregateMetrics(BaseModel):
    mrr: float
    recall_at_3: float
    recall_at_5: float
    precision_at_3: float
    precision_at_5: float
    avg_faithfulness: float
    avg_answer_relevance: float

class EvaluateResponse(BaseModel):
    evaluation_timestamp: str
    total_benchmark_cases: int
    aggregate_metrics: AggregateMetrics
    detailed_case_results: List[Dict]
