from contextlib import asynccontextmanager
import logging
import os
import sys
import sqlite3
import uuid
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

# Ensure repository root is on sys.path for direct python execution
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load environment variables
load_dotenv(dotenv_path=CURRENT_DIR / ".env")
load_dotenv(dotenv_path=REPO_ROOT / ".env")

# Direct data directory paths
DATA_DIR = CURRENT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
VECTOR_DB_DIR = Path(os.getenv("VECTOR_DB_PATH", str(DATA_DIR / "vectordb")))
BM25_INDEX_DIR = DATA_DIR / "bm25"
STATIC_DIR = CURRENT_DIR / "static"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
BM25_INDEX_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

from server.db.vector_store import VectorStore
from server.db.hybrid_search import BM25Index, CrossEncoderReranker, HybridSearchEngine
from server.services.groq_service import GroqService
from server.services.self_query_service import SelfQueryService
from server.services.rag_service import RAGService
from server.evaluation.evaluator import RAGEvaluator
from server.lc.graph import build_legal_graph
import server.api.routes as routes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("kanoon.server")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to initialize and teardown singletons."""
    logger.info("Starting up कानून (Kanoon) AI Legal Assistant API with Advanced Hybrid RAG...")
    
    # 1. Initialize VectorStore (Dense Embeddings)
    routes.vector_store = VectorStore(
        persist_directory=VECTOR_DB_DIR,
        embedding_model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        collection_name=os.getenv("VECTOR_DB_COLLECTION", "legal_qa"),
    )

    # 2. Initialize BM25 Sparse Index
    routes.bm25_index = BM25Index(
        persist_path=BM25_INDEX_DIR / "bm25_store.pkl"
    )

    # 2b. Build the legal index when it is missing, so a fresh clone can answer.
    if os.getenv("AUTO_BUILD_INDEX", "true").lower() == "true":
        chroma_count = routes.vector_store.collection.count()
        if chroma_count == 0 or not routes.bm25_index.corpus_ids:
            logger.warning(
                "Legal index is incomplete (chroma=%d, bm25=%d). Building it from "
                "server/data/raw/legal_data_all.json now; this embeds the whole corpus "
                "and can take several minutes on CPU.",
                chroma_count,
                len(routes.bm25_index.corpus_ids),
            )
            from server.scripts.build_index import build_all

            try:
                logger.info(
                    "Index build finished: %s",
                    build_all(
                        routes.vector_store,
                        routes.bm25_index,
                        raw_path=REPO_ROOT / "server" / "data" / "raw" / "legal_data_all.json",
                    ),
                )
            except Exception as exc:
                logger.error(
                    "Could not build the legal index (%s). The API will start with an "
                    "empty index and every question will report no matching precedent.",
                    exc,
                )

    # 3. Initialize Cross-Encoder Re-ranker
    enable_rerank = os.getenv("ENABLE_RERANKER", "true").lower() == "true"
    reranker = CrossEncoderReranker(
        model_name=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    ) if enable_rerank else None

    # 4. Initialize Hybrid Search Engine (Dense + Sparse + RRF + Cross-Encoder)
    routes.hybrid_search = HybridSearchEngine(
        vector_store=routes.vector_store,
        bm25_index=routes.bm25_index,
        reranker=reranker,
        rrf_k=int(os.getenv("RRF_K", "60")),
    )
    
    # 5. Initialize GroqService
    routes.groq_service = GroqService(
        api_key=os.getenv("GROQ_API_KEY", ""),
        model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
    )

    # 6. Initialize Self-Querying Legal Reformulation Service
    self_query_service = SelfQueryService(groq_service=routes.groq_service)

    # 7. Initialize the RAG retrieval service (the single pipeline lives in the graph)
    routes.rag_service = RAGService(
        vector_store=routes.vector_store,
        groq_service=routes.groq_service,
        hybrid_search_engine=routes.hybrid_search,
        self_query_service=self_query_service,
    )

    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        LANGGRAPH_DB = Path(os.getenv("LANGGRAPH_DB", "server/data/langgraph.sqlite"))
        LANGGRAPH_DB.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_conn = sqlite3.connect(str(LANGGRAPH_DB), check_same_thread=False)
        checkpointer = SqliteSaver(checkpoint_conn)
        checkpointer.setup()
        app.state.langgraph_checkpoint_conn = checkpoint_conn
    except ImportError:
        from langgraph.checkpoint.memory import MemorySaver
        logger.warning("SqliteSaver is unavailable in installed LangGraph; using in-memory checkpointing.")
        checkpointer = MemorySaver()
    app.state.legal_graph = build_legal_graph(
        routes.hybrid_search,
        routes.groq_service,
        self_query_service,
        routes.rag_service.guardrails,
        checkpointer,
    )
    app.state.rag_service = routes.rag_service

    # 8. Initialize the benchmark evaluator, scoring generation through the same
    #    graph the API serves so the numbers describe the shipped pipeline.
    def graph_answer(question: str) -> str:
        thread_id = f"eval-{uuid.uuid4().hex}"
        result = app.state.legal_graph.invoke(
            {
                "question": question,
                "search_query": "",
                "candidates": [],
                "reformulation": {},
                "confident": False,
                "rewrite_count": 0,
                "answer": "",
                "conversation_id": thread_id,
                "timings": {},
                "mode": "low_confidence",
                "top_k": int(os.getenv("TOP_K", "5")),
                "enable_rerank": True,
                "document_context": "",
                "document_name": "Uploaded document",
                "response_language": "Auto",
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        return result.get("answer", "")

    routes.evaluator = RAGEvaluator(rag_service=routes.rag_service, answer_fn=graph_answer)

    logger.info("All Advanced RAG components, Hybrid Search, and Evaluator successfully initialized.")
    yield
    checkpoint_conn = getattr(app.state, "langgraph_checkpoint_conn", None)
    if checkpoint_conn is not None:
        checkpoint_conn.close()
    logger.info("Shutting down Kanoon API server...")

app_title = os.getenv("APP_TITLE", "कानून (Kanoon) - AI Legal Assistant API")
app_version = "2.2.0"
groq_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

app = FastAPI(
    title=app_title,
    description="API for querying Indian Constitution, legal precedents, and procedural codes using Groq Llama-70B, ChromaDB, and Advanced Hybrid RAG",
    version=app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:8000").split(",") if x.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=3600,
)

# Include API Router
app.include_router(routes.router)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", tags=["UI"])
async def serve_ui():
    """Serve the Kanoon web application."""
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/api", tags=["Root"])
@app.get("/info", tags=["Root"])
@app.get("/api/info", tags=["Root"])
async def root():
    """Root endpoint providing service information and links."""
    return {
        "service": app_title,
        "version": app_version,
        "model": groq_model,
        "features": [
            "Streaming Token Delivery (SSE)",
            "Bar Council Compliance & Legal Guardrails",
            "Indic Multi-Lingual Support (Hindi / Hinglish)",
            "Dynamic Document & Contract Upload (PDF/TXT/MD)",
            "Self-Querying Legal Reformulation",
            "Context-Enriched Recursive Chunking",
            "Hybrid Search (Dense + BM25)",
            "Reciprocal Rank Fusion (RRF)",
            "Cross-Encoder Re-ranking",
            "RAG Evaluation Suite (Recall@K, MRR, Faithfulness, Relevance)",
        ],
        "docs": "/docs",
        "health": "/api/health",
        "stats": "/api/stats",
        "evaluate": "/api/evaluate",
    }

if __name__ == "__main__":
    uvicorn.run(
        "server.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
