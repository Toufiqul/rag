from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import get_settings
from document_processor import DocumentProcessor
from vector_store import VectorStore
from agentic_rag import AgenticRAG, SimpleRAGChain
from models import (
    IngestTextRequest,
    QueryRequest,
    IngestResponse,
    StatsResponse,
    HealthResponse,
)


# ============== Extended Models ==============

class AgenticQueryResponse(BaseModel):
    """Response model for agentic RAG queries."""
    question: str
    answer: str
    sources: list[dict]
    num_sources: int
    iterations: int
    queries_used: list[str]


class QueryModeRequest(BaseModel):
    """Request model with mode selection."""
    question: str = Field(..., min_length=1, description="Question to ask")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of documents to retrieve")
    mode: str = Field(default="agentic", description="Mode: 'agentic' or 'simple'")
    max_iterations: int = Field(default=3, ge=1, le=5, description="Max retrieval iterations (agentic mode)")


# ============== Global Instances ==============

settings = get_settings()
doc_processor: DocumentProcessor | None = None
vector_store: VectorStore | None = None
agentic_rag: AgenticRAG | None = None
simple_rag: SimpleRAGChain | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize components on startup."""
    global doc_processor, vector_store, agentic_rag, simple_rag
    
    print("🚀 Initializing Agentic RAG System with Azure OpenAI...")
    
    # Initialize document processor
    doc_processor = DocumentProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    print("✅ Document processor ready (supports .txt and .pdf)")
    
    # Initialize vector store with Azure OpenAI Embeddings
    if not settings.azure_embedding_endpoint or not settings.azure_embedding_api_key:
        print("❌ Azure Embedding credentials not set!")
        raise ValueError("AZURE_EMBEDDING_ENDPOINT and AZURE_EMBEDDING_API_KEY are required")
    
    vector_store = VectorStore(
        azure_endpoint=settings.azure_embedding_endpoint,
        azure_api_key=settings.azure_embedding_api_key,
        azure_deployment=settings.azure_embedding_deployment,
        persist_directory=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )
    print(f"✅ Vector store ready (Azure Embeddings: {settings.azure_embedding_deployment})")
    
    # Initialize RAG systems with Azure OpenAI
    if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
        print("❌ Azure OpenAI credentials not set!")
        raise ValueError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY are required")
    
    try:
        agentic_rag = AgenticRAG(
            vector_store=vector_store,
            azure_endpoint=settings.azure_openai_endpoint,
            azure_api_key=settings.azure_openai_api_key,
            azure_deployment=settings.azure_openai_deployment,
            api_version=settings.azure_openai_api_version,
            temperature=settings.temperature,
            top_k=settings.top_k,
            max_iterations=3,
        )
        print(f"✅ Agentic RAG ready (Azure OpenAI: {settings.azure_openai_deployment})")
        
        simple_rag = SimpleRAGChain(
            vector_store=vector_store,
            azure_endpoint=settings.azure_openai_endpoint,
            azure_api_key=settings.azure_openai_api_key,
            azure_deployment=settings.azure_openai_deployment,
            api_version=settings.azure_openai_api_version,
            temperature=settings.temperature,
            top_k=settings.top_k,
        )
        print("✅ Simple RAG ready (fallback mode)")
        
    except Exception as e:
        print(f"❌ Failed to initialize RAG: {e}")
        raise
    
    print("🎉 Agentic RAG System initialized!")
    print("\nFeatures:")
    print("   🔧 Tool Calling: Retriever tool with query optimization")
    print("   🤔 Self-Reflection: Critic evaluates context sufficiency")
    print("   🔄 Iterative Retrieval: Refines queries if needed")
    print("   ✍️  Final Generation: Produces grounded answers\n")
    
    yield
    
    print("👋 Shutting down RAG System...")


# ============== FastAPI App ==============

app = FastAPI(
    title="Agentic RAG System API",
    description="""
A RAG system with agentic capabilities powered by Azure OpenAI:
- **Tool Calling**: Retriever tool with query optimization
- **Self-Reflection**: Critic evaluates if context is sufficient  
- **Iterative Retrieval**: Refines queries based on critique
- **Final Generation**: Produces grounded, cited answers

Supports TXT and PDF file ingestion via Docling.
    """,
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== System Endpoints ==============

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="healthy", message="Agentic RAG System is running")


@app.get("/stats", response_model=StatsResponse, tags=["System"])
async def get_stats():
    """Get vector store statistics."""
    if vector_store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    stats = vector_store.get_collection_stats()
    return StatsResponse(
        collection_name=stats["name"],
        document_count=stats["count"],
    )


# ============== Ingestion Endpoints ==============

@app.post("/ingest/text", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_text(request: IngestTextRequest):
    """Ingest raw text content."""
    if doc_processor is None or vector_store is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    documents = doc_processor.process_text(request.text, source_name=request.source_name)
    vector_store.add_documents(documents)
    
    return IngestResponse(
        message="Text ingested successfully",
        num_chunks=len(documents),
        source=request.source_name,
    )


@app.post("/ingest/file", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_file(file: UploadFile = File(...)):
    """Ingest a file via upload. Supports .txt and .pdf files."""
    if doc_processor is None or vector_store is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    
    filename = file.filename.lower()
    content = await file.read()
    
    if filename.endswith(".txt"):
        text = content.decode("utf-8")
        documents = doc_processor.process_text(text, source_name=file.filename)
    elif filename.endswith(".pdf"):
        documents = doc_processor.process_pdf_bytes(content, source_name=file.filename)
    else:
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file type. Only .txt and .pdf files are supported."
        )
    
    vector_store.add_documents(documents)
    
    return IngestResponse(
        message="File ingested successfully",
        num_chunks=len(documents),
        source=file.filename,
    )


# ============== RAG Endpoints ==============

@app.post("/query", response_model=AgenticQueryResponse, tags=["RAG"])
async def query(request: QueryModeRequest):
    """
    Query the RAG system.
    
    Modes:
    - **agentic**: Uses tool calling, self-reflection, and iterative retrieval
    - **simple**: Single retrieval + generation (faster, less thorough)
    """
    if agentic_rag is None or simple_rag is None:
        raise HTTPException(
            status_code=503,
            detail="RAG not initialized. Check Azure OpenAI credentials.",
        )
    
    try:
        if request.mode == "agentic":
            agentic_rag.max_iterations = request.max_iterations
            agentic_rag.top_k = request.top_k
            result = agentic_rag.query(request.question)
        else:
            simple_rag.top_k = request.top_k
            result = simple_rag.query(request.question)
            
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"LLM error: {str(e)}",
        )
    
    return AgenticQueryResponse(**result)


@app.post("/query/agentic", response_model=AgenticQueryResponse, tags=["RAG"])
async def query_agentic(request: QueryRequest):
    """Query using agentic RAG with tool calling and self-reflection."""
    if agentic_rag is None:
        raise HTTPException(status_code=503, detail="Agentic RAG not initialized")
    
    try:
        agentic_rag.top_k = request.top_k
        result = agentic_rag.query(request.question)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"LLM error: {str(e)}")
    
    return AgenticQueryResponse(**result)


@app.post("/query/simple", response_model=AgenticQueryResponse, tags=["RAG"])
async def query_simple(request: QueryRequest):
    """Query using simple RAG (single retrieval, no reflection)."""
    if simple_rag is None:
        raise HTTPException(status_code=503, detail="Simple RAG not initialized")
    
    try:
        simple_rag.top_k = request.top_k
        result = simple_rag.query(request.question)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"LLM error: {str(e)}")
    
    return AgenticQueryResponse(**result)


@app.post("/retrieve", tags=["RAG"])
async def retrieve_only(request: QueryRequest):
    """Retrieve relevant documents without generation."""
    if vector_store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    results = vector_store.similarity_search(request.question, top_k=request.top_k)
    
    return {
        "question": request.question,
        "results": [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "relevance_score": round(score, 4),
            }
            for doc, score in results
        ],
    }


# ============== Management Endpoints ==============

@app.delete("/collection", tags=["System"])
async def delete_collection():
    """Delete the entire vector store collection."""
    if vector_store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    vector_store.delete_collection()
    return {"message": "Collection deleted successfully"}