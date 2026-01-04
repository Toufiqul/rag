from pydantic import BaseModel, Field


class IngestTextRequest(BaseModel):
    """Request model for ingesting raw text."""
    text: str = Field(..., min_length=1, description="Text content to ingest")
    source_name: str = Field(default="uploaded", description="Name/identifier for the source")


class IngestFileRequest(BaseModel):
    """Request model for ingesting a file by path."""
    file_path: str = Field(..., description="Path to the text file")


class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    question: str = Field(..., min_length=1, description="Question to ask")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of documents to retrieve")


class SourceInfo(BaseModel):
    """Information about a retrieved source."""
    content: str
    source: str
    chunk_index: int
    relevance_score: float


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    question: str
    answer: str
    sources: list[SourceInfo]
    num_sources: int


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    message: str
    num_chunks: int
    source: str


class StatsResponse(BaseModel):
    """Response model for collection statistics."""
    collection_name: str
    document_count: int


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    message: str
