# Agentic RAG System

A production-ready Retrieval-Augmented Generation (RAG) system with agentic capabilities, built with:

- **FastAPI** - Modern async API framework
- **LangChain** - LLM application framework
- **LangGraph** - Agentic workflow orchestration
- **Azure OpenAI** - LLM and Embeddings
- **ChromaDB** - Vector database
- **Docling** - PDF document processing

## Features

| Feature                    | Description                                            |
| -------------------------- | ------------------------------------------------------ |
| 🔧 **Tool Calling**        | Retriever tool with query optimization                 |
| 🤔 **Self-Reflection**     | Critic evaluates if context is sufficient              |
| 🔄 **Iterative Retrieval** | Refines queries based on critique (up to 3 iterations) |
| ✍️ **Final Generation**    | Produces grounded, cited answers                       |
| 📄 **PDF Support**         | Ingest PDF documents via Docling                       |
| 📝 **TXT Support**         | Ingest plain text files                                |

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   START     │────▶│  RETRIEVE   │────▶│   CRITIC    │────▶│  GENERATE   │
│             │     │   (Tool)    │     │ (Reflect)   │     │  (Answer)   │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           ▲                   │
                           │  needs more       │
                           │  context?         │
                           └───────────────────┘
```

### Agent Flow

1. **User Query** → User asks a question
2. **Retrieve** → Agent calls retriever tool with optimized query
3. **Critic** → Self-reflection evaluates if context is sufficient
4. **Decision** → If insufficient, refine query and retrieve more (max 3 iterations)
5. **Generate** → Produce final grounded answer with citations

## Project Structure

```
rag-system/
├── main.py                 # FastAPI application & endpoints
├── config.py               # Pydantic settings (Azure OpenAI config)
├── models.py               # Request/Response Pydantic models
├── document_processor.py   # Document loading & chunking (TXT + PDF)
├── vector_store.py         # ChromaDB with Azure OpenAI Embeddings
├── agentic_rag.py          # LangGraph agent with tool calling & reflection
├── run.py                  # Server entry point
├── .env                    # Environment variables (create from .env.example)
├── .env.example            # Environment template
├── pyproject.toml          # UV dependencies
└── README.md
```

## Quick Start

### 1. Install UV (if not installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone/Setup Project

```bash
cd rag-system
uv venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows
```

### 3. Install Dependencies

```bash
uv sync
# or manually:
uv add fastapi uvicorn langchain langchain-openai langchain-chroma langgraph chromadb docling pydantic-settings python-multipart langchain-text-splitters
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env with your Azure OpenAI credentials
```

### 5. Run Server

```bash
uv run python run.py
```

Server available at: http://localhost:8000

API docs at: http://localhost:8000/docs

## Configuration

### Environment Variables

```env
# Azure OpenAI LLM (for generation)
AZURE_OPENAI_ENDPOINT=https://resource.cognitiveservices.azure.com/
AZURE_OPENAI_API_KEY=api-key
AZURE_OPENAI_DEPLOYMENT=gpt-4.1-mini
AZURE_OPENAI_API_VERSION=2024-02-15-preview

# Azure OpenAI Embeddings
AZURE_EMBEDDING_ENDPOINT=https://resource.cognitiveservices.azure.com/
AZURE_EMBEDDING_API_KEY=api-key
AZURE_EMBEDDING_DEPLOYMENT=text-embedding-ada-002

# ChromaDB
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=rag_documents

# RAG Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K=5
TEMPERATURE=0.1
```

## API Endpoints

### System

| Method | Endpoint      | Description             |
| ------ | ------------- | ----------------------- |
| GET    | `/health`     | Health check            |
| GET    | `/stats`      | Vector store statistics |
| DELETE | `/collection` | Delete all documents    |

### Ingestion

| Method | Endpoint       | Description              |
| ------ | -------------- | ------------------------ |
| POST   | `/ingest/text` | Ingest raw text          |
| POST   | `/ingest/file` | Upload .txt or .pdf file |

### RAG Queries

| Method | Endpoint         | Description                             |
| ------ | ---------------- | --------------------------------------- |
| POST   | `/query`         | Query with mode selection               |
| POST   | `/query/agentic` | Agentic RAG (tool calling + reflection) |
| POST   | `/query/simple`  | Simple RAG (single retrieval)           |
| POST   | `/retrieve`      | Retrieve documents only (no LLM)        |

## Usage Examples

### Ingest a PDF Document

```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@/path/to/document.pdf"
```

### Ingest Text

```bash
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your document content here...",
    "source_name": "my_document.txt"
  }'
```

### Query (Agentic Mode)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the key points in the document?",
    "mode": "agentic",
    "max_iterations": 3,
    "top_k": 5
  }'
```

### Query (Simple Mode)

```bash
curl -X POST http://localhost:8000/query/simple \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Summarize the main topic",
    "top_k": 5
  }'
```

### Retrieve Only (No Generation)

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "question": "key concepts",
    "top_k": 3
  }'
```

## Response Format

### Agentic Query Response

```json
{
  "question": "What are the key components of RAG?",
  "answer": "Based on the documents, RAG consists of... [Source: document.pdf]",
  "sources": [
    {
      "content": "RAG systems combine retrieval with generation...",
      "source": "document.pdf",
      "score": 0.8542
    }
  ],
  "num_sources": 3,
  "iterations": 2,
  "queries_used": [
    "key components RAG",
    "retrieval augmented generation architecture"
  ]
}
```

The `iterations` and `queries_used` fields show the agent's reasoning process.

## Python Client Example

```python
import requests

BASE_URL = "http://localhost:8000"

# Ingest a PDF
with open("document.pdf", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/ingest/file",
        files={"file": ("document.pdf", f, "application/pdf")}
    )
print(response.json())

# Query with agentic mode
response = requests.post(
    f"{BASE_URL}/query",
    json={
        "question": "What is the main topic?",
        "mode": "agentic",
        "max_iterations": 3,
        "top_k": 5
    }
)
result = response.json()
print(f"Answer: {result['answer']}")
print(f"Iterations: {result['iterations']}")
print(f"Queries used: {result['queries_used']}")
```

## Agentic vs Simple Mode

| Aspect             | Agentic Mode                    | Simple Mode             |
| ------------------ | ------------------------------- | ----------------------- |
| Retrieval          | Iterative (1-3 rounds)          | Single round            |
| Self-reflection    | ✅ Critic evaluates sufficiency | ❌ None                 |
| Query optimization | ✅ Refines queries              | ❌ Uses original query  |
| Speed              | Slower (more LLM calls)         | Faster                  |
| Quality            | Higher (more thorough)          | Good for simple queries |
| Use case           | Complex questions               | Simple factual queries  |

## How the Agent Works

### 1. Retrieve Node (Tool)

- First iteration: Uses original question
- Subsequent iterations: Optimizes query based on critic feedback
- Retrieves top-k documents from vector store
- Deduplicates across iterations

### 2. Critic Node (Self-Reflection)

- Evaluates if retrieved context is sufficient
- Returns JSON with:
  - `is_sufficient`: boolean
  - `reasoning`: explanation
  - `missing_information`: what's lacking
  - `suggested_query`: better search query
- Stops at max_iterations even if not sufficient

### 3. Generate Node (Final Answer)

- Takes all retrieved context
- Generates grounded answer with citations
- References source documents

shrc@selisegroup.com
