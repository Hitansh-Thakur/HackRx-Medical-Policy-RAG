# HackRx 6.0 – Bajaj Finserv Hackathon 2025

We built this medical insurance policy question-answering system as a team during the Bajaj Finserv HackRx 6.0 hackathon. Given a policy PDF and questions such as “What is the waiting period for maternity coverage?”, the service retrieves relevant policy sections and uses them to generate answers.

## Team contributions

**Hitansh Thakur — PDF ingestion through chunking**

I worked on extracting text, tables and diagrams from policy PDFs, removing repeated headers and footers, and splitting the cleaned content into sections. Policies varied widely in page size, layout and typography. A font size used for headings in one policy could be ordinary body text in another.

I analysed formatting and heading patterns within each document to identify its section hierarchy. This helped keep clauses with their headings and kept recurring page labels out of the text sent for embedding.

I stored the top-level section and current heading in each chunk's metadata and prepended both to the text before embedding. This lets semantic search use the surrounding policy context even when a clause makes little sense on its own. For example, a chunk that says “30 days” can carry the heading “Waiting periods”.

**Teammate — backend, embeddings and vector database**

My teammate built the FastAPI server, set up the BGE embedding pipeline and configured Pinecone for indexing and dense vector search.

## How the system works

![HackRx workflow from PDF extraction through document-aware chunking, vector search and answer generation](hackrx-workflow.svg)

[Open the full-size diagram](hackrx-workflow.svg) · [PDF extraction](app/services/extract_service.py) · [Chunking](app/services/chunking_service.py) · [Retrieval](app/services/document_processor.py)

The diagram shows the hackathon workflow. The current PDF extractor covers text and tables. Diagram extraction and repeated header and footer removal were part of the hackathon work.


## Features

- **Structured PDF Extraction**: Extracts text blocks with font metadata (PyMuPDF) and tables (Camelot) via `PDFExtractor`.
- **Heading-Aware Chunking**: Detects document headings and sub-sections to create `ProcessedChunk` records with section, page, and chunk metadata.
- **Dense Vector Search**: Generates embeddings with `EmbeddingService` (`BAAI/bge-large-en-v1.5`, 1024 dimensions by default) and stores/queries them in Pinecone Serverless (`PineconeService`), with document deduplication by URL MD5 hash and dense search over extracted terms as a fallback.
- **Configurable LLM Generation**: Supports any `g4f.Provider.*` backend (default: `g4f.Provider.Blackbox`, `gpt-4o`) for document Q&A and direct LLM queries.
- **GPU Acceleration**: Supports `cpu`, `cuda`, `cuda:<id>`, and `mps` devices with configurable batch sizes (see [GPU_SETUP.md](GPU_SETUP.md)).
- **Bearer Token Authentication**: Protects query, LLM, and log-management endpoints with configurable API keys.
- **Synchronous & Webhook Modes**: Supports immediate responses (`/hackrx/run`) and background processing with optional callback delivery (`/hackrx/webhook`).
- **Request Auditing**: Automatically logs requests to `/hackrx/run` and `/hackrx/webhook` as JSON files in `requests/` with redacted authorization headers.

## Architecture Overview

1. **Validation**: `DocumentValidator` checks URL format, supported extensions (`pdf,docx,txt`), HTTP accessibility (`HEAD`), file size limits, and question constraints.
2. **Deduplication**: Generates a deterministic `document_id` (MD5 hash of `document_url`) and checks Pinecone before re-ingesting.
3. **Extraction & Chunking**: Downloads the file temporarily, extracts structured page elements and tables, and splits content into section-aware chunks filtered by `MIN_CHUNK_SIZE`.
4. **Indexing & Retrieval**: Embeds chunks in batches, upserts vectors into Pinecone, and retrieves top-`K` matches above `SIMILARITY_THRESHOLD` (falling back to insurance keyword extraction when direct semantic search returns no hits).
5. **Answer Generation**: Prompts the configured `g4f` model with the retrieved sections and returns concise responses (trimmed to 4 lines).


## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd HackRx-Medical-Policy-RAG
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Run the interactive helper or copy `.env.example` manually:
   ```bash
   python setup_env.py
   # or:
   cp .env.example .env
   ```

   At minimum, set a valid `PINECONE_API_KEY` in `.env` (it is required by `Settings` in `app/core/config.py`).


## Running the Application

Start the development server using `run.py` or `uvicorn`:

```bash
python run.py
```
Or:
```bash
uvicorn app.main:app --reload
```

- API base URL: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## API Endpoints

Protected endpoints require an `Authorization: Bearer <api_key>` header when `API_KEY_ENABLED=True`.

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/` | No | Service status, active LLM provider, embedding model, and auth state |
| `GET` | `/health` | No | Application health check |
| `GET` | `/llm` | Yes | Direct LLM query (`?query=...`) without document context |
| `POST` | `/hackrx/run` | Yes | Synchronous document ingestion & multi-question RAG Q&A |
| `POST` | `/hackrx/webhook` | Yes | Background document processing with optional `callback_url` |
| `GET` | `/hackrx/health` | No | Document QA router health check |
| `GET` | `/hackrx/logs/stats` | Yes | Request log directory statistics |
| `POST` | `/hackrx/logs/cleanup` | Yes | Remove oldest log files keeping `max_files` (default: `1000`) |

### Example: Synchronous Document Q&A (`POST /hackrx/run`)

```bash
curl -X POST "http://127.0.0.1:8000/hackrx/run" \
  -H "Authorization: Bearer <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf",
    "questions": [
      "What is the grace period for premium payment?",
      "What is the waiting period for pre-existing diseases?"
    ]
  }'
```

Response:
```json
{
  "answers": [
    "...",
    "..."
  ]
}
```

### Example: Webhook Processing (`POST /hackrx/webhook`)

```bash
curl -X POST "http://127.0.0.1:8000/hackrx/webhook" \
  -H "Authorization: Bearer <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf",
    "questions": [
      "What is the grace period for premium payment?"
    ],
    "callback_url": "https://your-app.com/webhook/callback"
  }'
```
