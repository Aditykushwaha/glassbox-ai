![alt text](image-1.png)


# GlassBox AI — Explainable Agentic RAG Copilot

A full-stack **Retrieval-Augmented Generation (RAG)** application with an explainable agentic pipeline. GlassBox AI surfaces every step of query handling—intent routing, retrieved document chunks with cosine similarity scores, LLM-as-Judge grounding evaluation, and per-stage latency—in a live inspector UI alongside chat.

---

## Features

| Category | Details |
|---|---|
| **Agentic Routing** | Deterministic fast-path + LangGraph `StateGraph` classifies queries and routes to `RETRIEVAL`, `CALCULATOR`, or `DIRECT` |
| **Document RAG** | PDF upload → PyMuPDF text extraction → sliding-window chunking → Gemini embeddings → persistent ChromaDB cosine search |
| **Safe Calculator** | AST-based arithmetic (`+`, `-`, `*`, `/`, `//`, `%`, `**`) with node whitelisting (no `eval()`) and `^` → `**` normalization |
| **Grounding Evaluation** | LLM-as-Judge evaluator (1–5 rubric: `Grounded`, `Partially Grounded`, `Unsupported`, or `Evaluation Unavailable`) with claim & citation extraction |
| **Resilience & Fallbacks** | Automatic single retry with jittered backoff on `503 UNAVAILABLE`, `404`/`503` fallback model switching, and chunk preservation on generation failure |
| **GlassBox Inspector** | Execution trace, retrieved chunk cards with similarity scores, evaluation reasoning, and `time.monotonic()` latency breakdown |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     GlassBox AI Frontend                 │
│  React 18 + TypeScript + Vite + Tailwind CSS            │
│                                                          │
│  ┌─────────────────────┐  ┌──────────────────────────┐  │
│  │  Chat Interface     │  │  GlassBox Inspector       │  │
│  │  · PDF Upload       │  │  · Execution Trace        │  │
│  │  · Document Library │  │  · Retrieved Context      │  │
│  │  · Message Input    │  │  · Evaluation Panel       │  │
│  └─────────────────────┘  │  · Performance Metrics    │  │
│                            └──────────────────────────┘  │
└─────────────────────┬───────────────────────────────────┘
                      │ HTTP (Axios)
┌─────────────────────▼───────────────────────────────────┐
│                     FastAPI Backend                       │
│                                                          │
│  ┌────────────────────── LangGraph Agent ─────────────┐  │
│  │                                                     │  │
│  │  classify_query                                     │  │
│  │       │                                             │  │
│  │  ┌────┴────────────────────┐                        │  │
│  │  ▼                         ▼                        │  │
│  │ RETRIEVAL               CALCULATOR / DIRECT         │  │
│  │  │                                                  │  │
│  │  ├─ retrieve_documents (ChromaDB + Gemini embed)   │  │
│  │  ├─ answer_generation  (Gemini Flash-Lite/Flash)   │  │
│  │  └─ grounding_evaluation (LLM-as-Judge)            │  │
│  └────────────────────────────────────────────────────┘  │
│                                                          │
│  Services: pdf_service · embedding_service               │
│            retrieval_service · calculator · evaluator    │
└─────────────────────┬───────────────────────────────────┘
                      │
        ┌─────────────┴────────────┐
        │       ChromaDB           │
        │  (persistent, cosine     │
        │   similarity, HNSW)      │
        └──────────────────────────┘
```

For full data-flow and security notes, see [docs/architecture.md](docs/architecture.md).

---

## Quick Start

### Prerequisites

- Python 3.12+
- Node.js 20+
- A [Gemini API key](https://aistudio.google.com/app/apikey)

### 1. Clone the repository

```bash
git clone https://github.com/Aditykushwaha/glassbox-ai.git
cd glassbox-ai
```

### 2. Backend Setup

```bash
cd backend

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
# Edit .env and set GEMINI_API_KEY=your_key_here

# Run the backend server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

Open **http://localhost:5173** in your browser. Health checks are available at `GET /api/health` and `GET /health`.

---

## Configuration

Backend settings are loaded from `backend/.env` (see [backend/.env.example](backend/.env.example)):

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary generation model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash` | Automatic fallback model on `503` or `404` |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model (768-dim) |
| `MAX_UPLOAD_SIZE_MB` | `20` | Max PDF upload size |
| `DEFAULT_CHUNK_SIZE` | `1000` | Default chunk size in characters |
| `DEFAULT_CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `CHROMA_PERSIST_PATH` | `./chroma_store` | ChromaDB storage directory |
| `FRONTEND_URL` | `http://localhost:5173` | CORS origin |

> **Important:** Do not change `GEMINI_EMBEDDING_MODEL` after uploading documents. Query and document embeddings must share the same model and vector space.

---

## Running Tests

```bash
cd backend

# Activate virtual environment first
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Run all backend tests
pytest tests/ -v

# Run individual test suites
pytest tests/test_calculator.py -v        # Calculator AST safety & arithmetic
pytest tests/test_pdf_service.py -v       # PDF extraction & chunking
pytest tests/test_retrieval.py -v         # ChromaDB retrieval integration
pytest tests/test_evaluator.py -v         # LLM-as-Judge evaluator
pytest tests/test_api.py -v               # FastAPI endpoints
pytest tests/test_routing.py -v           # Agent routing logic
pytest tests/test_chat_resilience.py -v   # Retry, fallback, and error handling
```

Frontend type-checking and production build:

```bash
cd frontend
npm run lint
npm run build
```

---

## Project Structure

```
glassbox-ai/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app, lifespan, health routes
│   │   ├── config.py                    # Settings (Pydantic BaseSettings)
│   │   ├── schemas.py                   # Request/response Pydantic models
│   │   ├── routers/
│   │   │   ├── chat.py                  # POST /api/chat
│   │   │   └── documents.py             # GET/POST/DELETE /api/documents
│   │   └── services/
│   │       ├── pdf_service.py           # PyMuPDF extraction + chunking
│   │       ├── embedding_service.py     # Gemini embeddings + ChromaDB
│   │       ├── retrieval_service.py     # Cosine similarity search
│   │       ├── calculator.py            # AST-safe arithmetic
│   │       ├── evaluator.py             # LLM-as-Judge grounding eval
│   │       └── agent_graph.py           # LangGraph StateGraph
│   ├── data/
│   │   └── eval_dataset.json            # Sample evaluation dataset
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_api.py
│   │   ├── test_calculator.py
│   │   ├── test_chat_resilience.py
│   │   ├── test_evaluator.py
│   │   ├── test_pdf_service.py
│   │   ├── test_retrieval.py
│   │   └── test_routing.py
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   ├── index.css
│   │   ├── types/index.ts
│   │   ├── services/api.ts
│   │   ├── hooks/
│   │   │   ├── useChat.ts
│   │   │   └── useDocuments.ts
│   │   └── components/
│   │       ├── layout/
│   │       │   ├── LeftPanel.tsx
│   │       │   └── RightPanel.tsx
│   │       ├── chat/
│   │       │   ├── ChatWindow.tsx
│   │       │   ├── MessageBubble.tsx
│   │       │   └── MessageInput.tsx
│   │       ├── upload/
│   │       │   └── PDFUpload.tsx
│   │       └── inspector/
│   │           ├── InspectorPanel.tsx
│   │           ├── ExecutionTrace.tsx
│   │           ├── RetrievedContext.tsx
│   │           ├── EvaluationPanel.tsx
│   │           └── PerformancePanel.tsx
│   ├── package.json
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   └── vite.config.ts
│
├── docs/
│   └── architecture.md
├── .gitignore
├── LICENSE
└── README.md
```

---

## Technical Details

### RAG Pipeline

1. **Ingest** — PDF → PyMuPDF text extraction → sliding-window chunking (configurable size/overlap)
2. **Embed** — `gemini-embedding-001` generates 768-dimensional vectors for each chunk
3. **Store** — ChromaDB persists vectors and metadata with HNSW cosine distance
4. **Query** — Same embedding model converts the user query into a 768-dim vector
5. **Retrieve** — ChromaDB cosine search returns top-k chunks (`similarity = 1 - cosine_distance`)
6. **Generate** — Gemini generates an answer grounded in retrieved evidence (with fallback support on `503`/`404`)
7. **Evaluate** — LLM-as-Judge scores answer grounding on a 1–5 rubric and filters citations against retrieved chunk IDs

### LangGraph Agent Graph

```
START
  │
  ▼
classify_query  ──────► CALCULATOR ──► calculator ──► END
  │
  ├──────────────────► RETRIEVAL ──► retrieve_documents
  │                                        │
  │                                        ▼
  │                                 answer_generation
  │                                        │
  │                                        ▼
  │                                 grounding_evaluation ──► END
  │
  └──────────────────► DIRECT ──► direct_response ──► END
```

### Calculator Safety

The calculator uses Python's `ast` module with a strict whitelist of allowed node types (`eval()` is never called). Only arithmetic operators (`+`, `-`, `*`, `/`, `//`, `%`, `**`) and numeric constants are permitted; `^` is normalized to `**` before parsing.

### Evaluation Rubric

| Score | Status | Meaning |
|---|---|---|
| 5 | Grounded | All claims directly supported by evidence |
| 4 | Grounded | Most claims supported, minor gaps |
| 3 | Partially Grounded | Some support, significant gaps |
| 2 | Partially Grounded | Minimal support |
| 1 | Unsupported | Answer contradicts or ignores evidence |
| — | Evaluation Unavailable | Evaluator failed (API error, rate limit, or unparseable JSON) |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
