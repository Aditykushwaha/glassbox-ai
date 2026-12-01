# GlassBox AI — Architecture Reference

## System Overview

GlassBox AI is a full-stack explainable RAG application. Every decision the AI makes — routing, retrieval, generation, and evaluation — is surfaced in real-time to the user through the GlassBox Inspector panel.

## Component Map

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           USER BROWSER                                   │
│                                                                          │
│   ┌──────────────────────────────┬────────────────────────────────────┐  │
│   │      LEFT PANEL (42%)        │       RIGHT PANEL (58%)            │  │
│   │                              │                                    │  │
│   │  ┌──────────────────────┐    │  ┌──────────────────────────────┐  │  │
│   │  │  Header + Nav        │    │  │  GlassBox Inspector Header   │  │  │
│   │  └──────────────────────┘    │  └──────────────────────────────┘  │  │
│   │  ┌──────────────────────┐    │  ┌──────────────────────────────┐  │  │
│   │  │  Document Library    │    │  │  Tab Bar                     │  │  │
│   │  │  (PDF upload + list) │    │  │  Trace|Context|Eval|Perf     │  │  │
│   │  └──────────────────────┘    │  └──────────────────────────────┘  │  │
│   │  ┌──────────────────────┐    │  ┌──────────────────────────────┐  │  │
│   │  │  Chat Window         │    │  │  Active Inspector Panel      │  │  │
│   │  │  (message history)   │    │  │                              │  │  │
│   │  └──────────────────────┘    │  │  ExecutionTrace:             │  │  │
│   │  ┌──────────────────────┐    │  │   - Route + reason           │  │  │
│   │  │  Message Input       │    │  │   - Tool steps (numbered)    │  │  │
│   │  │  top_k selector      │    │  │                              │  │  │
│   │  └──────────────────────┘    │  │  RetrievedContext:           │  │  │
│   └──────────────────────────────│  │   - Chunk cards              │  │  │
│                                  │  │   - Cosine similarity bars   │  │  │
│                                  │  │   - Expandable text          │  │  │
│                                  │  │                              │  │  │
│                                  │  │  EvaluationPanel:            │  │  │
│                                  │  │   - Status + score dots      │  │  │
│                                  │  │   - Supported/unsupported    │  │  │
│                                  │  │   - Citation IDs             │  │  │
│                                  │  │                              │  │  │
│                                  │  │  PerformancePanel:           │  │  │
│                                  │  │   - Total latency hero       │  │  │
│                                  │  │   - Breakdown bars           │  │  │
│                                  │  └──────────────────────────────┘  │  │
│                                  └────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
                              │ Axios HTTP
┌─────────────────────────────▼───────────────────────────────────────────┐
│                          FastAPI Backend                                  │
│                                                                          │
│  POST /api/chat          POST /api/documents/upload                      │
│  GET  /api/documents     DELETE /api/documents/{id}                      │
│  GET  /api/health                                                        │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────────┐
│                      LangGraph StateGraph                                 │
│                                                                          │
│  AgentState (TypedDict):                                                 │
│    query, route, route_reason, tools_called,                            │
│    retrieved_sources, answer, evaluation,                                │
│    latency_start, latency                                               │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │                       classify_query                             │    │
│  │  Local fast-path / Gemini → JSON {route, reason}                │    │
│  └───────────┬──────────────────────┬────────────────────┬─────────┘    │
│              │ RETRIEVAL            │ CALCULATOR          │ DIRECT       │
│  ┌───────────▼──────────┐  ┌───────▼──────────┐  ┌──────▼──────────┐   │
│  │  retrieve_documents   │  │  calculator       │  │  direct_response│   │
│  │  - Embed query       │  │  - AST parse      │  │  - Gemini LLM   │   │
│  │  - ChromaDB cosine   │  │  - Whitelist eval │  │  - No retrieval │   │
│  │  - top_k chunks      │  │  - Return result  │  └────────┬────────┘   │
│  └───────────┬──────────┘  └───────────────────┘           │ END        │
│  ┌───────────▼──────────┐                                               │
│  │  answer_generation    │                                               │
│  │  - Gemini + context  │                                               │
│  └───────────┬──────────┘                                               │
│  ┌───────────▼──────────┐                                               │
│  │  grounding_evaluation │                                               │
│  │  - LLM-as-Judge      │                                               │
│  │  - 1–5 rubric        │                                               │
│  │  - score=null →      │                                               │
│  │    Unavailable       │                                               │
│  └──────────────────────┘ → END                                         │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        │                       │                       │
┌───────▼──────┐    ┌───────────▼──────────┐  ┌────────▼────────┐
│  Gemini API  │    │  ChromaDB (local)     │  │  Document Store  │
│              │    │                       │  │  (JSON metadata) │
│  - Flash-Lite│    │  Collection:          │  │                  │
│    / Flash   │    │   glassbox_documents  │  │  document_id     │
│  - embedding │    │  Space: cosine        │  │  filename        │
│    -001 (emb)│    │  HNSW index           │  │  chunk_count     │
└──────────────┘    └───────────────────────┘  └──────────────────┘
```

## Data Flow: Document Ingestion

```
PDF file (bytes)
    │
    ▼ PyMuPDF
Page text extraction (page_number, raw_text)
    │
    ▼ pdf_service.chunk_pages()
Sliding window chunks
  chunk_id  = sha256(doc_id + page + offset)[:16]
  text      = chars[i : i + chunk_size]
  overlap   = chunk_overlap chars with adjacent chunk
    │
    ▼ embedding_service.embed_texts()
Gemini embedding-001
  768-dimensional vectors
    │
    ▼ ChromaDB .add()
Stored with metadata:
  document_id, filename, page_number, chunk_index, text
```

## Data Flow: Chat Query

```
User query (string) + top_k + document_ids
    │
    ▼ classify_query (LangGraph node)
Gemini → { route: RETRIEVAL|CALCULATOR|DIRECT, reason: string }
    │
    ├── RETRIEVAL ──────────────────────────────────────────┐
    │   │                                                   │
    │   ▼ retrieve_documents                                │
    │   embed(query) → 768-dim vector                       │
    │   ChromaDB.query(query_embeddings=[...], n_results=k)  │
    │   similarity = 1 − cosine_distance                    │
    │   → List[SourceChunk]                                 │
    │   │                                                   │
    │   ▼ answer_generation                                 │
    │   Prompt: system + context chunks + user query        │
    │   Gemini (Flash-Lite / Flash) → answer text           │
    │   │                                                   │
    │   ▼ grounding_evaluation                              │
    │   Prompt: answer + source chunks + rubric             │
    │   Gemini → JSON {score, status, reason, claims, ids}  │
    │   score = null if parse fails → Unavailable           │
    │   → END                                               │
    │                                                       │
    ├── CALCULATOR ─────────────────────────────────────────┤
    │   extract expression from query                       │
    │   normalise ^ → **                                    │
    │   ast.parse → whitelist node walk                     │
    │   → numeric result or error message                   │
    │   → END                                               │
    │                                                       │
    └── DIRECT ─────────────────────────────────────────────┘
        Gemini conversational response
        No retrieval, no evaluation
        → END
```

## Security Considerations

| Risk | Mitigation |
|---|---|
| Code injection via calculator | `ast.parse` + node whitelist. `eval()` never called |
| API key exposure | Key only in `.env` (gitignored). Never in code |
| Arbitrary file upload | MIME type check + PDF header validation |
| CORS misconfiguration | Explicit origin allowlist via `FRONTEND_URL` env var |
| Oversized uploads | Configurable `MAX_UPLOAD_SIZE_MB` with server-side check |

## Embedding Consistency Contract

> **Critical**: Both document ingestion and query embedding **must** use the same model.

```python
# embedding_service.py AND retrieval_service.py both use:
settings.gemini_embedding_model  # default: gemini-embedding-001
# → 768 dimensions
# → cosine distance metric (hnsw:space=cosine)
```

Changing the embedding model after ingestion will produce incorrect similarity scores (the query vector will be in a different semantic space than stored document vectors).
