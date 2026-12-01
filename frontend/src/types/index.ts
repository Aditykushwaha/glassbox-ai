// GlassBox AI — Shared TypeScript Types
// These mirror the backend Pydantic schemas exactly.

export type Route = 'RETRIEVAL' | 'CALCULATOR' | 'DIRECT';

export type EvaluationStatus =
  | 'Grounded'
  | 'Partially Grounded'
  | 'Unsupported'
  | 'Evaluation Unavailable';

export interface SourceChunk {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;    // 1-based
  text: string;
  cosine_similarity: number;  // 0–1 (computed as 1 - cosine_distance)
}

export interface EvaluationResult {
  status: EvaluationStatus;
  score: number | null;   // 1–5; null for Evaluation Unavailable
  reason: string;
  supported_claims: string[];
  unsupported_claims: string[];
  citation_ids: string[];
}

export interface LatencyMetrics {
  retrieval_ms: number;
  generation_ms: number;
  evaluation_ms: number;
  total_ms: number;
}

export type RoutingMethod = 'deterministic' | 'llm' | 'fallback';

export interface ChatResponse {
  answer: string;
  route: Route;
  route_reason: string;
  routing_method?: RoutingMethod | null;
  tools_called: string[];
  retrieved_sources: SourceChunk[];
  evaluation: EvaluationResult | null;
  latency: LatencyMetrics;
}

export interface ChatHistoryMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatRequest {
  query: string;
  top_k?: number;
  document_ids?: string[] | null;
  history?: ChatHistoryMessage[];
}

export interface DocumentRecord {
  document_id: string;
  filename: string;
  page_count: number;
  chunk_count: number;
  chunk_size: number;
  chunk_overlap: number;
  uploaded_at: string;  // ISO-8601
}

export interface UploadResponse {
  document_id: string;
  filename: string;
  page_count: number;
  chunk_count: number;
  chunk_size: number;
  chunk_overlap: number;
  uploaded_at: string;
  status: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  document_count: number;
  total_chunk_count: number;
}

// Chat message in the UI conversation
export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  chatResponse?: ChatResponse;  // Populated for assistant messages
  isLoading?: boolean;
}

// Inspector tab names
export type InspectorTab = 'trace' | 'context' | 'evaluation' | 'performance';
