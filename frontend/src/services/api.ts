// GlassBox AI — API Service Layer
// Typed wrappers around all backend endpoints.

import axios from 'axios';
import type {
  ChatRequest,
  ChatResponse,
  DocumentRecord,
  HealthResponse,
  UploadResponse,
} from '../types';

const api = axios.create({
  baseURL: '/api',
  timeout: 120_000, // 2 minutes for LLM calls
});

// ── Health ────────────────────────────────────────────────────────────────────

export async function getHealth(): Promise<HealthResponse> {
  const { data } = await api.get<HealthResponse>('/health');
  return data;
}

// ── Documents ─────────────────────────────────────────────────────────────────

export async function uploadDocument(
  file: File,
  chunkSize: number,
  chunkOverlap: number,
  onUploadProgress?: (pct: number) => void,
): Promise<UploadResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('chunk_size', String(chunkSize));
  form.append('chunk_overlap', String(chunkOverlap));

  const { data } = await api.post<UploadResponse>('/documents/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (e) => {
      if (onUploadProgress && e.total) {
        onUploadProgress(Math.round((e.loaded * 100) / e.total));
      }
    },
  });
  return data;
}

export async function listDocuments(): Promise<DocumentRecord[]> {
  const { data } = await api.get<DocumentRecord[]>('/documents');
  return data;
}

export async function deleteDocument(documentId: string): Promise<void> {
  await api.delete(`/documents/${documentId}`);
}

// ── Chat ──────────────────────────────────────────────────────────────────────

export async function sendChat(request: ChatRequest): Promise<ChatResponse> {
  const { data } = await api.post<ChatResponse>('/chat', request);
  return data;
}

// ── Error helper ──────────────────────────────────────────────────────────────

export function extractErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    if (
      detail &&
      typeof detail === 'object' &&
      !Array.isArray(detail) &&
      'message' in detail &&
      typeof (detail as { message?: unknown }).message === 'string'
    ) {
      return (detail as { message: string }).message;
    }
    if (Array.isArray(detail)) return detail.map((d: any) => d.msg).join('; ');
    if (error.message) return error.message;
  }
  if (error instanceof Error) return error.message;
  return 'An unexpected error occurred.';
}
