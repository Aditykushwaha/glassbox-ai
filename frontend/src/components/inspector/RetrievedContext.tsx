import { useState } from 'react';
import type { ChatResponse } from '../../types';
import { FileText, ChevronDown, ChevronUp, Loader2, Search } from 'lucide-react';

interface Props {
  response: ChatResponse | null;
  isLoading: boolean;
}

function SimilarityBar({ score }: { score: number }) {
  const pct = Math.max(0, Math.min(100, score * 100));
  const color =
    score >= 0.75 ? 'bg-emerald-500' : score >= 0.5 ? 'bg-yellow-500' : 'bg-red-500';
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div className={`h-full rounded-full transition-all ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono text-gray-400 w-10 text-right">{score.toFixed(3)}</span>
    </div>
  );
}

function ChunkCard({ chunk, index }: { chunk: ChatResponse['retrieved_sources'][0]; index: number }) {
  const [expanded, setExpanded] = useState(false);
  const preview = chunk.text.slice(0, 200);
  const hasMore = chunk.text.length > 200;

  return (
    <div className="rounded-lg bg-[#161922] border border-[#1e2232] overflow-hidden">
      {/* Header */}
      <div className="flex items-start justify-between gap-3 p-3">
        <div className="flex items-start gap-2 min-w-0">
          <span className="flex-shrink-0 w-5 h-5 rounded bg-blue-500/20 border border-blue-500/30 flex items-center justify-center">
            <span className="text-xs text-blue-400 font-mono">{index + 1}</span>
          </span>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              <FileText size={11} className="text-gray-500 flex-shrink-0" />
              <span className="text-xs font-medium text-gray-300 truncate">{chunk.filename}</span>
              <span className="text-xs text-gray-600 font-mono flex-shrink-0">p.{chunk.page_number}</span>
            </div>
            <p className="text-xs text-gray-600 font-mono mt-0.5">id: {chunk.chunk_id}</p>
          </div>
        </div>
      </div>

      {/* Similarity score */}
      <div className="px-3 pb-2">
        <div className="flex items-center justify-between mb-1">
          <span className="text-xs text-gray-600">Cosine Similarity</span>
        </div>
        <SimilarityBar score={chunk.cosine_similarity} />
      </div>

      {/* Text */}
      <div className="px-3 pb-3">
        <p className="text-xs text-gray-400 leading-relaxed font-mono bg-black/20 rounded p-2">
          {expanded ? chunk.text : preview}
          {!expanded && hasMore && '…'}
        </p>
        {hasMore && (
          <button
            onClick={() => setExpanded(!expanded)}
            className="mt-1.5 flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300 transition-colors"
          >
            {expanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
            {expanded ? 'Show less' : `Show full chunk (${chunk.text.length} chars)`}
          </button>
        )}
      </div>
    </div>
  );
}

export function RetrievedContext({ response, isLoading }: Props) {
  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-3 text-gray-500">
        <Loader2 size={24} className="animate-spin text-blue-400" />
        <p className="text-sm">Retrieving document chunks…</p>
      </div>
    );
  }

  if (!response) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <Search size={32} className="text-gray-700" />
        <p className="text-sm">No retrieval yet</p>
        <p className="text-xs">Ask a question about an uploaded PDF</p>
      </div>
    );
  }

  if (response.route !== 'RETRIEVAL') {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <Search size={32} className="text-gray-700" />
        <p className="text-sm">No retrieval for this route</p>
        <p className="text-xs text-gray-700">
          Route was <span className="text-gray-500">{response.route}</span> — retrieval only runs on RETRIEVAL queries
        </p>
      </div>
    );
  }

  if (response.retrieved_sources.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <Search size={32} className="text-gray-700" />
        <p className="text-sm">No chunks retrieved</p>
        <p className="text-xs">Upload a PDF document and try again</p>
      </div>
    );
  }

  return (
    <div className="p-5 space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">
          Retrieved Chunks
        </label>
        <span className="text-xs text-gray-600 bg-gray-800 px-2 py-0.5 rounded-full">
          {response.retrieved_sources.length} results
        </span>
      </div>

      {/* Retrieval note */}
      <div className="p-2.5 rounded-lg bg-blue-500/5 border border-blue-500/15 text-xs text-gray-500">
        <span className="text-blue-400">Cosine Similarity</span> = 1 − cosine distance.
        Range 0–1; higher is more similar. Scores do <em>not</em> guarantee factual correctness.
      </div>

      {/* Chunks */}
      <div className="space-y-3">
        {response.retrieved_sources.map((chunk, i) => (
          <ChunkCard key={chunk.chunk_id} chunk={chunk} index={i} />
        ))}
      </div>
    </div>
  );
}
