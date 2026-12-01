import { Brain, User, Loader2 } from 'lucide-react';
import type { Message } from '../../types';

interface MessageBubbleProps {
  message: Message;
}

const ROUTE_COLORS: Record<string, string> = {
  RETRIEVAL: 'text-blue-400',
  CALCULATOR: 'text-purple-400',
  DIRECT: 'text-green-400',
};

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="flex justify-end gap-2.5 items-start">
        <div className="max-w-[85%] bg-blue-600/20 border border-blue-500/30 rounded-2xl rounded-tr-sm px-3.5 py-2.5">
          <p className="text-sm text-gray-100 leading-relaxed whitespace-pre-wrap">
            {message.content}
          </p>
        </div>
        <div className="w-7 h-7 rounded-full bg-blue-500/20 border border-blue-500/30 flex items-center justify-center flex-shrink-0 mt-0.5">
          <User size={13} className="text-blue-400" />
        </div>
      </div>
    );
  }

  // Assistant message
  if (message.isLoading) {
    return (
      <div className="flex gap-2.5 items-start">
        <div className="w-7 h-7 rounded-full bg-cyan-500/20 border border-cyan-500/30 flex items-center justify-center flex-shrink-0 mt-0.5">
          <Brain size={13} className="text-cyan-400" />
        </div>
        <div className="flex-1 bg-[#161922] border border-[#1e2232] rounded-2xl rounded-tl-sm px-3.5 py-3">
          <div className="flex items-center gap-2 text-xs text-gray-500">
            <Loader2 size={12} className="animate-spin text-cyan-400" />
            <span>Running agent pipeline…</span>
          </div>
        </div>
      </div>
    );
  }

  const response = message.chatResponse;
  const route = response?.route;
  const routeColor = route ? ROUTE_COLORS[route] : '';

  return (
    <div className="flex gap-2.5 items-start">
      <div className="w-7 h-7 rounded-full bg-cyan-500/20 border border-cyan-500/30 flex items-center justify-center flex-shrink-0 mt-0.5">
        <Brain size={13} className="text-cyan-400" />
      </div>
      <div className="flex-1 min-w-0">
        <div className="bg-[#161922] border border-[#1e2232] rounded-2xl rounded-tl-sm px-3.5 py-3">
          {/* Route badge */}
          {route && (
            <div className="flex items-center gap-1.5 mb-2.5">
              <span className={`text-xs font-mono font-medium ${routeColor}`}>
                {route}
              </span>
              {response?.evaluation && (
                <EvalBadge status={response.evaluation.status} score={response.evaluation.score} />
              )}
            </div>
          )}

          {/* Answer text */}
          <div className="text-sm text-gray-200 leading-relaxed whitespace-pre-wrap">
            {message.content}
          </div>

          {/* Source references */}
          {response?.retrieved_sources && response.retrieved_sources.length > 0 && (
            <div className="mt-3 pt-3 border-t border-[#1e2232]">
              <p className="text-xs text-gray-600 font-medium mb-1.5">Sources</p>
              <div className="flex flex-wrap gap-1.5">
                {response.retrieved_sources.slice(0, 3).map((src) => (
                  <span
                    key={src.chunk_id}
                    className="text-xs font-mono text-gray-500 bg-gray-800/50 px-2 py-0.5 rounded"
                  >
                    {src.filename} p.{src.page_number}
                  </span>
                ))}
                {response.retrieved_sources.length > 3 && (
                  <span className="text-xs text-gray-600">
                    +{response.retrieved_sources.length - 3} more
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Timestamp */}
          <div className="mt-2 text-xs text-gray-700">
            {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </div>
        </div>
      </div>
    </div>
  );
}

function EvalBadge({ status, score }: { status: string; score: number | null }) {
  const styles: Record<string, string> = {
    'Grounded': 'status-grounded',
    'Partially Grounded': 'status-partial',
    'Unsupported': 'status-unsupported',
    'Evaluation Unavailable': 'status-unavailable',
  };
  const cls = styles[status] ?? 'status-unavailable';
  return (
    <span className={`text-xs px-1.5 py-0.5 rounded-full ${cls}`}>
      {score !== null ? `${score}/5 · ` : ''}{status}
    </span>
  );
}
