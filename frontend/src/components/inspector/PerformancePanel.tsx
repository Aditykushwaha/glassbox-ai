import type { ChatResponse } from '../../types';
import { Gauge, Loader2, Zap } from 'lucide-react';

interface Props {
  response: ChatResponse | null;
  isLoading: boolean;
}

function LatencyBar({ value, max, color }: { value: number; max: number; color: string }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div className="h-1.5 bg-gray-800 rounded-full overflow-hidden">
      <div
        className={`h-full rounded-full transition-all duration-500 ${color}`}
        style={{ width: `${pct}%` }}
      />
    </div>
  );
}

function MetricRow({
  label,
  value,
  max,
  color,
  note,
}: {
  label: string;
  value: number;
  max: number;
  color: string;
  note?: string;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-sm text-gray-400">{label}</span>
        <div className="text-right">
          <span className="text-sm font-mono text-gray-200">{value.toFixed(0)}</span>
          <span className="text-xs text-gray-600 ml-1">ms</span>
        </div>
      </div>
      <LatencyBar value={value} max={max} color={color} />
      {note && <p className="text-xs text-gray-700">{note}</p>}
    </div>
  );
}

export function PerformancePanel({ response, isLoading }: Props) {
  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-3 text-gray-500">
        <Loader2 size={24} className="animate-spin text-blue-400" />
        <p className="text-sm">Measuring latency…</p>
      </div>
    );
  }

  if (!response) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <Gauge size={32} className="text-gray-700" />
        <p className="text-sm">No performance data yet</p>
        <p className="text-xs">Send a message to see latency metrics</p>
      </div>
    );
  }

  const { latency, route } = response;
  const totalMs = latency.total_ms;

  const metrics = [
    {
      label: 'Retrieval',
      value: latency.retrieval_ms,
      color: 'bg-blue-500',
      note: route === 'RETRIEVAL' ? 'Embedding query + ChromaDB similarity search' : 'N/A — not a retrieval query',
    },
    {
      label: 'Generation',
      value: latency.generation_ms,
      color: 'bg-cyan-500',
      note:
        route === 'CALCULATOR'
          ? 'N/A — answered deterministically by calculator'
          : 'LLM answer generation (Gemini API)',
    },
    {
      label: 'Evaluation',
      value: latency.evaluation_ms,
      color: 'bg-purple-500',
      note: route === 'RETRIEVAL' ? 'LLM-as-Judge grounding evaluation' : 'N/A — evaluation only on RETRIEVAL',
    },
    {
      label: 'Total (wall clock)',
      value: totalMs,
      color: 'bg-gradient-to-r from-blue-500 to-purple-500',
      note: 'Measured with monotonic timer — includes routing and pipeline overhead',
    },
  ];

  return (
    <div className="p-5 space-y-5">
      {/* Total hero */}
      <div className="p-4 rounded-xl bg-gradient-to-br from-blue-500/10 to-purple-500/10 border border-blue-500/20">
        <div className="flex items-center gap-3">
          <Zap size={20} className="text-yellow-400" />
          <div>
            <p className="text-xs text-gray-500">Total Response Time</p>
            <p className="text-2xl font-mono font-bold text-white">
              {totalMs < 1000
                ? `${totalMs.toFixed(0)}ms`
                : `${(totalMs / 1000).toFixed(2)}s`}
            </p>
          </div>
          <div className="ml-auto text-right">
            <p className="text-xs text-gray-600">Route</p>
            <p className="text-sm font-mono text-gray-300">{route}</p>
          </div>
        </div>
      </div>

      {/* Breakdown */}
      <div>
        <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">Latency Breakdown</label>
        <div className="mt-3 space-y-4">
          {metrics.map((m) => (
            <MetricRow key={m.label} {...m} max={totalMs || 1} />
          ))}
        </div>
      </div>

      {/* Note about measurement */}
      <div className="p-3 rounded-lg bg-[#161922] border border-[#1e2232] text-xs text-gray-600">
        All times measured using Python's <code className="text-gray-400">time.monotonic()</code> on the backend.
        Values are actual wall-clock durations — not estimates or mocked.
      </div>
    </div>
  );
}
