import type { ChatResponse, EvaluationStatus } from '../../types';
import { ShieldCheck, ShieldAlert, ShieldX, AlertCircle, Loader2, CheckCircle, XCircle } from 'lucide-react';

interface Props {
  response: ChatResponse | null;
  isLoading: boolean;
}

const STATUS_CONFIG: Record<
  EvaluationStatus,
  { icon: React.ComponentType<any>; color: string; bg: string; border: string; description: string }
> = {
  Grounded: {
    icon: ShieldCheck,
    color: 'text-emerald-400',
    bg: 'bg-emerald-500/10',
    border: 'border-emerald-500/25',
    description: 'Answer is well-supported by retrieved evidence (score 4–5)',
  },
  'Partially Grounded': {
    icon: ShieldAlert,
    color: 'text-yellow-400',
    bg: 'bg-yellow-500/10',
    border: 'border-yellow-500/25',
    description: 'Some claims supported, others lack evidence (score 2–3)',
  },
  Unsupported: {
    icon: ShieldX,
    color: 'text-red-400',
    bg: 'bg-red-500/10',
    border: 'border-red-500/25',
    description: 'Answer not supported by retrieved document content (score 1)',
  },
  'Evaluation Unavailable': {
    icon: AlertCircle,
    color: 'text-gray-400',
    bg: 'bg-gray-500/10',
    border: 'border-gray-500/25',
    description: 'Evaluator failed — API error, rate limit, or unexpected output',
  },
};

function ScoreDots({ score }: { score: number | null }) {
  if (score === null) {
    return <span className="text-xs text-gray-600 font-mono">N/A</span>;
  }
  return (
    <div className="flex items-center gap-1">
      {[1, 2, 3, 4, 5].map((n) => (
        <div
          key={n}
          className={`w-3 h-3 rounded-full border ${
            n <= score
              ? score >= 4
                ? 'bg-emerald-500 border-emerald-500'
                : score >= 2
                ? 'bg-yellow-500 border-yellow-500'
                : 'bg-red-500 border-red-500'
              : 'bg-transparent border-gray-700'
          }`}
        />
      ))}
      <span className="text-xs text-gray-400 font-mono ml-1">{score}/5</span>
    </div>
  );
}

export function EvaluationPanel({ response, isLoading }: Props) {
  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-3 text-gray-500">
        <Loader2 size={24} className="animate-spin text-blue-400" />
        <p className="text-sm">Evaluating grounding…</p>
        <p className="text-xs text-gray-600">LLM-as-Judge comparing answer to evidence</p>
      </div>
    );
  }

  if (!response) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <ShieldCheck size={32} className="text-gray-700" />
        <p className="text-sm">No evaluation yet</p>
        <p className="text-xs">Only available for RETRIEVAL queries</p>
      </div>
    );
  }

  if (response.route !== 'RETRIEVAL') {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <ShieldCheck size={32} className="text-gray-700" />
        <p className="text-sm">No evaluation for {response.route}</p>
        <p className="text-xs text-gray-700">Grounding evaluation only applies to document retrieval queries</p>
      </div>
    );
  }

  if (!response.evaluation) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <AlertCircle size={32} className="text-gray-700" />
        <p className="text-sm">Evaluation not available</p>
      </div>
    );
  }

  const { evaluation } = response;
  const cfg = STATUS_CONFIG[evaluation.status as EvaluationStatus] ?? STATUS_CONFIG['Evaluation Unavailable'];
  const StatusIcon = cfg.icon;

  return (
    <div className="p-5 space-y-5">
      {/* Disclaimer */}
      <div className="p-2.5 rounded-lg bg-yellow-500/5 border border-yellow-500/15 text-xs text-gray-500">
        <span className="text-yellow-400 font-medium">Automated Evaluation</span> — This is an LLM-as-Judge assessment,
        not a guarantee of factual correctness. High similarity scores are{' '}
        <span className="underline">not</span> used as evidence.
      </div>

      {/* Status + score */}
      <div className={`p-4 rounded-xl border ${cfg.bg} ${cfg.border}`}>
        <div className="flex items-start gap-3">
          <StatusIcon size={22} className={`${cfg.color} flex-shrink-0 mt-0.5`} />
          <div className="flex-1">
            <div className="flex items-center justify-between">
              <span className={`text-base font-semibold ${cfg.color}`}>{evaluation.status}</span>
              <ScoreDots score={evaluation.score} />
            </div>
            <p className="text-xs text-gray-500 mt-1">{cfg.description}</p>
          </div>
        </div>
      </div>

      {/* Reason */}
      {evaluation.reason && (
        <div>
          <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">Evaluator Reasoning</label>
          <div className="mt-2 p-3 rounded-lg bg-[#161922] border border-[#1e2232]">
            <p className="text-sm text-gray-300 leading-relaxed">{evaluation.reason}</p>
          </div>
        </div>
      )}

      {/* Supported claims */}
      {evaluation.supported_claims.length > 0 && (
        <div>
          <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">
            Supported Claims ({evaluation.supported_claims.length})
          </label>
          <ul className="mt-2 space-y-1.5">
            {evaluation.supported_claims.map((claim, i) => (
              <li key={i} className="flex items-start gap-2 text-sm text-gray-300">
                <CheckCircle size={13} className="text-emerald-400 flex-shrink-0 mt-0.5" />
                <span>{claim}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Unsupported claims */}
      {evaluation.unsupported_claims.length > 0 && (
        <div>
          <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">
            Unsupported Claims ({evaluation.unsupported_claims.length})
          </label>
          <ul className="mt-2 space-y-1.5">
            {evaluation.unsupported_claims.map((claim, i) => (
              <li key={i} className="flex items-start gap-2 text-sm text-gray-300">
                <XCircle size={13} className="text-red-400 flex-shrink-0 mt-0.5" />
                <span>{claim}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Citation IDs */}
      {evaluation.citation_ids.length > 0 && (
        <div>
          <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">Evidence Citations</label>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {evaluation.citation_ids.map((id) => (
              <span
                key={id}
                className="text-xs font-mono text-blue-400 bg-blue-500/10 border border-blue-500/20 px-2 py-0.5 rounded"
              >
                {id}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
