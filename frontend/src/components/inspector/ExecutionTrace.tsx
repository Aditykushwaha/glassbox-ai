import type { ChatResponse, RoutingMethod } from '../../types';
import { GitBranch, Cpu, CheckCircle, Loader2 } from 'lucide-react';

interface Props {
  response: ChatResponse | null;
  isLoading: boolean;
}

const ROUTE_META: Record<string, { color: string; bg: string; border: string; label: string }> = {
  RETRIEVAL: { color: 'text-blue-400', bg: 'bg-blue-500/10', border: 'border-blue-500/30', label: 'Document Retrieval' },
  CALCULATOR: { color: 'text-purple-400', bg: 'bg-purple-500/10', border: 'border-purple-500/30', label: 'Calculator' },
  DIRECT: { color: 'text-green-400', bg: 'bg-green-500/10', border: 'border-green-500/30', label: 'Direct Response' },
};

const TOOL_DESCRIPTIONS: Record<string, string> = {
  retrieve_documents: 'Embedded query → searched ChromaDB → returned top-k chunks',
  answer_generation: 'LLM generated grounded answer from retrieved chunks',
  grounding_evaluation: 'LLM-as-Judge evaluated answer against evidence',
  calculator: 'AST-safe arithmetic evaluator executed expression',
  direct_response: 'LLM generated conversational response',
};

const ROUTING_METHOD_LABELS: Record<RoutingMethod, string> = {
  deterministic: 'Deterministic fast-path',
  llm: 'LLM-based routing',
  fallback: 'Fallback routing',
};

function getRoutingMethod(response: ChatResponse): RoutingMethod {
  if (response.routing_method) {
    return response.routing_method;
  }
  const reason = response.route_reason ?? '';
  if (
    reason.startsWith('Local intent detection') ||
    reason.startsWith('Explicit document filter')
  ) {
    return 'deterministic';
  }
  if (
    reason.startsWith('Classifier unavailable') ||
    reason.startsWith('Classifier returned') ||
    reason.startsWith('Defaulting to')
  ) {
    return 'fallback';
  }
  return 'llm';
}

function getToolDescription(tool: string, response: ChatResponse): string {
  if (tool === 'classify_query') {
    const method = getRoutingMethod(response);
    if (method === 'deterministic') {
      return 'Deterministic fast-path matched intent and selected route (skipped LLM)';
    }
    if (method === 'fallback') {
      return 'LLM classifier unavailable or invalid; applied fallback route';
    }
    return 'LLM classified query and selected route';
  }
  return TOOL_DESCRIPTIONS[tool] ?? 'Executed successfully';
}

export function ExecutionTrace({ response, isLoading }: Props) {
  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-3 text-gray-500">
        <Loader2 size={24} className="animate-spin text-blue-400" />
        <p className="text-sm">Agent pipeline running…</p>
        <p className="text-xs text-gray-600">Classify → Route → Execute → Evaluate</p>
      </div>
    );
  }

  if (!response) {
    return (
      <div className="flex flex-col items-center justify-center h-48 gap-2 text-gray-600">
        <GitBranch size={32} className="text-gray-700" />
        <p className="text-sm">No execution yet</p>
        <p className="text-xs">Send a message to see the agent trace</p>
      </div>
    );
  }

  const meta = ROUTE_META[response.route] ?? ROUTE_META.DIRECT;
  const routingMethod = getRoutingMethod(response);

  return (
    <div className="p-5 space-y-5">
      {/* Route badge */}
      <div>
        <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">Selected Route</label>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <div className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border ${meta.bg} ${meta.border}`}>
            <GitBranch size={13} className={meta.color} />
            <span className={`text-sm font-semibold ${meta.color}`}>{response.route}</span>
            <span className="text-xs text-gray-500">— {meta.label}</span>
          </div>
          <span className="text-xs font-mono px-2.5 py-1.5 rounded-lg bg-[#161922] border border-[#1e2232] text-gray-400">
            {ROUTING_METHOD_LABELS[routingMethod]}
          </span>
        </div>
      </div>

      {/* Routing explanation */}
      {response.route_reason && (
        <div>
          <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">Routing Explanation</label>
          <div className="mt-2 p-3 rounded-lg bg-[#161922] border border-[#1e2232]">
            <p className="text-sm text-gray-300 leading-relaxed">{response.route_reason}</p>
          </div>
        </div>
      )}

      {/* Tools executed */}
      <div>
        <label className="text-xs text-gray-600 font-medium uppercase tracking-wider">Agent Workflow Steps</label>
        <div className="mt-2 space-y-1">
          {response.tools_called.map((tool, i) => (
            <div key={`${tool}-${i}`} className="flex items-start gap-3">
              <div className="flex flex-col items-center pt-1">
                <div className="w-5 h-5 rounded-full bg-blue-500/20 border border-blue-500/40 flex items-center justify-center flex-shrink-0">
                  <span className="text-xs text-blue-400 font-mono">{i + 1}</span>
                </div>
                {i < response.tools_called.length - 1 && (
                  <div className="w-px h-5 bg-[#1e2232] mt-1" />
                )}
              </div>
              <div className="flex-1 pb-3">
                <div className="flex items-center gap-2">
                  <Cpu size={12} className="text-gray-500" />
                  <span className="text-sm font-mono text-gray-200">{tool}</span>
                  <CheckCircle size={12} className="text-emerald-400 ml-auto" />
                </div>
                <p className="text-xs text-gray-600 mt-0.5 ml-4">
                  {getToolDescription(tool, response)}
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Summary footer */}
      <div className="p-3 rounded-lg bg-[#161922] border border-[#1e2232]">
        <div className="flex items-center gap-2 text-xs text-gray-500">
          <CheckCircle size={12} className="text-emerald-400" />
          <span>
            Pipeline complete — {response.tools_called.length} nodes in{' '}
            <span className="text-gray-300 font-mono">{response.latency.total_ms.toFixed(0)}ms</span>
          </span>
        </div>
      </div>
    </div>
  );
}
