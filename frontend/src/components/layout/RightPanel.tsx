import type { ChatResponse, InspectorTab } from '../../types';
import { InspectorPanel } from '../inspector/InspectorPanel';
import { Eye, Loader2 } from 'lucide-react';

interface RightPanelProps {
  lastResponse: ChatResponse | null;
  activeTab: InspectorTab;
  setActiveTab: (tab: InspectorTab) => void;
  isLoading: boolean;
}

export function RightPanel({ lastResponse, activeTab, setActiveTab, isLoading }: RightPanelProps) {
  return (
    <div className="flex flex-col h-full bg-[#0d0f17]">
      {/* Panel header */}
      <div className="flex-shrink-0 flex items-center gap-3 px-5 py-4 border-b border-[#1e2232]">
        <div className="flex items-center gap-2">
          <Eye size={16} className="text-cyan-400" />
          <h2 className="text-sm font-semibold text-white">Under the Hood</h2>
        </div>
        <span className="text-xs text-gray-600 font-mono">execution inspector</span>
        {isLoading && (
          <div className="ml-auto flex items-center gap-1.5 text-xs text-blue-400">
            <Loader2 size={12} className="animate-spin" />
            <span>Running agent…</span>
          </div>
        )}
        {!isLoading && lastResponse && (
          <div className="ml-auto">
            <RouteBadge route={lastResponse.route} />
          </div>
        )}
      </div>

      {/* Inspector panel content */}
      <div className="flex-1 overflow-hidden">
        <InspectorPanel
          response={lastResponse}
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          isLoading={isLoading}
        />
      </div>
    </div>
  );
}

function RouteBadge({ route }: { route: string }) {
  const styles: Record<string, string> = {
    RETRIEVAL: 'badge-retrieval',
    CALCULATOR: 'badge-calculator',
    DIRECT: 'badge-direct',
  };
  return (
    <span className={`text-xs font-mono px-2 py-0.5 rounded-full ${styles[route] ?? 'badge-direct'}`}>
      {route}
    </span>
  );
}
