import type { ChatResponse, InspectorTab } from '../../types';
import { ExecutionTrace } from './ExecutionTrace';
import { RetrievedContext } from './RetrievedContext';
import { EvaluationPanel } from './EvaluationPanel';
import { PerformancePanel } from './PerformancePanel';
import { Activity, FileSearch, ShieldCheck, Gauge } from 'lucide-react';

interface InspectorPanelProps {
  response: ChatResponse | null;
  activeTab: InspectorTab;
  setActiveTab: (tab: InspectorTab) => void;
  isLoading: boolean;
}

const TABS: { id: InspectorTab; label: string; icon: React.ComponentType<any> }[] = [
  { id: 'trace', label: 'Execution Trace', icon: Activity },
  { id: 'context', label: 'Retrieved Context', icon: FileSearch },
  { id: 'evaluation', label: 'Evaluation', icon: ShieldCheck },
  { id: 'performance', label: 'Performance', icon: Gauge },
];

export function InspectorPanel({ response, activeTab, setActiveTab, isLoading }: InspectorPanelProps) {
  return (
    <div className="flex flex-col h-full">
      {/* Tabs */}
      <div className="flex-shrink-0 flex border-b border-[#1e2232] px-4">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-1.5 px-3 py-3 text-xs font-medium
                          transition-colors whitespace-nowrap
                          ${isActive ? 'tab-active' : 'tab-inactive'}`}
            >
              <Icon size={12} />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      <div className="flex-1 overflow-y-auto">
        {activeTab === 'trace' && (
          <ExecutionTrace response={response} isLoading={isLoading} />
        )}
        {activeTab === 'context' && (
          <RetrievedContext response={response} isLoading={isLoading} />
        )}
        {activeTab === 'evaluation' && (
          <EvaluationPanel response={response} isLoading={isLoading} />
        )}
        {activeTab === 'performance' && (
          <PerformancePanel response={response} isLoading={isLoading} />
        )}
      </div>
    </div>
  );
}
