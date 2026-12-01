import { useState } from 'react';
import { LeftPanel } from './components/layout/LeftPanel';
import { RightPanel } from './components/layout/RightPanel';
import { useChat } from './hooks/useChat';
import { useDocuments } from './hooks/useDocuments';

export default function App() {
  const chat = useChat();
  const docs = useDocuments();

  return (
    <div className="flex h-screen overflow-hidden bg-[#0f1117]">
      {/* Left Panel — 42% width */}
      <div className="flex-shrink-0 w-[42%] min-w-[400px] flex flex-col border-r border-[#1e2232] overflow-hidden">
        <LeftPanel
          chat={chat}
          docs={docs}
        />
      </div>

      {/* Right Panel — remaining width */}
      <div className="flex-1 overflow-hidden">
        <RightPanel
          lastResponse={chat.lastResponse}
          activeTab={chat.activeInspectorTab}
          setActiveTab={chat.setActiveInspectorTab}
          isLoading={chat.isLoading}
        />
      </div>
    </div>
  );
}
