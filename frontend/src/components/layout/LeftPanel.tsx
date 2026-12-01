import { useState, useRef } from 'react';
import {
  Brain,
  FileText,
  MessageSquare,
  Trash2,
  Upload,
  ChevronDown,
  ChevronUp,
  X,
  FileUp,
  Zap,
  BookOpen,
  Calculator,
} from 'lucide-react';
import type { DocumentRecord } from '../../types';
import { ChatWindow } from '../chat/ChatWindow';
import { MessageInput } from '../chat/MessageInput';
import { PDFUpload } from '../upload/PDFUpload';

interface LeftPanelProps {
  chat: ReturnType<typeof import('../../hooks/useChat').useChat>;
  docs: ReturnType<typeof import('../../hooks/useDocuments').useDocuments>;
}

const SUGGESTED_QUESTIONS = [
  { icon: BookOpen, text: 'Summarise the main topics in the document' },
  { icon: BookOpen, text: 'What are the key concepts discussed on page 2?' },
  { icon: Zap, text: 'What is Retrieval Augmented Generation?' },
  { icon: Calculator, text: 'What is 2^10 + 150?' },
  { icon: MessageSquare, text: 'What is a large language model?' },
];

export function LeftPanel({ chat, docs }: LeftPanelProps) {
  const [showDocs, setShowDocs] = useState(true);
  const [chunkSize, setChunkSize] = useState(1000);
  const [chunkOverlap, setChunkOverlap] = useState(150);
  const [topK] = useState(5);

  const handleSendMessage = (text: string) => {
    const docIds = docs.documents.length > 0 ? null : null; // null = all docs
    chat.sendMessage(text, topK, docIds);
  };

  const handleSuggestedQuestion = (question: string) => {
    handleSendMessage(question);
  };

  return (
    <div className="flex flex-col h-full bg-[#0f1117]">
      {/* Header / Branding */}
      <div className="flex-shrink-0 p-4 border-b border-[#1e2232]">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-blue-500 to-cyan-400 flex items-center justify-center shadow-lg">
            <Brain size={18} className="text-white" />
          </div>
          <div>
            <h1 className="text-base font-semibold text-white tracking-tight">GlassBox AI</h1>
            <p className="text-xs text-gray-500">Explainable Agentic RAG Copilot</p>
          </div>
        </div>
      </div>

      {/* Document Upload Section */}
      <div className="flex-shrink-0 border-b border-[#1e2232]">
        {/* Section header */}
        <button
          className="w-full flex items-center justify-between px-4 py-3 text-sm text-gray-400 hover:text-gray-200 transition-colors"
          onClick={() => setShowDocs(!showDocs)}
        >
          <div className="flex items-center gap-2">
            <FileText size={14} />
            <span className="font-medium">Documents</span>
            {docs.documents.length > 0 && (
              <span className="bg-blue-500/20 text-blue-400 text-xs px-1.5 py-0.5 rounded-full border border-blue-500/30">
                {docs.documents.length}
              </span>
            )}
          </div>
          {showDocs ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>

        {showDocs && (
          <div className="px-3 pb-3 space-y-3">
            {/* Upload area */}
            <PDFUpload
              isUploading={docs.isUploading}
              uploadProgress={docs.uploadProgress}
              uploadError={docs.uploadError}
              chunkSize={chunkSize}
              chunkOverlap={chunkOverlap}
              onChunkSizeChange={setChunkSize}
              onChunkOverlapChange={setChunkOverlap}
              onUpload={(file) => docs.upload(file, chunkSize, chunkOverlap)}
            />

            {/* Document list */}
            {docs.documents.length > 0 && (
              <div className="space-y-1.5">
                {docs.documents.map((doc) => (
                  <DocItem key={doc.document_id} doc={doc} onDelete={docs.remove} />
                ))}
              </div>
            )}

            {docs.loadError && (
              <p className="text-xs text-red-400 bg-red-500/10 rounded-lg px-3 py-2">
                {docs.loadError}
              </p>
            )}
          </div>
        )}
      </div>

      {/* Chat conversation — takes remaining space */}
      <div className="flex-1 overflow-hidden flex flex-col min-h-0">
        {/* Chat header */}
        <div className="flex-shrink-0 flex items-center justify-between px-4 py-2.5 border-b border-[#1e2232]">
          <div className="flex items-center gap-2 text-sm text-gray-400">
            <MessageSquare size={14} />
            <span className="font-medium">Conversation</span>
          </div>
          {chat.messages.length > 0 && (
            <button
              onClick={chat.clearChat}
              className="flex items-center gap-1.5 text-xs text-gray-500 hover:text-red-400 transition-colors"
            >
              <Trash2 size={12} />
              Clear
            </button>
          )}
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto min-h-0">
          <ChatWindow
            messages={chat.messages}
            isLoading={chat.isLoading}
          />

          {/* Suggested questions (shown when empty) */}
          {chat.messages.length === 0 && (
            <div className="p-4 space-y-2">
              <p className="text-xs text-gray-600 font-medium uppercase tracking-wider mb-3">
                Try asking
              </p>
              {SUGGESTED_QUESTIONS.map((q, i) => (
                <button
                  key={i}
                  onClick={() => handleSuggestedQuestion(q.text)}
                  disabled={chat.isLoading}
                  className="w-full flex items-start gap-2.5 text-left p-2.5 rounded-lg
                             bg-[#161922] border border-[#1e2232] hover:border-blue-500/40
                             hover:bg-[#1a1f30] transition-all duration-150 group disabled:opacity-50"
                >
                  <q.icon size={13} className="text-gray-500 group-hover:text-blue-400 mt-0.5 flex-shrink-0 transition-colors" />
                  <span className="text-xs text-gray-400 group-hover:text-gray-200 transition-colors">
                    {q.text}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Message input */}
        <div className="flex-shrink-0 border-t border-[#1e2232]">
          <MessageInput
            onSend={handleSendMessage}
            isLoading={chat.isLoading}
            disabled={false}
          />
        </div>
      </div>
    </div>
  );
}

function DocItem({ doc, onDelete }: { doc: DocumentRecord; onDelete: (id: string) => void }) {
  const [confirming, setConfirming] = useState(false);

  const handleDelete = () => {
    if (confirming) {
      onDelete(doc.document_id);
      setConfirming(false);
    } else {
      setConfirming(true);
      setTimeout(() => setConfirming(false), 3000);
    }
  };

  return (
    <div className="flex items-center gap-2 p-2.5 rounded-lg bg-[#161922] border border-[#1e2232] group">
      <FileText size={13} className="text-blue-400 flex-shrink-0" />
      <div className="flex-1 min-w-0">
        <p className="text-xs font-medium text-gray-300 truncate">{doc.filename}</p>
        <p className="text-xs text-gray-600">
          {doc.page_count}p · {doc.chunk_count} chunks · {doc.chunk_size}ch
        </p>
      </div>
      <button
        onClick={handleDelete}
        className={`flex-shrink-0 p-1 rounded transition-colors ${
          confirming
            ? 'text-red-400 bg-red-500/20'
            : 'text-gray-600 hover:text-red-400 opacity-0 group-hover:opacity-100'
        }`}
        title={confirming ? 'Click again to confirm deletion' : 'Delete document'}
      >
        {confirming ? <X size={12} /> : <Trash2 size={12} />}
      </button>
    </div>
  );
}
