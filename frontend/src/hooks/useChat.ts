// GlassBox AI — useChat hook
import { useState, useCallback } from 'react';
// generateId() defined below — no external uuid dependency needed
import type { Message, ChatResponse, InspectorTab } from '../types';
import { sendChat, extractErrorMessage } from '../services/api';

function generateId(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

interface UseChatReturn {
  messages: Message[];
  isLoading: boolean;
  lastResponse: ChatResponse | null;
  activeInspectorTab: InspectorTab;
  setActiveInspectorTab: (tab: InspectorTab) => void;
  sendMessage: (
    query: string,
    topK: number,
    documentIds: string[] | null,
  ) => Promise<void>;
  clearChat: () => void;
  error: string | null;
}

export function useChat(): UseChatReturn {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [lastResponse, setLastResponse] = useState<ChatResponse | null>(null);
  const [activeInspectorTab, setActiveInspectorTab] = useState<InspectorTab>('trace');
  const [error, setError] = useState<string | null>(null);

  const sendMessage = useCallback(
    async (query: string, topK: number, documentIds: string[] | null) => {
      if (!query.trim() || isLoading) return;

      const userMsg: Message = {
        id: generateId(),
        role: 'user',
        content: query.trim(),
        timestamp: new Date(),
      };

      const assistantPlaceholder: Message = {
        id: generateId(),
        role: 'assistant',
        content: '',
        timestamp: new Date(),
        isLoading: true,
      };

      setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
      setIsLoading(true);
      setError(null);

      try {
        const response = await sendChat({
          query: query.trim(),
          top_k: topK,
          document_ids: documentIds,
        });

        setLastResponse(response);

        const assistantMsg: Message = {
          id: assistantPlaceholder.id,
          role: 'assistant',
          content: response.answer,
          timestamp: new Date(),
          chatResponse: response,
          isLoading: false,
        };

        setMessages((prev) =>
          prev.map((m) => (m.id === assistantPlaceholder.id ? assistantMsg : m)),
        );

        // Auto-switch inspector tab based on route
        if (response.route === 'RETRIEVAL') {
          setActiveInspectorTab('trace');
        } else if (response.route === 'CALCULATOR') {
          setActiveInspectorTab('trace');
        } else {
          setActiveInspectorTab('trace');
        }
      } catch (err) {
        const msg = extractErrorMessage(err);
        setError(msg);

        const errorMsg: Message = {
          id: assistantPlaceholder.id,
          role: 'assistant',
          content: `Error: ${msg}`,
          timestamp: new Date(),
          isLoading: false,
        };

        setMessages((prev) =>
          prev.map((m) => (m.id === assistantPlaceholder.id ? errorMsg : m)),
        );
      } finally {
        setIsLoading(false);
      }
    },
    [isLoading],
  );

  const clearChat = useCallback(() => {
    setMessages([]);
    setLastResponse(null);
    setError(null);
  }, []);

  return {
    messages,
    isLoading,
    lastResponse,
    activeInspectorTab,
    setActiveInspectorTab,
    sendMessage,
    clearChat,
    error,
  };
}
