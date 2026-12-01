import { useState, useRef, KeyboardEvent } from 'react';
import { Send, Loader2 } from 'lucide-react';

interface MessageInputProps {
  onSend: (text: string) => void;
  isLoading: boolean;
  disabled: boolean;
}

export function MessageInput({ onSend, isLoading, disabled }: MessageInputProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed || isLoading || disabled) return;
    onSend(trimmed);
    setValue('');
    // Reset height
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleInput = () => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 120)}px`;
    }
  };

  return (
    <div className="p-3">
      <div className="flex items-end gap-2 bg-[#161922] border border-[#1e2232] rounded-xl
                      focus-within:border-blue-500/50 transition-colors">
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          onInput={handleInput}
          placeholder="Ask a question… (Shift+Enter for new line)"
          disabled={isLoading || disabled}
          rows={1}
          className="flex-1 bg-transparent text-sm text-gray-200 placeholder-gray-600
                     py-3 px-3.5 resize-none outline-none min-h-[44px] max-h-[120px]
                     disabled:opacity-50"
        />
        <button
          onClick={handleSend}
          disabled={!value.trim() || isLoading || disabled}
          className="flex-shrink-0 mb-2 mr-2 w-8 h-8 rounded-lg bg-blue-600 hover:bg-blue-500
                     disabled:bg-gray-700 disabled:cursor-not-allowed
                     flex items-center justify-center transition-colors"
        >
          {isLoading ? (
            <Loader2 size={14} className="text-white animate-spin" />
          ) : (
            <Send size={14} className="text-white" />
          )}
        </button>
      </div>
      <p className="text-xs text-gray-700 mt-1.5 px-1">
        Enter to send · Shift+Enter for new line
      </p>
    </div>
  );
}
