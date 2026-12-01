import { useRef, DragEvent, useState } from 'react';
import { FileUp, Loader2, AlertCircle, CheckCircle, Settings } from 'lucide-react';

interface PDFUploadProps {
  isUploading: boolean;
  uploadProgress: number;
  uploadError: string | null;
  chunkSize: number;
  chunkOverlap: number;
  onChunkSizeChange: (v: number) => void;
  onChunkOverlapChange: (v: number) => void;
  onUpload: (file: File) => void;
}

export function PDFUpload({
  isUploading,
  uploadProgress,
  uploadError,
  chunkSize,
  chunkOverlap,
  onChunkSizeChange,
  onChunkOverlapChange,
  onUpload,
}: PDFUploadProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [lastSuccess, setLastSuccess] = useState(false);

  const handleFile = (file: File) => {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      return;
    }
    setLastSuccess(false);
    onUpload(file);
    setLastSuccess(true);
  };

  const handleDrop = (e: DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const handleDragOver = (e: DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const isOverlapInvalid = chunkOverlap >= chunkSize;

  return (
    <div className="space-y-2">
      {/* Drop zone */}
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={() => setIsDragOver(false)}
        onClick={() => !isUploading && fileInputRef.current?.click()}
        className={`
          relative border-2 border-dashed rounded-xl p-4 cursor-pointer
          flex flex-col items-center gap-2 transition-all duration-150
          ${isDragOver
            ? 'border-blue-500 bg-blue-500/10'
            : 'border-[#1e2232] hover:border-blue-500/50 hover:bg-blue-500/5'
          }
          ${isUploading ? 'pointer-events-none opacity-70' : ''}
        `}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          className="hidden"
          onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
        />

        {isUploading ? (
          <>
            <Loader2 size={20} className="text-blue-400 animate-spin" />
            <p className="text-xs text-gray-400">Uploading and embedding…</p>
            {uploadProgress > 0 && (
              <div className="w-full bg-gray-800 rounded-full h-1">
                <div
                  className="bg-blue-500 h-1 rounded-full transition-all"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            )}
          </>
        ) : (
          <>
            <FileUp size={18} className="text-gray-500" />
            <p className="text-xs text-gray-400 text-center">
              <span className="text-blue-400 font-medium">Click or drop</span> a PDF to upload
            </p>
            <p className="text-xs text-gray-600">Max 20 MB · Text-based PDFs only</p>
          </>
        )}
      </div>

      {/* Error message */}
      {uploadError && (
        <div className="flex items-start gap-2 p-2.5 rounded-lg bg-red-500/10 border border-red-500/20">
          <AlertCircle size={13} className="text-red-400 flex-shrink-0 mt-0.5" />
          <p className="text-xs text-red-400 leading-relaxed">{uploadError}</p>
        </div>
      )}

      {/* Chunk settings toggle */}
      <button
        onClick={() => setShowSettings(!showSettings)}
        className="flex items-center gap-1.5 text-xs text-gray-600 hover:text-gray-400 transition-colors"
      >
        <Settings size={11} />
        Chunk settings
        {isOverlapInvalid && (
          <span className="text-red-400 ml-1">⚠ overlap ≥ chunk size</span>
        )}
      </button>

      {showSettings && (
        <div className="p-3 bg-[#161922] border border-[#1e2232] rounded-lg space-y-3">
          <div>
            <div className="flex justify-between mb-1">
              <label className="text-xs text-gray-500">Chunk size</label>
              <span className="text-xs font-mono text-blue-400">{chunkSize} chars</span>
            </div>
            <input
              type="range"
              min={200}
              max={5000}
              step={100}
              value={chunkSize}
              onChange={(e) => onChunkSizeChange(Number(e.target.value))}
              className="w-full accent-blue-500 h-1"
            />
          </div>
          <div>
            <div className="flex justify-between mb-1">
              <label className="text-xs text-gray-500">Chunk overlap</label>
              <span className={`text-xs font-mono ${isOverlapInvalid ? 'text-red-400' : 'text-blue-400'}`}>
                {chunkOverlap} chars
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={Math.max(chunkSize - 1, 1)}
              step={10}
              value={Math.min(chunkOverlap, chunkSize - 1)}
              onChange={(e) => onChunkOverlapChange(Number(e.target.value))}
              className="w-full accent-blue-500 h-1"
            />
          </div>
        </div>
      )}
    </div>
  );
}
