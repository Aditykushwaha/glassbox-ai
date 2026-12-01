// GlassBox AI — useDocuments hook
import { useState, useCallback, useEffect } from 'react';
import type { DocumentRecord } from '../types';
import { listDocuments, uploadDocument, deleteDocument, extractErrorMessage } from '../services/api';

interface UseDocumentsReturn {
  documents: DocumentRecord[];
  isUploading: boolean;
  uploadProgress: number;
  uploadError: string | null;
  loadError: string | null;
  upload: (file: File, chunkSize: number, chunkOverlap: number) => Promise<void>;
  remove: (documentId: string) => Promise<void>;
  refresh: () => Promise<void>;
}

export function useDocuments(): UseDocumentsReturn {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const docs = await listDocuments();
      setDocuments(docs);
      setLoadError(null);
    } catch (err) {
      setLoadError(extractErrorMessage(err));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const upload = useCallback(
    async (file: File, chunkSize: number, chunkOverlap: number) => {
      setIsUploading(true);
      setUploadError(null);
      setUploadProgress(0);

      try {
        await uploadDocument(file, chunkSize, chunkOverlap, setUploadProgress);
        await refresh();
      } catch (err) {
        setUploadError(extractErrorMessage(err));
      } finally {
        setIsUploading(false);
        setUploadProgress(0);
      }
    },
    [refresh],
  );

  const remove = useCallback(
    async (documentId: string) => {
      try {
        await deleteDocument(documentId);
        await refresh();
      } catch (err) {
        setLoadError(extractErrorMessage(err));
      }
    },
    [refresh],
  );

  return {
    documents,
    isUploading,
    uploadProgress,
    uploadError,
    loadError,
    upload,
    remove,
    refresh,
  };
}
