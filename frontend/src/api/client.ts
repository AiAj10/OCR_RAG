import axios from "axios";

const BASE = "http://localhost:8000";

const api = axios.create({ baseURL: BASE });

api.interceptors.request.use((config) => {
  const token = localStorage.getItem("token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

api.interceptors.response.use(
  (r) => r,
  (err) => {
    if (err.response?.status === 401) {
      localStorage.removeItem("token");
      window.location.href = "/login";
    }
    return Promise.reject(err);
  }
);

export default api;

// ---- typed helpers ----

export interface LoginResponse {
  token: string;
  username: string;
  role: string;
  allowed_categories: string[];
}

export interface FileEntry {
  name: string;
  path: string;
  size_kb: number;
  indexed: boolean;
}

export interface DocListResponse {
  files: FileEntry[];
  indexed_count: number;
  total_chunks: number;
  indexed_documents: { source_file: string; doc_type: string; total_pages: number }[];
}

export interface IngestResult {
  status: "success" | "skipped" | "error";
  message: string;
  chunks_stored: number;
  error: string;
}

export interface Source {
  file: string;
  category: string;
  page: number | string;
  doc_type: string;
  score: number;
  retrieval_method: string;
  rerank_score: number;
  rrf_score: number;
}

export interface ChunkResult {
  text: string;
  source_file: string;
  category: string;
  page_number: number | string;
  doc_type: string;
  retrieval_method: string;
  rerank_score: number;
  rrf_score: number;
  score: number;
  chunk_index: number;
  total_pages: number;
}

export interface ChatResult {
  response: string;
  chunks: ChunkResult[];
  sources: Source[];
  error: string;
}

export const authApi = {
  login: (username: string, password: string) =>
    api.post<LoginResponse>("/auth/login", { username, password }).then((r) => r.data),
};

export const categoryApi = {
  list: () => api.get<{ categories: string[] }>("/categories").then((r) => r.data),
};

export const documentApi = {
  list: (category: string) =>
    api.get<DocListResponse>(`/documents/${category}`).then((r) => r.data),
  ingest: (
    file_path: string,
    category: string,
    doc_type: string,
    force_reindex: boolean
  ) =>
    api
      .post<IngestResult>("/ingest", { file_path, category, doc_type, force_reindex })
      .then((r) => r.data),
};

export interface LibraryFile {
  name: string;
  path: string;
  size_kb: number;
  /** "indexed" | "indexing" | "not_indexed" | "error: ..." */
  status: string;
}

export interface OpenDocResult {
  filename: string;
  category: string;
  file_path: string;
  ingest_status: string;
}

export interface DocChatResult {
  response: string;
  chunks: ChunkResult[];
  error: string;
}

export const chatApi = {
  send: (payload: {
    query: string;
    selected_categories: string[];
    doc_type_filter?: string | null;
    conversation_history: { role: string; content: string }[];
  }) => api.post<ChatResult>("/chat", payload).then((r) => r.data),
};

export interface DocumentSummary {
  summary: string | null;
  generated_at: string;
  summary_model: string;
}

export const libraryApi = {
  list: (category: string) =>
    api.get<{ files: LibraryFile[] }>(`/library/${category}`).then((r) => r.data),

  open: (category: string, filename: string) =>
    api.post<OpenDocResult>(`/library/${category}/${encodeURIComponent(filename)}/open`).then((r) => r.data),

  status: (category: string, filename: string) =>
    api.get<{ ingest_status: string }>(`/library/${category}/${encodeURIComponent(filename)}/status`).then((r) => r.data),

  summary: (category: string, filename: string) =>
    api.get<DocumentSummary>(`/library/${category}/${encodeURIComponent(filename)}/summary`).then((r) => r.data),

  /** Returns a blob URL suitable for an <iframe src> */
  previewUrl: (category: string, filename: string): string => {
    const token = localStorage.getItem("token") ?? "";
    return `${BASE}/preview/${category}/${encodeURIComponent(filename)}?token=${token}`;
  },

  chatOnDocument: (payload: {
    query: string;
    file_path: string;
    category: string;
    filename: string;
    conversation_history: { role: string; content: string }[];
  }) => api.post<DocChatResult>("/chat/document", payload).then((r) => r.data),
};
