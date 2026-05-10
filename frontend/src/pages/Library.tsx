import { useState, useEffect, useRef, useCallback } from "react";
import {
  ArrowLeft, FileText, Send, RefreshCw,
  CheckCircle, Clock, AlertCircle, File,
  ChevronDown, Layers, Database, Hash, Sparkles, Eye,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { libraryApi } from "../api/client";
import type { LibraryFile, ChunkResult } from "../api/client";

// ------------------------------------------------------------------
// Relevance label (rank-position based)
// ------------------------------------------------------------------
function relevanceLabel(index: number, total: number) {
  const pct = total <= 1 ? 0 : index / (total - 1);
  if (pct < 0.34) return { label: "High",   cls: "text-green-400 bg-green-900/30 border-green-800" };
  if (pct < 0.67) return { label: "Medium", cls: "text-yellow-400 bg-yellow-900/30 border-yellow-800" };
  return               { label: "Low",    cls: "text-gray-400 bg-gray-800 border-gray-700" };
}

const METHOD_ICON: Record<string, React.ReactNode> = {
  hybrid:  <Layers size={9} />,
  dense:   <Database size={9} />,
  bm25:    <Hash size={9} />,
};
const METHOD_CLS: Record<string, string> = {
  hybrid:  "bg-purple-900/40 text-purple-300 border-purple-700",
  dense:   "bg-blue-900/40 text-blue-300 border-blue-700",
  bm25:    "bg-teal-900/40 text-teal-300 border-teal-700",
};

// ------------------------------------------------------------------
// Status badge for file list
// ------------------------------------------------------------------
function StatusBadge({ status }: { status: string }) {
  if (status === "indexed")
    return (
      <span className="flex items-center gap-1 text-green-400 text-xs">
        <CheckCircle size={12} /> Indexed
      </span>
    );
  if (status === "indexing")
    return (
      <span className="flex items-center gap-1 text-orange-400 text-xs animate-pulse">
        <RefreshCw size={12} className="animate-spin" /> Indexing…
      </span>
    );
  if (status.startsWith("error"))
    return (
      <span className="flex items-center gap-1 text-red-400 text-xs" title={status}>
        <AlertCircle size={12} /> Error
      </span>
    );
  return (
    <span className="flex items-center gap-1 text-gray-500 text-xs">
      <Clock size={12} /> Not indexed
    </span>
  );
}

// ------------------------------------------------------------------
// Chunk card (evidence panel in split view)
// ------------------------------------------------------------------
function ChunkCard({ chunk, index, total }: { chunk: ChunkResult; index: number; total: number }) {
  const [expanded, setExpanded] = useState(false);
  const rel = relevanceLabel(index, total);
  const preview = chunk.text.slice(0, 200);

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg overflow-hidden text-xs mb-2">
      <div className="px-3 py-2 border-b border-gray-800 space-y-1">
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="font-mono text-gray-600">#{index + 1}</span>
          <span className={`px-1.5 py-0.5 rounded border text-xs ${rel.cls}`}>
            {rel.label} relevance
          </span>
          {METHOD_ICON[chunk.retrieval_method] && (
            <span className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-xs ${METHOD_CLS[chunk.retrieval_method] ?? ""}`}>
              {METHOD_ICON[chunk.retrieval_method]}
              {chunk.retrieval_method === "bm25" ? "Keyword" : chunk.retrieval_method === "dense" ? "Semantic" : "Hybrid"}
            </span>
          )}
        </div>
        <p className="text-gray-500">Page {chunk.page_number}</p>
      </div>
      <div className="px-3 py-2">
        <p className="text-gray-400 leading-relaxed whitespace-pre-wrap">
          {expanded ? chunk.text : preview}
          {chunk.text.length > 200 && !expanded && <span className="text-gray-600">…</span>}
        </p>
        {chunk.text.length > 200 && (
          <button
            onClick={() => setExpanded(!expanded)}
            className="mt-1 text-orange-400 hover:text-orange-300 transition-colors text-xs"
          >
            {expanded ? "Show less" : "Show full text"}
          </button>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// Document chat panel (left side of split view)
// ------------------------------------------------------------------
interface DocMessage {
  role: "user" | "assistant";
  content: string;
  chunks?: ChunkResult[];
  error?: string;
}

function DocumentChat({
  file_path, category, filename,
  ingestStatus,
}: {
  file_path: string;
  category: string;
  filename: string;
  ingestStatus: string;
}) {
  const [messages, setMessages] = useState<DocMessage[]>([]);
  const [chunks, setChunks] = useState<ChunkResult[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const ready = ingestStatus === "indexed";

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Reset when document changes
  useEffect(() => {
    setMessages([]);
    setChunks([]);
  }, [file_path]);

  const send = async () => {
    const q = input.trim();
    if (!q || loading || !ready) return;

    const userMsg: DocMessage = { role: "user", content: q };
    const next = [...messages, userMsg];
    setMessages(next);
    setInput("");
    setLoading(true);
    setChunks([]);

    const history = next.slice(-10, -1).map((m) => ({ role: m.role, content: m.content }));

    try {
      const res = await libraryApi.chatOnDocument({
        query: q, file_path, category, filename,
        conversation_history: history,
      });
      setChunks(res.chunks ?? []);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: res.response, chunks: res.chunks, error: res.error || undefined },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "Request failed. Check the API server.", error: "request_failed" },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  };

  return (
    <div className="flex flex-col h-full overflow-hidden">

      {/* Chat header */}
      <div className="flex-shrink-0 px-4 py-3 border-b border-gray-800 bg-gray-900">
        <p className="text-sm font-medium text-white truncate" title={filename}>
          {filename}
        </p>
        <p className="text-xs text-gray-500 mt-0.5">Ask questions about this document</p>
      </div>

      {/* Evidence / chunks (shown after each answer) */}
      {chunks.length > 0 && (
        <div className="flex-shrink-0 border-b border-gray-800 bg-gray-950 max-h-52 overflow-y-auto p-3">
          <p className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-2">
            Evidence — {chunks.length} chunk{chunks.length > 1 ? "s" : ""}
          </p>
          {chunks.map((c, i) => (
            <ChunkCard key={i} chunk={c} index={i} total={chunks.length} />
          ))}
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-4">
        {messages.length === 0 && !loading && (
          <div className="flex flex-col items-center justify-center h-full text-center py-8">
            <FileText size={28} className="text-gray-700 mb-3" />
            {ready ? (
              <>
                <p className="text-gray-500 text-sm">Ask a question about this document.</p>
                <div className="mt-4 space-y-2 w-full">
                  {["Summarise this document", "What are the key dates or deadlines?", "List all parties mentioned"].map((q) => (
                    <button key={q} onClick={() => { setInput(q); textareaRef.current?.focus(); }}
                      className="w-full text-left bg-gray-900 hover:bg-gray-800 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-400 transition-colors">
                      {q}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <p className="text-gray-600 text-sm">
                {ingestStatus === "indexing"
                  ? "Indexing in progress — chat will be available shortly."
                  : "Document is not indexed yet."}
              </p>
            )}
          </div>
        )}

        {messages.map((msg, i) => (
          <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
            <div
              className={`max-w-full rounded-xl px-3 py-2.5 text-sm leading-relaxed whitespace-pre-wrap ${
                msg.role === "user"
                  ? "bg-orange-600 text-white rounded-tr-sm"
                  : msg.error
                  ? "bg-red-900/30 border border-red-800 text-red-300 rounded-tl-sm"
                  : "bg-gray-800 text-gray-100 rounded-tl-sm"
              }`}
            >
              {msg.content}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex justify-start">
            <div className="bg-gray-800 rounded-xl rounded-tl-sm px-3 py-2.5 flex items-center gap-2">
              {[0, 1, 2].map((i) => (
                <span key={i} className="w-1.5 h-1.5 bg-orange-400 rounded-full animate-bounce"
                  style={{ animationDelay: `${i * 0.15}s` }} />
              ))}
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="flex-shrink-0 border-t border-gray-800 px-3 py-3 bg-gray-950">
        <div className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKey}
            disabled={!ready}
            placeholder={ready ? "Ask about this document…" : ingestStatus === "indexing" ? "Indexing in progress…" : "Not indexed yet"}
            className="flex-1 bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-white text-sm placeholder-gray-600 focus:outline-none focus:ring-2 focus:ring-orange-500 resize-none disabled:opacity-40"
          />
          <button
            onClick={send}
            disabled={!input.trim() || loading || !ready}
            className="bg-orange-600 hover:bg-orange-500 disabled:opacity-40 disabled:cursor-not-allowed text-white p-2.5 rounded-lg transition-colors"
          >
            <Send size={16} />
          </button>
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// Lightweight markdown renderer for Claude-generated summaries.
// Handles **Section:** headers, bullet lines, and paragraphs.
// ------------------------------------------------------------------
function MarkdownSummary({ text }: { text: string }) {
  const lines = text.split("\n");
  return (
    <div className="space-y-1.5 text-sm leading-relaxed">
      {lines.map((line, i) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={i} className="h-1.5" />;

        // **Section header:** value
        const headerMatch = trimmed.match(/^\*\*([^*]+?):\*\*\s*(.*)$/);
        if (headerMatch) {
          return (
            <div key={i} className="flex flex-wrap gap-2">
              <span className="font-semibold text-orange-400">{headerMatch[1]}:</span>
              <span className="text-gray-200">{headerMatch[2]}</span>
            </div>
          );
        }

        // Bullet list
        if (trimmed.match(/^[-*•]\s+/)) {
          return (
            <div key={i} className="flex gap-2 ml-3">
              <span className="text-orange-500 mt-0.5">•</span>
              <span className="text-gray-300">{trimmed.replace(/^[-*•]\s+/, "")}</span>
            </div>
          );
        }

        return <div key={i} className="text-gray-300">{trimmed}</div>;
      })}
    </div>
  );
}


// ------------------------------------------------------------------
// PreviewPane — tabs for "Summary" and "PDF Preview"
// ------------------------------------------------------------------
type PreviewTab = "summary" | "preview";

function PreviewPane({
  category, filename, ingestStatus, previewUrl,
}: {
  category: string;
  filename: string;
  ingestStatus: string;
  previewUrl: string;
}) {
  const [tab, setTab] = useState<PreviewTab>("preview");
  const [summary, setSummary] = useState<string | null>(null);
  const [generatedAt, setGeneratedAt] = useState<string>("");
  const [loading, setLoading] = useState(false);

  // Reset whenever the document changes
  useEffect(() => {
    setSummary(null);
    setGeneratedAt("");
    setTab("preview");
  }, [category, filename]);

  // Fetch summary when document becomes indexed
  useEffect(() => {
    if (ingestStatus !== "indexed") return;
    let alive = true;
    setLoading(true);
    libraryApi.summary(category, filename)
      .then((res) => {
        if (!alive) return;
        setSummary(res.summary);
        setGeneratedAt(res.generated_at || "");
        // Auto-switch to summary tab once it's available
        if (res.summary) setTab("summary");
      })
      .catch(() => { if (alive) setSummary(null); })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [ingestStatus, category, filename]);

  const summaryAvailable = summary !== null && summary.length > 0;

  return (
    <div className="flex flex-col h-full overflow-hidden bg-gray-950">

      {/* Tab strip */}
      <div className="flex-shrink-0 flex border-b border-gray-800 bg-gray-900">
        <button
          onClick={() => setTab("summary")}
          className={`flex items-center gap-1.5 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
            tab === "summary"
              ? "text-orange-400 border-orange-500"
              : "text-gray-500 border-transparent hover:text-gray-300"
          }`}
          disabled={!summaryAvailable && !loading && ingestStatus !== "indexing"}
        >
          <Sparkles size={14} />
          Summary
          {summaryAvailable && (
            <span className="bg-orange-600/20 text-orange-400 text-xs px-1.5 py-0.5 rounded-full">
              AI
            </span>
          )}
        </button>
        <button
          onClick={() => setTab("preview")}
          className={`flex items-center gap-1.5 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
            tab === "preview"
              ? "text-orange-400 border-orange-500"
              : "text-gray-500 border-transparent hover:text-gray-300"
          }`}
        >
          <Eye size={14} />
          PDF Preview
        </button>
      </div>

      {/* Tab content */}
      <div className="flex-1 overflow-hidden">
        {tab === "summary" && (
          <div className="h-full overflow-y-auto p-6">
            {loading && (
              <div className="flex items-center gap-2 text-gray-500 text-sm">
                <RefreshCw size={14} className="animate-spin" /> Loading summary…
              </div>
            )}

            {!loading && ingestStatus === "indexing" && (
              <div className="text-center py-16">
                <div className="flex justify-center gap-1.5 mb-3">
                  {[0, 1, 2].map((i) => (
                    <span key={i} className="w-2 h-2 bg-orange-500 rounded-full animate-bounce"
                      style={{ animationDelay: `${i * 0.15}s` }} />
                  ))}
                </div>
                <p className="text-gray-500 text-sm">Indexing in progress…</p>
                <p className="text-gray-600 text-xs mt-1">Summary will be generated automatically.</p>
              </div>
            )}

            {!loading && ingestStatus === "not_indexed" && (
              <div className="text-center py-16 text-gray-600 text-sm">
                Document is not indexed yet — open it to start indexing.
              </div>
            )}

            {!loading && summaryAvailable && (
              <div className="max-w-2xl">
                <div className="flex items-center gap-2 mb-4 pb-3 border-b border-gray-800">
                  <Sparkles size={16} className="text-orange-400" />
                  <h2 className="text-base font-semibold text-white">AI-generated summary</h2>
                  {generatedAt && (
                    <span className="ml-auto text-xs text-gray-600">
                      Generated {new Date(generatedAt).toLocaleString()}
                    </span>
                  )}
                </div>
                <MarkdownSummary text={summary!} />
                <p className="mt-6 pt-4 border-t border-gray-800 text-xs text-gray-600">
                  This summary was generated once at indexing time and cached in the vector store.
                </p>
              </div>
            )}

            {!loading && !summaryAvailable && ingestStatus === "indexed" && (
              <div className="text-center py-16 text-gray-600 text-sm">
                No summary is available for this document.
              </div>
            )}
          </div>
        )}

        {tab === "preview" && (
          <iframe
            src={previewUrl}
            title={filename}
            className="w-full h-full border-0 bg-white"
          />
        )}
      </div>
    </div>
  );
}


// ------------------------------------------------------------------
// Main Library page
// ------------------------------------------------------------------
export default function Library() {
  const { user } = useAuth();
  const categories = user?.allowed_categories ?? [];

  const [selectedCat, setSelectedCat] = useState(categories[0] ?? "");
  const [files, setFiles] = useState<LibraryFile[]>([]);
  const [loadingFiles, setLoadingFiles] = useState(false);

  // Split view state
  const [openDoc, setOpenDoc] = useState<{
    filename: string; file_path: string; category: string; ingest_status: string;
  } | null>(null);

  // Load file list
  const loadFiles = useCallback(async (cat: string) => {
    if (!cat) return;
    setLoadingFiles(true);
    try {
      const data = await libraryApi.list(cat);
      setFiles(data.files);
    } catch {
      setFiles([]);
    } finally {
      setLoadingFiles(false);
    }
  }, []);

  useEffect(() => { loadFiles(selectedCat); }, [selectedCat, loadFiles]);

  // Poll status for any file currently indexing
  useEffect(() => {
    const indexing = files.some((f) => f.status === "indexing");
    if (!indexing) return;
    const timer = setInterval(() => loadFiles(selectedCat), 3000);
    return () => clearInterval(timer);
  }, [files, selectedCat, loadFiles]);

  // Also poll if open doc is still indexing
  useEffect(() => {
    if (!openDoc || openDoc.ingest_status === "indexed") return;
    const timer = setInterval(async () => {
      try {
        const res = await libraryApi.status(openDoc.category, openDoc.filename);
        if (res.ingest_status !== openDoc.ingest_status) {
          setOpenDoc((d) => d ? { ...d, ingest_status: res.ingest_status } : d);
          if (res.ingest_status === "indexed") loadFiles(selectedCat);
        }
      } catch { /* ignore */ }
    }, 3000);
    return () => clearInterval(timer);
  }, [openDoc, selectedCat, loadFiles]);

  const handleOpenDoc = async (file: LibraryFile) => {
    try {
      const res = await libraryApi.open(selectedCat, file.name);
      setOpenDoc({
        filename: res.filename,
        file_path: res.file_path,
        category: res.category,
        ingest_status: res.ingest_status,
      });
      // Refresh list to reflect new status
      loadFiles(selectedCat);
    } catch {
      // Still open preview even if open call fails
      setOpenDoc({
        filename: file.name,
        file_path: file.path,
        category: selectedCat,
        ingest_status: file.status,
      });
    }
  };

  // ----------------------------------------------------------------
  // Split view: document chat + PDF preview
  // ----------------------------------------------------------------
  if (openDoc) {
    const previewUrl = libraryApi.previewUrl(openDoc.category, openDoc.filename);

    return (
      <div className="flex flex-col h-full overflow-hidden">

        {/* Top bar */}
        <div className="flex-shrink-0 bg-gray-900 border-b border-gray-800 px-5 py-3 flex items-center gap-4">
          <button
            onClick={() => setOpenDoc(null)}
            className="flex items-center gap-1.5 text-gray-400 hover:text-white transition-colors text-sm"
          >
            <ArrowLeft size={15} /> Back
          </button>
          <div className="h-4 w-px bg-gray-700" />
          <File size={14} className="text-orange-400 flex-shrink-0" />
          <span className="text-white text-sm font-medium truncate flex-1" title={openDoc.filename}>
            {openDoc.filename}
          </span>
          <span className="text-xs text-gray-500">{openDoc.category}</span>
          {/* Ingest status indicator */}
          <div className="flex items-center gap-1.5">
            {openDoc.ingest_status === "indexed" && (
              <span className="flex items-center gap-1 text-green-400 text-xs">
                <CheckCircle size={12} /> Indexed
              </span>
            )}
            {openDoc.ingest_status === "indexing" && (
              <span className="flex items-center gap-1 text-orange-400 text-xs animate-pulse">
                <RefreshCw size={12} className="animate-spin" /> Indexing…
              </span>
            )}
            {openDoc.ingest_status === "not_indexed" && (
              <span className="flex items-center gap-1 text-gray-500 text-xs">
                <Clock size={12} /> Not indexed
              </span>
            )}
          </div>
        </div>

        {/* Split pane */}
        <div className="flex flex-1 overflow-hidden">

          {/* LEFT — document chat (40%) */}
          <div className="w-2/5 flex-shrink-0 border-r border-gray-800 overflow-hidden">
            <DocumentChat
              file_path={openDoc.file_path}
              category={openDoc.category}
              filename={openDoc.filename}
              ingestStatus={openDoc.ingest_status}
            />
          </div>

          {/* RIGHT — Summary tab + PDF preview tab (60%) */}
          <div className="flex-1 overflow-hidden">
            <PreviewPane
              category={openDoc.category}
              filename={openDoc.filename}
              ingestStatus={openDoc.ingest_status}
              previewUrl={previewUrl}
            />
          </div>
        </div>
      </div>
    );
  }

  // ----------------------------------------------------------------
  // Document browser
  // ----------------------------------------------------------------
  return (
    <div className="flex flex-col h-full overflow-hidden">

      {/* Header */}
      <div className="flex-shrink-0 bg-gray-900 border-b border-gray-800 px-6 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold text-white">Document Library</h1>
          <p className="text-gray-400 text-sm mt-0.5">Click a document to open preview and chat</p>
        </div>

        <div className="flex items-center gap-3">
          {/* Category tabs */}
          <div className="flex gap-1">
            {categories.map((cat) => (
              <button
                key={cat}
                onClick={() => setSelectedCat(cat)}
                className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                  selectedCat === cat
                    ? "bg-orange-600/20 text-orange-400 border border-orange-700"
                    : "text-gray-400 hover:text-white hover:bg-gray-800 border border-transparent"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <button
            onClick={() => loadFiles(selectedCat)}
            className="p-2 text-gray-400 hover:text-white hover:bg-gray-800 rounded-lg transition-colors"
          >
            <RefreshCw size={15} className={loadingFiles ? "animate-spin" : ""} />
          </button>
        </div>
      </div>

      {/* File list */}
      <div className="flex-1 overflow-y-auto p-6">
        {loadingFiles && (
          <div className="flex items-center justify-center py-20 text-gray-500">
            <RefreshCw size={18} className="animate-spin mr-2" /> Loading…
          </div>
        )}

        {!loadingFiles && files.length === 0 && (
          <div className="text-center py-20 text-gray-600">
            No files found in the <span className="text-gray-400">"{selectedCat}"</span> category.
          </div>
        )}

        {!loadingFiles && files.length > 0 && (
          <div className="grid grid-cols-1 gap-3 max-w-4xl">
            {files.map((file) => (
              <button
                key={file.path}
                onClick={() => handleOpenDoc(file)}
                className="group w-full text-left bg-gray-900 hover:bg-gray-800 border border-gray-800 hover:border-gray-700 rounded-xl px-5 py-4 transition-all flex items-center gap-4"
              >
                <div className="flex-shrink-0">
                  <FileText size={28} className="text-orange-400 group-hover:text-orange-300 transition-colors" />
                </div>

                <div className="flex-1 min-w-0">
                  <p className="text-white font-medium text-sm truncate">{file.name}</p>
                  <p className="text-gray-500 text-xs mt-0.5">{file.size_kb} KB · {selectedCat}</p>
                </div>

                <div className="flex-shrink-0">
                  <StatusBadge status={file.status} />
                </div>

                <div className="flex-shrink-0 text-gray-600 group-hover:text-gray-400 transition-colors">
                  <ChevronDown size={16} className="-rotate-90" />
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
