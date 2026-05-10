import { useState, useRef, useEffect } from "react";
import { Send, X, FileText, ChevronDown, Layers, Database, Hash } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { chatApi } from "../api/client";
import type { Source, ChunkResult } from "../api/client";

interface Message {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  error?: string;
}

const DOC_TYPES = [
  "(all)", "lease", "contract", "report", "location", "layout",
  "well_log", "certificate", "record", "operational_data", "document",
];

// ------------------------------------------------------------------
// Relevance label — derived from rank position, not raw scores
// ------------------------------------------------------------------
function relevanceLabel(index: number, total: number): { label: string; cls: string } {
  const pct = total <= 1 ? 0 : index / (total - 1);
  if (pct < 0.34) return { label: "High",   cls: "bg-green-900/40 text-green-400 border-green-700" };
  if (pct < 0.67) return { label: "Medium", cls: "bg-yellow-900/40 text-yellow-400 border-yellow-700" };
  return               { label: "Low",    cls: "bg-gray-800 text-gray-400 border-gray-700" };
}

// ------------------------------------------------------------------
// Method badge — how the chunk was found
// ------------------------------------------------------------------
const METHOD_META: Record<string, { label: string; icon: React.ReactNode; cls: string }> = {
  hybrid: { label: "Hybrid",   icon: <Layers size={10} />,   cls: "bg-purple-900/40 text-purple-300 border-purple-700" },
  dense:  { label: "Semantic", icon: <Database size={10} />, cls: "bg-blue-900/40 text-blue-300 border-blue-700" },
  bm25:   { label: "Keyword",  icon: <Hash size={10} />,     cls: "bg-teal-900/40 text-teal-300 border-teal-700" },
};

function MethodBadge({ method }: { method: string }) {
  const m = METHOD_META[method];
  if (!m) return null;
  return (
    <span className={`inline-flex items-center gap-1 text-xs px-1.5 py-0.5 rounded border ${m.cls}`}>
      {m.icon}{m.label}
    </span>
  );
}

// ------------------------------------------------------------------
// Single chunk card (right panel)
// ------------------------------------------------------------------
function ChunkCard({ chunk, index, total }: { chunk: ChunkResult; index: number; total: number }) {
  const [expanded, setExpanded] = useState(false);
  const rel = relevanceLabel(index, total);
  const preview = chunk.text.slice(0, 220);
  const hasMore = chunk.text.length > 220;

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden text-xs">
      {/* Card header */}
      <div className="px-3 py-2 border-b border-gray-800 space-y-1.5">
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="font-mono text-gray-500">#{index + 1}</span>
          <span className={`px-1.5 py-0.5 rounded border font-medium ${rel.cls}`}>
            Relevance: {rel.label}
          </span>
          <MethodBadge method={chunk.retrieval_method} />
        </div>

        <p className="text-gray-300 font-medium truncate" title={chunk.source_file}>
          {chunk.source_file}
        </p>

        <div className="flex items-center gap-3 text-gray-500">
          <span>Page {chunk.page_number}</span>
          <span className="text-gray-700">·</span>
          <span className="capitalize">{chunk.doc_type || "document"}</span>
          <span className="text-gray-700">·</span>
          <span>{chunk.category}</span>
        </div>
      </div>

      {/* Chunk text */}
      <div className="px-3 py-2.5">
        <p className="text-gray-400 leading-relaxed whitespace-pre-wrap">
          {expanded ? chunk.text : preview}
          {hasMore && !expanded && <span className="text-gray-600">…</span>}
        </p>
        {hasMore && (
          <button
            onClick={() => setExpanded(!expanded)}
            className="mt-1.5 text-orange-400 hover:text-orange-300 transition-colors"
          >
            {expanded ? "Show less" : `Show full text`}
          </button>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// Main Chat page
// ------------------------------------------------------------------
export default function Chat() {
  const { user } = useAuth();
  const categories = user?.allowed_categories ?? [];

  const [messages, setMessages]         = useState<Message[]>([]);
  const [activeChunks, setActiveChunks] = useState<ChunkResult[]>([]);
  const [input, setInput]               = useState("");
  const [loading, setLoading]           = useState(false);
  const [selectedCats, setSelectedCats] = useState<Set<string>>(new Set(categories));
  const [docType, setDocType]           = useState("(all)");

  const bottomRef   = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const toggleCat = (cat: string) =>
    setSelectedCats((prev) => {
      const next = new Set(prev);
      next.has(cat) ? next.delete(cat) : next.add(cat);
      return next;
    });

  const send = async () => {
    const q = input.trim();
    if (!q || loading || selectedCats.size === 0) return;

    const userMsg: Message = { role: "user", content: q };
    const next = [...messages, userMsg];
    setMessages(next);
    setInput("");
    setLoading(true);
    setActiveChunks([]);

    const history = next.slice(-12, -1).map((m) => ({ role: m.role, content: m.content }));

    try {
      const res = await chatApi.send({
        query: q,
        selected_categories: Array.from(selectedCats),
        doc_type_filter: docType === "(all)" ? null : docType,
        conversation_history: history,
      });
      setActiveChunks(res.chunks ?? []);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: res.response, sources: res.sources, error: res.error || undefined },
      ]);
    } catch (e: unknown) {
      const detail =
        (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail ??
        (e as { message?: string })?.message ?? "Request failed";
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "Request failed. Check the API server.", error: detail },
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

      {/* ── Top filter bar ─────────────────────────────────────────── */}
      <div className="flex-shrink-0 bg-gray-900 border-b border-gray-800 px-5 py-2.5 flex items-center gap-4 flex-wrap">

        {/* Category toggles */}
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs text-gray-500 font-medium">Search in:</span>
          {categories.map((cat) => (
            <button
              key={cat}
              onClick={() => toggleCat(cat)}
              className={`text-xs px-2.5 py-1 rounded-full border transition-colors ${
                selectedCats.has(cat)
                  ? "bg-orange-600/20 text-orange-400 border-orange-700"
                  : "bg-gray-800 text-gray-500 border-gray-700 hover:border-gray-600"
              }`}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="w-px h-4 bg-gray-700 hidden sm:block" />

        {/* Doc type filter */}
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-500 font-medium">Type:</span>
          <div className="relative">
            <select
              value={docType}
              onChange={(e) => setDocType(e.target.value)}
              className="appearance-none bg-gray-800 border border-gray-700 text-gray-300 text-xs rounded-lg pl-2.5 pr-6 py-1 focus:outline-none focus:ring-2 focus:ring-orange-500"
            >
              {DOC_TYPES.map((t) => <option key={t}>{t}</option>)}
            </select>
            <ChevronDown size={11} className="absolute right-1.5 top-1.5 text-gray-500 pointer-events-none" />
          </div>
        </div>

        <div className="ml-auto">
          <button
            onClick={() => { setMessages([]); setActiveChunks([]); }}
            className="text-xs text-gray-600 hover:text-gray-400 transition-colors"
          >
            Clear chat
          </button>
        </div>
      </div>

      {/* ── Main body ──────────────────────────────────────────────── */}
      <div className="flex flex-1 overflow-hidden">

        {/* ── MIDDLE: Chat (wide, main section) ───────────────────── */}
        <div className="flex-1 flex flex-col overflow-hidden min-w-0">

          {/* Messages scroll area */}
          <div className="flex-1 overflow-y-auto px-6 py-6 space-y-6">
            {messages.length === 0 && !loading && (
              <div className="flex flex-col items-center justify-center h-full text-center">
                <span className="text-5xl mb-4">🛢️</span>
                <h2 className="text-xl font-semibold text-white mb-2">ONG Document Q&A</h2>
                <p className="text-gray-400 text-sm max-w-md">
                  Ask anything about your documents. Retrieved evidence will appear on the right.
                </p>
                <div className="mt-6 space-y-2 w-full max-w-sm">
                  {[
                    "What are the key terms in the fee agreements?",
                    "Summarize the drilling curve data",
                    "What regulatory certificates are on file?",
                  ].map((q) => (
                    <button
                      key={q}
                      onClick={() => { setInput(q); textareaRef.current?.focus(); }}
                      className="text-left w-full bg-gray-900 hover:bg-gray-800 border border-gray-800 hover:border-gray-700 rounded-xl px-4 py-3 text-sm text-gray-300 transition-colors"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg, i) => (
              <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                <div className={`max-w-3xl w-full ${msg.role === "user" ? "ml-16" : "mr-16"}`}>
                  <div
                    className={`rounded-2xl px-5 py-3.5 text-sm leading-relaxed whitespace-pre-wrap ${
                      msg.role === "user"
                        ? "bg-orange-600 text-white rounded-tr-sm"
                        : msg.error
                        ? "bg-red-900/30 border border-red-800 text-red-300 rounded-tl-sm"
                        : "bg-gray-800 text-gray-100 rounded-tl-sm"
                    }`}
                  >
                    {msg.content}
                  </div>

                  {/* Compact source pills */}
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {msg.sources.map((s, si) => (
                        <span
                          key={si}
                          title={`${s.file} · page ${s.page} · ${s.retrieval_method}`}
                          className="flex items-center gap-1 bg-gray-900 border border-gray-800 rounded-lg px-2 py-1 text-xs text-gray-500"
                        >
                          <FileText size={10} className="text-orange-400 flex-shrink-0" />
                          <span className="max-w-40 truncate text-gray-400">{s.file}</span>
                          <span>p.{s.page}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}

            {loading && (
              <div className="flex justify-start">
                <div className="bg-gray-800 rounded-2xl rounded-tl-sm px-5 py-3.5 flex items-center gap-3">
                  <span className="flex gap-1">
                    {[0, 1, 2].map((i) => (
                      <span
                        key={i}
                        className="w-1.5 h-1.5 bg-orange-400 rounded-full animate-bounce"
                        style={{ animationDelay: `${i * 0.15}s` }}
                      />
                    ))}
                  </span>
                  <span className="text-gray-400 text-sm">Searching documents and generating answer…</span>
                </div>
              </div>
            )}

            <div ref={bottomRef} />
          </div>

          {/* Input bar */}
          <div className="flex-shrink-0 border-t border-gray-800 bg-gray-950 px-6 py-4">
            {selectedCats.size === 0 && (
              <p className="mb-2 text-xs text-yellow-500 flex items-center gap-1">
                <X size={12} /> Select at least one category in the filter bar above.
              </p>
            )}
            <div className="flex items-end gap-3">
              <textarea
                ref={textareaRef}
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKey}
                placeholder="Ask about your documents… (Enter to send, Shift+Enter for newline)"
                className="flex-1 bg-gray-900 border border-gray-700 rounded-xl px-4 py-3 text-white text-sm placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-orange-500 resize-none"
              />
              <button
                onClick={send}
                disabled={!input.trim() || loading || selectedCats.size === 0}
                className="bg-orange-600 hover:bg-orange-500 disabled:opacity-40 disabled:cursor-not-allowed text-white p-3 rounded-xl transition-colors"
              >
                <Send size={18} />
              </button>
            </div>
          </div>
        </div>

        {/* ── RIGHT: Retrieved Chunks panel ───────────────────────── */}
        <div className="w-80 flex-shrink-0 border-l border-gray-800 flex flex-col overflow-hidden bg-gray-950">

          {/* Panel header */}
          <div className="flex-shrink-0 px-4 py-3 border-b border-gray-800 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FileText size={14} className="text-orange-400" />
              <span className="text-sm font-medium text-white">Evidence</span>
              {activeChunks.length > 0 && (
                <span className="bg-orange-600/20 text-orange-400 text-xs font-mono px-1.5 py-0.5 rounded-full">
                  {activeChunks.length}
                </span>
              )}
            </div>
            {activeChunks.length > 0 && (
              <button
                onClick={() => setActiveChunks([])}
                className="text-gray-700 hover:text-gray-400 transition-colors"
              >
                <X size={13} />
              </button>
            )}
          </div>

          {/* Legend */}
          {activeChunks.length > 0 && (
            <div className="flex-shrink-0 px-4 py-2 border-b border-gray-800 flex items-center gap-2 flex-wrap">
              <span className="text-xs text-gray-600">Found via:</span>
              <span className="inline-flex items-center gap-1 text-xs px-1.5 py-0.5 rounded border bg-purple-900/40 text-purple-300 border-purple-700">
                <Layers size={9} />Hybrid
              </span>
              <span className="inline-flex items-center gap-1 text-xs px-1.5 py-0.5 rounded border bg-blue-900/40 text-blue-300 border-blue-700">
                <Database size={9} />Semantic
              </span>
              <span className="inline-flex items-center gap-1 text-xs px-1.5 py-0.5 rounded border bg-teal-900/40 text-teal-300 border-teal-700">
                <Hash size={9} />Keyword
              </span>
            </div>
          )}

          {/* Chunks list */}
          <div className="flex-1 overflow-y-auto p-3 space-y-3">
            {activeChunks.length === 0 && !loading && (
              <div className="flex flex-col items-center justify-center h-full text-center py-12">
                <FileText size={28} className="text-gray-800 mb-3" />
                <p className="text-gray-600 text-xs leading-relaxed max-w-48">
                  Document chunks retrieved to answer your question will appear here, ranked by relevance.
                </p>
              </div>
            )}

            {loading && (
              <div className="flex flex-col items-center justify-center h-full py-12">
                <div className="flex gap-1.5 mb-3">
                  {[0, 1, 2].map((i) => (
                    <span
                      key={i}
                      className="w-2 h-2 bg-orange-500 rounded-full animate-bounce"
                      style={{ animationDelay: `${i * 0.15}s` }}
                    />
                  ))}
                </div>
                <p className="text-gray-600 text-xs">Retrieving…</p>
              </div>
            )}

            {!loading && activeChunks.map((chunk, i) => (
              <ChunkCard
                key={i}
                chunk={chunk}
                index={i}
                total={activeChunks.length}
              />
            ))}
          </div>
        </div>

      </div>
    </div>
  );
}
