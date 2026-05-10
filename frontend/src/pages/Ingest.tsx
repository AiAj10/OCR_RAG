import { useState, useEffect } from "react";
import { RefreshCw, CheckCircle, Circle, AlertCircle, ChevronDown } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { documentApi } from "../api/client";
import type { FileEntry } from "../api/client";

interface IngestStatus {
  [filename: string]: "idle" | "loading" | "success" | "skipped" | "error";
}

interface IngestMessage {
  [filename: string]: string;
}

export default function Ingest() {
  const { user } = useAuth();
  const categories = user?.allowed_categories ?? [];

  const [selectedCat, setSelectedCat] = useState(categories[0] ?? "");
  const [files, setFiles] = useState<FileEntry[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [loadingFiles, setLoadingFiles] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState<Set<string>>(new Set());
  const [docType, setDocType] = useState("");
  const [forceReindex, setForceReindex] = useState(false);
  const [statuses, setStatuses] = useState<IngestStatus>({});
  const [messages, setMessages] = useState<IngestMessage>({});

  const loadFiles = async (cat: string) => {
    if (!cat) return;
    setLoadingFiles(true);
    setSelectedFiles(new Set());
    try {
      const data = await documentApi.list(cat);
      setFiles(data.files);
      setTotalChunks(data.total_chunks);
    } catch {
      setFiles([]);
    } finally {
      setLoadingFiles(false);
    }
  };

  useEffect(() => {
    if (selectedCat) loadFiles(selectedCat);
  }, [selectedCat]);

  const toggleFile = (path: string) => {
    setSelectedFiles((prev) => {
      const next = new Set(prev);
      next.has(path) ? next.delete(path) : next.add(path);
      return next;
    });
  };

  const toggleAll = () => {
    if (selectedFiles.size === files.length) {
      setSelectedFiles(new Set());
    } else {
      setSelectedFiles(new Set(files.map((f) => f.path)));
    }
  };

  const runIngest = async () => {
    const toProcess = files.filter((f) => selectedFiles.has(f.path));
    for (const file of toProcess) {
      setStatuses((p) => ({ ...p, [file.name]: "loading" }));
      try {
        const res = await documentApi.ingest(file.path, selectedCat, docType, forceReindex);
        setStatuses((p) => ({ ...p, [file.name]: res.status === "skipped" ? "skipped" : "success" }));
        setMessages((p) => ({ ...p, [file.name]: res.message }));
      } catch (e: any) {
        setStatuses((p) => ({ ...p, [file.name]: "error" }));
        setMessages((p) => ({ ...p, [file.name]: e?.response?.data?.detail ?? "Failed" }));
      }
    }
    // Refresh file list
    await loadFiles(selectedCat);
  };

  const StatusIcon = ({ name }: { name: string }) => {
    const s = statuses[name];
    if (s === "loading") return <RefreshCw size={14} className="animate-spin text-orange-400" />;
    if (s === "success") return <CheckCircle size={14} className="text-green-400" />;
    if (s === "skipped") return <CheckCircle size={14} className="text-blue-400" />;
    if (s === "error") return <AlertCircle size={14} className="text-red-400" />;
    return null;
  };

  const anyLoading = Object.values(statuses).includes("loading");

  return (
    <div className="flex flex-col h-full overflow-hidden">
      {/* Header */}
      <div className="bg-gray-900 border-b border-gray-800 px-6 py-4 flex items-center justify-between flex-shrink-0">
        <div>
          <h1 className="text-lg font-semibold text-white">Document Ingestion</h1>
          <p className="text-gray-400 text-sm mt-0.5">OCR, chunk, and index documents into the knowledge base</p>
        </div>
        <div className="flex items-center gap-3">
          {/* Category selector */}
          <div className="relative">
            <select
              value={selectedCat}
              onChange={(e) => setSelectedCat(e.target.value)}
              className="appearance-none bg-gray-800 border border-gray-700 text-white text-sm rounded-lg pl-3 pr-8 py-2 focus:outline-none focus:ring-2 focus:ring-orange-500"
            >
              {categories.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <ChevronDown size={14} className="absolute right-2 top-2.5 text-gray-400 pointer-events-none" />
          </div>
          <button
            onClick={() => loadFiles(selectedCat)}
            className="p-2 text-gray-400 hover:text-white hover:bg-gray-800 rounded-lg transition-colors"
            title="Refresh"
          >
            <RefreshCw size={16} className={loadingFiles ? "animate-spin" : ""} />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-6 space-y-5">
        {/* Stats row */}
        <div className="grid grid-cols-3 gap-4">
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <p className="text-gray-400 text-xs font-medium uppercase tracking-wider">Category</p>
            <p className="text-white font-semibold text-xl mt-1">{selectedCat || "—"}</p>
          </div>
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <p className="text-gray-400 text-xs font-medium uppercase tracking-wider">Documents</p>
            <p className="text-white font-semibold text-xl mt-1">{files.length}</p>
          </div>
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <p className="text-gray-400 text-xs font-medium uppercase tracking-wider">Indexed Chunks</p>
            <p className="text-white font-semibold text-xl mt-1">{totalChunks}</p>
          </div>
        </div>

        {/* Options row */}
        <div className="flex items-center gap-4 bg-gray-900 border border-gray-800 rounded-xl p-4">
          <div className="flex-1">
            <label className="text-gray-400 text-xs font-medium block mb-1">Doc type override</label>
            <input
              value={docType}
              onChange={(e) => setDocType(e.target.value)}
              placeholder="lease, report, contract…"
              className="bg-gray-800 border border-gray-700 text-white text-sm rounded-lg px-3 py-1.5 w-full focus:outline-none focus:ring-2 focus:ring-orange-500"
            />
          </div>
          <label className="flex items-center gap-2 cursor-pointer mt-5">
            <input
              type="checkbox"
              checked={forceReindex}
              onChange={(e) => setForceReindex(e.target.checked)}
              className="w-4 h-4 accent-orange-500"
            />
            <span className="text-gray-300 text-sm">Force re-index</span>
          </label>
        </div>

        {/* File list */}
        {loadingFiles ? (
          <div className="flex items-center justify-center py-16 text-gray-500">
            <RefreshCw size={20} className="animate-spin mr-2" /> Loading files…
          </div>
        ) : files.length === 0 ? (
          <div className="text-center py-16 text-gray-500">No files found in this category.</div>
        ) : (
          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            {/* Table header */}
            <div className="grid grid-cols-[auto_1fr_auto_auto_auto] gap-4 items-center px-4 py-3 border-b border-gray-800 text-xs font-medium text-gray-400 uppercase tracking-wider">
              <input
                type="checkbox"
                checked={selectedFiles.size === files.length && files.length > 0}
                onChange={toggleAll}
                className="w-4 h-4 accent-orange-500"
              />
              <span>Filename</span>
              <span>Size</span>
              <span>Status</span>
              <span>Result</span>
            </div>

            {files.map((f) => (
              <div
                key={f.path}
                className={`grid grid-cols-[auto_1fr_auto_auto_auto] gap-4 items-center px-4 py-3 border-b border-gray-800/50 last:border-0 hover:bg-gray-800/30 transition-colors ${
                  selectedFiles.has(f.path) ? "bg-orange-900/10" : ""
                }`}
              >
                <input
                  type="checkbox"
                  checked={selectedFiles.has(f.path)}
                  onChange={() => toggleFile(f.path)}
                  className="w-4 h-4 accent-orange-500"
                />
                <div className="min-w-0">
                  <p className="text-white text-sm truncate">{f.name}</p>
                  {messages[f.name] && (
                    <p className={`text-xs truncate mt-0.5 ${
                      statuses[f.name] === "error" ? "text-red-400" :
                      statuses[f.name] === "skipped" ? "text-blue-400" : "text-green-400"
                    }`}>
                      {messages[f.name]}
                    </p>
                  )}
                </div>
                <span className="text-gray-500 text-xs">{f.size_kb} KB</span>
                <div>
                  {f.indexed ? (
                    <span className="inline-flex items-center gap-1 bg-green-900/30 text-green-400 text-xs px-2 py-0.5 rounded-full">
                      <Circle size={6} className="fill-green-400" /> indexed
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 bg-gray-800 text-gray-400 text-xs px-2 py-0.5 rounded-full">
                      <Circle size={6} /> not indexed
                    </span>
                  )}
                </div>
                <StatusIcon name={f.name} />
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Bottom action bar */}
      <div className="bg-gray-900 border-t border-gray-800 px-6 py-4 flex items-center justify-between flex-shrink-0">
        <p className="text-gray-400 text-sm">
          {selectedFiles.size} of {files.length} selected
        </p>
        <button
          onClick={runIngest}
          disabled={selectedFiles.size === 0 || anyLoading}
          className="bg-orange-600 hover:bg-orange-500 disabled:opacity-40 disabled:cursor-not-allowed text-white font-medium px-5 py-2 rounded-lg transition-colors flex items-center gap-2"
        >
          {anyLoading && <RefreshCw size={14} className="animate-spin" />}
          Ingest Selected
        </button>
      </div>
    </div>
  );
}
