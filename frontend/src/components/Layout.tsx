import { NavLink, useNavigate, useLocation } from "react-router-dom";
import { MessageSquare, Upload, LogOut, Flame, FolderOpen, BookOpen } from "lucide-react";
import { useAuth } from "../context/AuthContext";

export default function Layout({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth();
  const nav = useNavigate();
  const location = useLocation();

  const handleLogout = () => {
    logout();
    nav("/login");
  };

  const navClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
      isActive
        ? "bg-orange-600/20 text-orange-400"
        : "text-gray-400 hover:text-white hover:bg-gray-800"
    }`;

  const onIngestPage = location.pathname === "/ingest";

  return (
    <div className="flex h-screen overflow-hidden bg-gray-950">
      {/* ── Leftmost sidebar ── */}
      <aside className="w-52 flex-shrink-0 bg-gray-900 border-r border-gray-800 flex flex-col">

        {/* App header */}
        <div className="p-5 border-b border-gray-800">
          <div className="flex items-center gap-2">
            <Flame size={20} className="text-orange-500" />
            <span className="font-semibold text-white text-sm">ONG Intel</span>
          </div>
          {user && (
            <div className="mt-2">
              <p className="text-xs text-gray-400">{user.username}</p>
              <p className="text-xs text-gray-600 capitalize">{user.role}</p>
            </div>
          )}
        </div>

        {/* Navigation */}
        <nav className="p-3 space-y-1">
          <NavLink to="/chat" className={navClass}>
            <MessageSquare size={16} />
            Chat
          </NavLink>

          <NavLink to="/library" className={navClass}>
            <BookOpen size={16} />
            Document Library
          </NavLink>

          {/* Ingest Documents + Categories subsection */}
          <NavLink to="/ingest" className={navClass}>
            <Upload size={16} />
            Ingest Documents
          </NavLink>

          {/* Categories subsection — always visible under Ingest Documents */}
          {user && user.allowed_categories.length > 0 && (
            <div className="ml-2 pl-3 border-l border-gray-800 mt-1 space-y-1">
              <p className="text-xs text-gray-600 uppercase tracking-wider font-medium pt-1 pb-0.5 flex items-center gap-1">
                <FolderOpen size={10} />
                Categories
              </p>
              {user.allowed_categories.map((cat) => (
                <div
                  key={cat}
                  className={`flex items-center gap-2 px-2 py-1 rounded text-xs transition-colors ${
                    onIngestPage
                      ? "text-gray-300 hover:text-white hover:bg-gray-800 cursor-default"
                      : "text-gray-500 cursor-default"
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                      onIngestPage ? "bg-orange-500" : "bg-gray-700"
                    }`}
                  />
                  {cat}
                </div>
              ))}
            </div>
          )}
        </nav>

        {/* Footer */}
        <div className="mt-auto p-3 border-t border-gray-800">
          <button
            onClick={handleLogout}
            className="flex items-center gap-2 w-full px-3 py-2 text-sm text-gray-400 hover:text-red-400 hover:bg-gray-800 rounded-lg transition-colors"
          >
            <LogOut size={16} />
            Sign Out
          </button>
        </div>
      </aside>

      {/* Main content area */}
      <main className="flex-1 overflow-hidden flex flex-col">
        {children}
      </main>
    </div>
  );
}
