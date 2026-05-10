import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { AuthProvider, useAuth } from "./context/AuthContext";
import Login from "./pages/Login";
import Chat from "./pages/Chat";
import Ingest from "./pages/Ingest";
import Library from "./pages/Library";
import Layout from "./components/Layout";

function PrivateRoute({ children }: { children: React.ReactNode }) {
  const { token } = useAuth();
  return token ? <>{children}</> : <Navigate to="/login" replace />;
}

function AppRoutes() {
  const { token } = useAuth();
  return (
    <Routes>
      <Route path="/login" element={token ? <Navigate to="/chat" replace /> : <Login />} />
      <Route
        path="/chat"
        element={
          <PrivateRoute>
            <Layout><Chat /></Layout>
          </PrivateRoute>
        }
      />
      <Route
        path="/library"
        element={
          <PrivateRoute>
            <Layout><Library /></Layout>
          </PrivateRoute>
        }
      />
      <Route
        path="/ingest"
        element={
          <PrivateRoute>
            <Layout><Ingest /></Layout>
          </PrivateRoute>
        }
      />
      <Route path="*" element={<Navigate to={token ? "/chat" : "/login"} replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </AuthProvider>
  );
}
