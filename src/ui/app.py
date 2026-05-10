"""
ONG RAG Application — Streamlit UI

Pages:
  1. Login
  2. Ingest Documents  (admin or permitted users; ingestion screen)
  3. Chat              (category selector → document Q&A)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

from src.access_control import AccessControl
from src.config import DATA_DIR, ACTIVE_CATEGORIES, ALL_CATEGORIES
from src.ingestion.ingestion_graph import IngestionPipeline
from src.agents.chat_agent import ChatAgent
from src.retrieval.vector_store import VectorStore

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="ONG Document Intelligence",
    page_icon="🛢️",
    layout="wide",
)

# ------------------------------------------------------------------
# Session state helpers
# ------------------------------------------------------------------

def init_session():
    defaults = {
        "authenticated": False,
        "user": None,
        "page": "login",
        "chat_history": [],          # list of {role, content, sources}
        "pipeline": None,
        "chat_agent": None,
        "store": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_pipeline() -> IngestionPipeline:
    if st.session_state.pipeline is None:
        with st.spinner("Loading OCR and embedding models..."):
            st.session_state.pipeline = IngestionPipeline()
            st.session_state.store = st.session_state.pipeline.store
    return st.session_state.pipeline


def get_chat_agent() -> ChatAgent:
    if st.session_state.chat_agent is None:
        store = st.session_state.store or VectorStore()
        st.session_state.chat_agent = ChatAgent(store=store)
    return st.session_state.chat_agent


# ------------------------------------------------------------------
# Login page
# ------------------------------------------------------------------

def page_login():
    st.title("🛢️ ONG Document Intelligence")
    st.subheader("Sign In")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Sign In", use_container_width=True, type="primary"):
            ac = AccessControl()
            user = ac.authenticate(username, password)
            if user:
                st.session_state.authenticated = True
                st.session_state.user = user
                st.session_state.page = "chat"
                st.rerun()
            else:
                st.error("Invalid username or password.")

        st.markdown("---")
        st.caption("Demo accounts: `admin / admin123` · `energy_analyst / energy123` · `fee_analyst / fee123` · `multi_analyst / multi123`")


# ------------------------------------------------------------------
# Ingestion page
# ------------------------------------------------------------------

def page_ingest():
    user = st.session_state.user
    ac = AccessControl()
    allowed = ac.get_allowed_categories(user)

    st.title("📥 Document Ingestion")
    st.caption(f"Logged in as **{user['username']}** | Accessible categories: {', '.join(allowed) or 'none'}")

    if not allowed:
        st.warning("You do not have access to any document categories.")
        return

    pipeline = get_pipeline()

    # Category selector
    col1, col2 = st.columns([1, 2])
    with col1:
        selected_cat = st.selectbox("Select Category", options=allowed)

    # Show files in category folder
    cat_dir = DATA_DIR / selected_cat
    if not cat_dir.exists():
        st.info(f"No data folder found for category '{selected_cat}'. Expected: {cat_dir}")
        return

    files = sorted([f for f in cat_dir.iterdir() if f.is_file() and not f.name.startswith(".")])
    if not files:
        st.warning(f"No files found in {cat_dir}")
        return

    st.subheader(f"Files in `{selected_cat}/`")

    # Show index status per file
    store = pipeline.store
    stats = store.collection_stats(selected_cat)
    st.metric("Indexed chunks", stats["chunk_count"])

    indexed_files = {d["source_file"] for d in store.list_indexed_documents(selected_cat)}

    selected_files = []
    for f in files:
        is_indexed = f.name in indexed_files
        badge = "✅" if is_indexed else "⬜"
        if st.checkbox(f"{badge} {f.name}", key=f"chk_{f.name}"):
            selected_files.append(f)

    col_a, col_b, col_c = st.columns(3)
    doc_type_override = col_a.text_input("Doc type override (optional)", placeholder="e.g. lease, report")
    force_reindex = col_b.checkbox("Force re-index (overwrite existing)")

    if col_c.button("▶ Ingest Selected", type="primary", disabled=not selected_files):
        for file_path in selected_files:
            with st.spinner(f"Processing {file_path.name}..."):
                result = pipeline.ingest(
                    file_path=str(file_path),
                    category=selected_cat,
                    doc_type=doc_type_override,
                    force_reindex=force_reindex,
                )
            if result["status"] == "success":
                st.success(f"✅ {result['message']}")
            elif result["status"] == "skipped":
                st.info(f"⏭️ {result['message']}")
            else:
                st.error(f"❌ {result['message']} — {result['error']}")
        st.rerun()

    # Indexed documents table
    docs = store.list_indexed_documents(selected_cat)
    if docs:
        st.subheader("Currently Indexed Documents")
        st.dataframe(
            [{"File": d["source_file"], "Type": d["doc_type"], "Pages": d["total_pages"]} for d in docs],
            use_container_width=True,
        )


# ------------------------------------------------------------------
# Chat page
# ------------------------------------------------------------------

def page_chat():
    user = st.session_state.user
    ac = AccessControl()
    allowed = ac.get_allowed_categories(user)

    st.title("💬 Document Q&A")

    if not allowed:
        st.warning("You do not have access to any indexed document categories.")
        return

    # Sidebar controls
    with st.sidebar:
        st.header("Search Settings")

        # Category multi-select (only allowed ones)
        selected_cats = st.multiselect(
            "Categories to search",
            options=allowed,
            default=allowed,
            help="You can only select categories you have access to.",
        )

        # Doc type filter
        doc_types = ["(all)", "lease", "contract", "report", "location", "layout",
                     "well_log", "certificate", "record", "operational_data", "document"]
        doc_type_sel = st.selectbox("Filter by document type", doc_types)
        doc_type_filter = None if doc_type_sel == "(all)" else doc_type_sel

        if st.button("🗑️ Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()

        st.markdown("---")
        st.caption(f"User: **{user['username']}**")
        st.caption(f"Role: **{user.get('role', 'analyst')}**")

        # Per-category indexed doc counts
        store = st.session_state.store or VectorStore()
        st.markdown("**Indexed chunks per category:**")
        for cat in allowed:
            stats = store.collection_stats(cat)
            st.caption(f"• {cat}: {stats['chunk_count']} chunks")

    # Chat display
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📄 Sources ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"**{s['file']}** (p.{s['page']}) — "
                            f"Category: `{s['category']}` | Type: `{s['doc_type']}` | Score: {s['score']}"
                        )

    # Input
    query = st.chat_input("Ask a question about your documents...")
    if query:
        if not selected_cats:
            st.warning("Please select at least one category to search.")
            return

        # Show user message immediately
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Build conversation context for Claude (last 6 turns)
        history_pairs = []
        recent = st.session_state.chat_history[-12:-1]  # exclude current user msg
        for h in recent:
            history_pairs.append({"role": h["role"], "content": h["content"]})

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                agent = get_chat_agent()
                result = agent.chat(
                    query=query,
                    allowed_categories=allowed,
                    selected_categories=selected_cats,
                    doc_type_filter=doc_type_filter,
                    conversation_history=history_pairs,
                )

            if result["error"]:
                response_text = f"⚠️ {result['error']}"
                sources = []
            else:
                response_text = result["response"]
                sources = result.get("sources", [])

            st.markdown(response_text)
            if sources:
                with st.expander(f"📄 Sources ({len(sources)})"):
                    for s in sources:
                        st.markdown(
                            f"**{s['file']}** (p.{s['page']}) — "
                            f"Category: `{s['category']}` | Type: `{s['doc_type']}` | Score: {s['score']}"
                        )

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response_text,
            "sources": sources,
        })


# ------------------------------------------------------------------
# Navigation
# ------------------------------------------------------------------

def nav_sidebar():
    if not st.session_state.authenticated:
        return

    user = st.session_state.user
    with st.sidebar:
        st.markdown(f"### 🛢️ ONG RAG")
        st.markdown(f"**{user['username']}** ({user.get('role', 'analyst')})")
        st.markdown("---")

        if st.button("💬 Chat", use_container_width=True):
            st.session_state.page = "chat"
            st.rerun()
        if st.button("📥 Ingest Documents", use_container_width=True):
            st.session_state.page = "ingest"
            st.rerun()
        st.markdown("---")
        if st.button("🚪 Sign Out", use_container_width=True):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    init_session()

    if not st.session_state.authenticated:
        page_login()
        return

    nav_sidebar()

    page = st.session_state.page
    if page == "chat":
        page_chat()
    elif page == "ingest":
        page_ingest()
    else:
        page_chat()


if __name__ == "__main__":
    main()
