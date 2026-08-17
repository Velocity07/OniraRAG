import os
import time
import uuid
import pandas as pd
import streamlit as st
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent import (
    DATA_DIR,
    DB_DIR,
    app,
    embeddings,
    stream_answer_generator,
    vector_store,
)
from multimodal_loader import load_pdf_with_visuals
import database as db

# =========================================================
# 1. PAGE SETUP & DATABASE INITIALIZATION
# =========================================================
st.set_page_config(
    page_title="OniraRAG | Enterprise Intelligence Engine",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

db.init_db()

THEMES = {
    "🌌 Aurora Cyber (Cyan / Indigo / Magenta)": {
        "bg": "radial-gradient(ellipse at top left, #0f172a 0%, #030712 100%)",
        "sidebar_bg": "#070b14",
        "primary": "#38bdf8",
        "secondary": "#818cf8",
        "grad": "linear-gradient(-45deg, #06b6d4, #3b82f6, #8b5cf6, #ec4899, #06b6d4)",
        "border": "rgba(56, 189, 248, 0.25)",
        "glow": "rgba(56, 189, 248, 0.15)",
        "card_bg": "rgba(15, 23, 42, 0.65)",
    },
    "🏜️ Siltstone Earth (Ochre / Peach / Sand)": {
        "bg": "radial-gradient(ellipse at top left, #1f1811 0%, #0c0a07 100%)",
        "sidebar_bg": "#120e0a",
        "primary": "#FFB16E",
        "secondary": "#CCA25A",
        "grad": "linear-gradient(-45deg, #FFB16E, #CCA25A, #FFF5B8, #CBBD93, #FFB16E)",
        "border": "rgba(255, 177, 110, 0.3)",
        "glow": "rgba(204, 162, 90, 0.2)",
        "card_bg": "rgba(31, 24, 17, 0.75)",
    },
    "🌿 Neon Emerald (Mint / Teal / Cobalt)": {
        "bg": "radial-gradient(ellipse at top left, #062319 0%, #020b08 100%)",
        "sidebar_bg": "#03110c",
        "primary": "#10b981",
        "secondary": "#34d399",
        "grad": "linear-gradient(-45deg, #10b981, #06b6d4, #3b82f6, #a3e635, #10b981)",
        "border": "rgba(16, 185, 129, 0.25)",
        "glow": "rgba(16, 185, 129, 0.15)",
        "card_bg": "rgba(6, 35, 25, 0.65)",
    },
    "🔥 Cosmic Sunset (Amber / Orange / Crimson)": {
        "bg": "radial-gradient(ellipse at top left, #221008 0%, #0c0502 100%)",
        "sidebar_bg": "#120703",
        "primary": "#f59e0b",
        "secondary": "#f97316",
        "grad": "linear-gradient(-45deg, #f59e0b, #f97316, #ef4444, #ec4899, #f59e0b)",
        "border": "rgba(245, 158, 11, 0.25)",
        "glow": "rgba(245, 158, 11, 0.15)",
        "card_bg": "rgba(34, 16, 8, 0.65)",
    },
    "🔮 Mystic Nebula (Violet / Fuchsia / Electric Blue)": {
        "bg": "radial-gradient(ellipse at top left, #1a0b2e 0%, #080312 100%)",
        "sidebar_bg": "#0e051a",
        "primary": "#a855f7",
        "secondary": "#ec4899",
        "grad": "linear-gradient(-45deg, #a855f7, #6366f1, #ec4899, #38bdf8, #a855f7)",
        "border": "rgba(168, 85, 247, 0.25)",
        "glow": "rgba(168, 85, 247, 0.15)",
        "card_bg": "rgba(26, 11, 46, 0.65)",
    }
}

# =========================================================
# 2. PERSISTENT STATE INITIALIZATION
# =========================================================
if "sessions" not in st.session_state:
    loaded_sessions = db.get_all_sessions()
    if not loaded_sessions:
        fresh_id = str(uuid.uuid4())[:8]
        ts = time.strftime("%H:%M")
        db.save_session(fresh_id, "✨ New Inquiry", ts)
        st.session_state.sessions = {fresh_id: {
            "title": "✨ New Inquiry", "timestamp": ts, "messages": []}}
        st.session_state.active_session_id = fresh_id
    else:
        for s_id in loaded_sessions:
            loaded_sessions[s_id]["messages"] = db.get_messages_for_session(
                s_id)
        st.session_state.sessions = loaded_sessions
        st.session_state.active_session_id = list(loaded_sessions.keys())[-1]

if "vector_search_val" not in st.session_state:
    st.session_state.vector_search_val = ""

if "vector_audit_log" not in st.session_state:
    st.session_state.vector_audit_log = db.get_vector_audit_logs()

# =========================================================
# 3. SIDEBAR: THEMES & MULTI-FORMAT / MULTIMODAL INGESTION
# =========================================================
with st.sidebar:
    st.markdown("""
        <div style="font-size:1.65rem; font-weight:800; letter-spacing:-0.03em;">
            <span class="animated-brand">OniraRAG</span>
        </div>
    """, unsafe_allow_html=True)
    st.caption("Cyclic Autonomous Knowledge Mesh")

    st.markdown("""
        <div style="display:flex; align-items:center; gap:8px; margin: 4px 0 16px 0;">
            <div style="width:8px; height:8px; background-color:#10b981; border-radius:50%; box-shadow: 0 0 10px #10b981;"></div>
            <span style="font-size:0.8rem; color:#10b981; font-weight:600;">Engine Active • Air-Gapped</span>
        </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("#### 🎨 Active UI Theme")
    selected_theme_name = st.selectbox(
        "Choose Dashboard Palette:",
        options=list(THEMES.keys()),
        index=0,
        label_visibility="collapsed"
    )
    theme = THEMES[selected_theme_name]

    st.divider()
    st.markdown("#### 📥 Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload enterprise documents",
        type=["pdf", "txt", "docx", "csv", "xlsx", "xls", "md"],
        accept_multiple_files=True,
        help="Supports PDF (with Moondream vision figure parsing), TXT, DOCX, CSV, Excel, and Markdown."
    )

    if st.button("⚡ Ingest into Knowledge Store", use_container_width=True, type="primary"):
        if uploaded_files:
            progress_bar = st.progress(0)
            status_text = st.empty()

            os.makedirs(DATA_DIR, exist_ok=True)
            incoming_docs = []

            for idx, uploaded_file in enumerate(uploaded_files):
                filename = uploaded_file.name
                target_path = os.path.join(DATA_DIR, filename)
                with open(target_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                try:
                    if filename.endswith(".pdf"):
                        status_text.text(
                            f"Extracting text & visual diagrams from {filename} with Moondream...")
                        incoming_docs.extend(
                            load_pdf_with_visuals(target_path))
                    elif filename.endswith(".docx"):
                        status_text.text(f"Extracting Word doc {filename}...")
                        loader = Docx2txtLoader(target_path)
                        incoming_docs.extend(loader.load())
                    elif filename.endswith(".csv"):
                        status_text.text(
                            f"Extracting CSV tabular data {filename}...")
                        loader = CSVLoader(target_path, encoding="utf-8")
                        incoming_docs.extend(loader.load())
                    elif filename.endswith((".xlsx", ".xls")):
                        status_text.text(
                            f"Extracting Excel spreadsheet {filename}...")
                        df = pd.read_excel(target_path)
                        csv_temp = target_path + ".csv"
                        df.to_csv(csv_temp, index=False)
                        loader = CSVLoader(csv_temp, encoding="utf-8")
                        incoming_docs.extend(loader.load())
                        if os.path.exists(csv_temp):
                            os.remove(csv_temp)
                    else:
                        status_text.text(f"Extracting text file {filename}...")
                        loader = TextLoader(target_path, encoding="utf-8")
                        incoming_docs.extend(loader.load())
                except Exception as file_err:
                    st.error(f"Error parsing {filename}: {file_err}")

                progress_bar.progress((idx + 1) / len(uploaded_files))

            if incoming_docs:
                status_text.text(
                    "Splitting text and generating semantic embeddings...")
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500, chunk_overlap=50)
                splits = splitter.split_documents(incoming_docs)

                vector_store.add_documents(splits)
                time.sleep(0.4)
                progress_bar.empty()
                status_text.empty()
                st.success(
                    f"✓ Embedded {len(splits)} chunks across {len(uploaded_files)} files to ChromaDB.")
        else:
            st.warning("Please upload one or more files first.")

    st.divider()
    st.markdown("#### 🛡️ Hardware Profile")
    st.markdown("• **Compute:** `Local CUDA GPU`")
    st.markdown("• **LLM Core:** `Qwen2.5-1.5B (GGUF)`")
    st.markdown("• **Embedder:** `Nomic Embed Text`")
    st.markdown("• **Vision Core:** `Moondream (Ollama)`")
    st.markdown("• **Vector Engine:** `ChromaDB SSD`")

    st.divider()
    if st.button("🗑️ Reset Vector Knowledge Base", type="secondary", use_container_width=True):
        try:
            vector_store.delete_collection()
            db.clear_all_vector_audits()
            st.session_state.vector_audit_log = []
            st.success("Vector collection and audit history purged cleanly.")
        except Exception as err:
            st.info(f"Reset notice: {err}")

# =========================================================
# 4. DYNAMIC CHROMATIC STYLESHEET & CLAUDE ANIMATIONS
# =========================================================
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    * {{
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    
    code, pre {{
        font-family: 'JetBrains Mono', monospace !important;
    }}

    .stApp {{
        background: {theme['bg']};
        color: #f8fafc;
    }}

    section[data-testid="stSidebar"] {{
        background-color: {theme['sidebar_bg']} !important;
        border-right: 1px solid {theme['border']};
    }}

    @keyframes chromaFlow {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}

    .animated-brand {{
        background: {theme['grad']};
        background-size: 300% 300%;
        animation: chromaFlow 6s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
    }}

    .dashboard-hero {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1.15rem 1.65rem;
        background: {theme['card_bg']};
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid {theme['border']};
        border-top: 2px solid {theme['primary']};
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), 0 0 20px {theme['glow']};
    }}

    .telemetry-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #cbd5e1;
    }}

    .glass-card {{
        background: {theme['card_bg']};
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        transition: all 0.25s ease;
    }}
    .glass-card:hover {{
        border-color: {theme['primary']};
        transform: translateY(-2px);
    }}

    .citation-box {{
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid {theme['primary']};
        border-radius: 0 10px 10px 0;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0;
        font-size: 0.88rem;
        color: #e2e8f0;
        line-height: 1.6;
    }}

    /* CLAUDE-STYLE ANIMATED THINKING WIDGET */
    @keyframes claudeShimmer {{
        0% {{ background-position: -200% 0; }}
        100% {{ background-position: 200% 0; }}
    }}

    @keyframes orbitalSpin {{
        0% {{ transform: rotate(0deg) scale(1); }}
        50% {{ transform: rotate(180deg) scale(1.1); }}
        100% {{ transform: rotate(360deg) scale(1); }}
    }}

    @keyframes pulseWave {{
        0%, 100% {{ opacity: 0.35; transform: scale(0.85); }}
        50% {{ opacity: 1; transform: scale(1.15); }}
    }}

    .claude-thinking-container {{
        display: inline-flex;
        align-items: center;
        gap: 12px;
        padding: 10px 18px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid {theme['border']};
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25), 0 0 15px {theme['glow']};
        margin: 6px 0 14px 0;
    }}

    .claude-orb {{
        width: 14px;
        height: 14px;
        border-radius: 50%;
        background: {theme['grad']};
        background-size: 200% 200%;
        animation: orbitalSpin 3s linear infinite;
        box-shadow: 0 0 10px {theme['primary']};
    }}

    .claude-shimmer-text {{
        font-size: 0.92rem;
        font-weight: 600;
        background: linear-gradient(90deg, #94a3b8 0%, {theme['primary']} 40%, #ffffff 50%, {theme['secondary']} 60%, #94a3b8 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: claudeShimmer 2.8s linear infinite;
        letter-spacing: -0.01em;
    }}

    .claude-dot-pulse {{
        display: inline-flex;
        gap: 4px;
        align-items: center;
    }}

    .claude-dot-pulse span {{
        width: 4.5px;
        height: 4.5px;
        border-radius: 50%;
        background-color: {theme['primary']};
        animation: pulseWave 1.4s infinite ease-in-out both;
    }}
    .claude-dot-pulse span:nth-child(1) {{ animation-delay: -0.32s; }}
    .claude-dot-pulse span:nth-child(2) {{ animation-delay: -0.16s; }}
    .claude-dot-pulse span:nth-child(3) {{ animation-delay: 0s; }}

    .claude-completed-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.8rem;
        color: #94a3b8;
        padding: 4px 10px;
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 12px;
    }}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 5. TOP EXECUTIVE DASHBOARD BANNER
# =========================================================
indexed_file_count = len(os.listdir(
    DATA_DIR)) if os.path.exists(DATA_DIR) else 0

st.markdown(f"""
<div class="dashboard-hero">
    <div>
        <div style="font-size:1.35rem; font-weight:800;">
            <span class="animated-brand">OniraRAG System Dashboard</span>
        </div>
        <div style="font-size:0.83rem; color:#94a3b8; margin-top:2px;">
            Self-Correcting Retrieval Engine with Multimodal Vision, Persistent SQLite Storage & Hybrid Search
        </div>
    </div>
    <div style="display:flex; gap:10px; align-items:center;">
        <span class="telemetry-pill">📁 Indexed Files: <b style="color:{theme['primary']};">{indexed_file_count}</b></span>
        <span class="telemetry-pill">🔒 Security: <b style="color:{theme['secondary']};">Zero-Egress</b></span>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 6. SECTION TABS
# =========================================================
tab_chat, tab_explorer, tab_arch = st.tabs([
    "💬 Executive Intelligence Chat",
    "📑 Vector Index & Passage Explorer",
    "🕸️ LangGraph Architecture Visualizer"
])

# ---------------------------------------------------------
# TAB 1: EXECUTIVE CHAT WITH ANIMATED THINKING & TOKEN STREAMING
# ---------------------------------------------------------
with tab_chat:
    col_main_chat, col_history = st.columns([3.3, 1.2], gap="medium")

    # --- RIGHT PANEL: PERSISTENT SESSION DRAWER ---
    with col_history:
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <span style="font-size:0.95rem; font-weight:700; color:#e2e8f0;">🗂️ Session History</span>
            <span style="font-size:0.75rem; color:#94a3b8;">{len(st.session_state.sessions)} saved</span>
        </div>
        """, unsafe_allow_html=True)

        if st.button("➕ New Chat Session", use_container_width=True, type="primary"):
            new_id = str(uuid.uuid4())[:8]
            ts = time.strftime("%H:%M")
            db.save_session(new_id, "✨ New Inquiry", ts)
            st.session_state.sessions[new_id] = {
                "title": "✨ New Inquiry",
                "messages": [],
                "timestamp": ts
            }
            st.session_state.active_session_id = new_id
            st.rerun()

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        with st.container():
            session_keys = list(st.session_state.sessions.keys())
            for s_id in reversed(session_keys):
                sess = st.session_state.sessions[s_id]
                is_active = (s_id == st.session_state.active_session_id)

                c_btn, c_del = st.columns([4, 1])
                with c_btn:
                    btn_label = f"{'🟢 ' if is_active else ''}{sess['title']}"
                    if st.button(btn_label, key=f"sel_{s_id}", use_container_width=True):
                        st.session_state.active_session_id = s_id
                        st.rerun()
                with c_del:
                    if st.button("🗑️", key=f"del_{s_id}", help="Permanently delete session"):
                        db.delete_session(s_id)
                        del st.session_state.sessions[s_id]
                        if not st.session_state.sessions:
                            fresh_id = str(uuid.uuid4())[:8]
                            ts = time.strftime("%H:%M")
                            db.save_session(fresh_id, "✨ New Inquiry", ts)
                            st.session_state.sessions[fresh_id] = {
                                "title": "✨ New Inquiry",
                                "messages": [],
                                "timestamp": ts
                            }
                            st.session_state.active_session_id = fresh_id
                        elif st.session_state.active_session_id == s_id:
                            st.session_state.active_session_id = list(
                                st.session_state.sessions.keys())[0]
                        st.rerun()

        # Export Report Button
        active_sess_data = st.session_state.sessions[st.session_state.active_session_id]
        if active_sess_data["messages"]:
            st.markdown("---")
            report_lines = [
                f"# OniraRAG Synthesis Report: {active_sess_data['title']}\n"]
            for m in active_sess_data["messages"]:
                report_lines.append(
                    f"### {m['role'].upper()}:\n{m['content']}\n")
            report_text = "\n".join(report_lines)

            st.download_button(
                label="📥 Export Briefing (MD)",
                data=report_text,
                file_name=f"OniraRAG_Report_{st.session_state.active_session_id}.md",
                mime="text/markdown",
                use_container_width=True
            )

    # --- LEFT PANEL: ACTIVE CHAT STREAM ---
    with col_main_chat:
        current_session = st.session_state.sessions[st.session_state.active_session_id]

        if not current_session["messages"]:
            st.markdown("##### 🚀 Fast Inquiries")
            col_1, col_2, col_3 = st.columns(3)
            with col_1:
                if st.button("📘 Primary guidelines in my docs?", use_container_width=True):
                    st.session_state.preset_query = "What are the primary rules, policies, or guidelines described in the documents?"
            with col_2:
                if st.button("⚙️ Difference between supervised and unsupervised?", use_container_width=True):
                    st.session_state.preset_query = "What is the difference between supervised and unsupervised learning according to the book?"
            with col_3:
                if st.button("🔍 Top AI breakthroughs recently?", use_container_width=True):
                    st.session_state.preset_query = "What were the top artificial intelligence breakthroughs recently?"

        for msg in current_session["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "traces" in msg:
                    with st.expander("🔍 Trace Agent Decisions & Evidence"):
                        trace = msg["traces"]
                        col_a, col_b = st.columns(2)
                        grade_val = trace.get("is_relevant", "no")
                        src_label = "Local Vectors (Hybrid)" if "local" in trace.get(
                            "source_type", "") else "Web Search"
                        col_a.metric("Relevance Grade", "PASSED" if grade_val ==
                                     "yes" else "FILTERED", delta=src_label)
                        col_b.metric("Search Iterations",
                                     trace.get("retry_count", 0))

                        st.markdown("---")
                        st.markdown("**Retrieved Source Evidence:**")
                        for i, doc in enumerate(trace.get("documents", []), 1):
                            st.markdown(
                                f'<div class="citation-box"><b>Passage [{i}]:</b><br>{doc}</div>', unsafe_allow_html=True)

        user_prompt = st.chat_input(
            "Ask a question about your documents, visual charts, or search the web...")

        if "preset_query" in st.session_state:
            user_prompt = st.session_state.pop("preset_query")

        if user_prompt:
            if not current_session["messages"]:
                snippet = user_prompt.strip()
                new_title = snippet[:24] + ("..." if len(snippet) > 24 else "")
                current_session["title"] = new_title
                db.save_session(st.session_state.active_session_id,
                                new_title, current_session["timestamp"])

            st.chat_message("user").markdown(user_prompt)
            current_session["messages"].append(
                {"role": "user", "content": user_prompt})
            db.save_message(st.session_state.active_session_id,
                            "user", user_prompt)

            with st.chat_message("assistant"):
                thinking_slot = st.empty()

                # Render Claude-Style Animated Thinking Widget
                thinking_slot.markdown(f"""
                <div class="claude-thinking-container">
                    <div class="claude-orb"></div>
                    <div class="claude-shimmer-text">Thinking & verifying knowledge mesh</div>
                    <div class="claude-dot-pulse">
                        <span></span><span></span><span></span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Execute LangGraph Pipeline
                inputs = {"question": user_prompt, "retry_count": 0}
                result = app.invoke(inputs)

                # Convert Thinking Widget to Grounded Status Pill
                src_type_title = "Local Hybrid Mesh" if "local" in result.get(
                    "source_type", "") else "Live Web Intelligence"
                thinking_slot.markdown(f"""
                <div class="claude-completed-pill">
                    <span style="color:{theme['primary']}; font-size:0.75rem;">✦</span> Thought for a few seconds • Grounded via {src_type_title}
                </div>
                """, unsafe_allow_html=True)

                # Stream Output Tokens in Real Time
                output_answer = st.write_stream(
                    stream_answer_generator(result))

                # Decision Trace Expander
                with st.expander("🔍 Trace Agent Decisions & Evidence"):
                    col_a, col_b = st.columns(2)
                    grade_val = result.get("is_relevant", "no")
                    src_label = "Local Vectors (Hybrid)" if "local" in result.get(
                        "source_type", "") else "Web Search"
                    col_a.metric("Relevance Grade", "PASSED" if grade_val ==
                                 "yes" else "FILTERED", delta=src_label)
                    col_b.metric("Search Iterations",
                                 result.get("retry_count", 0))

                    st.markdown("---")
                    st.markdown("**Retrieved Source Evidence:**")
                    for i, doc in enumerate(result.get("documents", []), 1):
                        st.markdown(
                            f'<div class="citation-box"><b>Passage [{i}]:</b><br>{doc}</div>', unsafe_allow_html=True)

            current_session["messages"].append({
                "role": "assistant",
                "content": output_answer,
                "traces": result
            })
            db.save_message(st.session_state.active_session_id,
                            "assistant", output_answer, result)
            st.rerun()

# ---------------------------------------------------------
# TAB 2: VECTOR INDEX & PERSISTENT AUDIT HUB
# ---------------------------------------------------------
with tab_explorer:
    st.markdown("### 📑 Real-Time Vector Index Explorer & Audit Hub")
    st.caption(
        "Inspect and audit indexed text chunks directly from ChromaDB with persistent SQLite query tracking.")

    col_search_main, col_search_audit = st.columns([3.2, 1.3], gap="medium")

    # --- RIGHT PANEL: PERSISTENT AUDIT TRAIL ---
    with col_search_audit:
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <span style="font-size:0.95rem; font-weight:700; color:#e2e8f0;">📜 Audit Trail</span>
            <span style="font-size:0.75rem; color:#94a3b8;">{len(st.session_state.vector_audit_log)} searches</span>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🗑️ Clear Entire Audit Log", key="clear_all_audit", use_container_width=True):
            db.clear_all_vector_audits()
            st.session_state.vector_audit_log = []
            st.rerun()

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        if not st.session_state.vector_audit_log:
            st.info("No recent vector searches.")
        else:
            for item in reversed(st.session_state.vector_audit_log):
                item_id = item["id"]
                q_text = item["query"]
                q_time = item["timestamp"]
                q_count = item["matches"]

                c_chip, c_trash = st.columns([4, 1])
                with c_chip:
                    if st.button(f"🔍 {q_text[:16]}.. ({q_count})", key=f"re_vec_{item_id}", use_container_width=True, help=f"Search: '{q_text}' at {q_time}"):
                        st.session_state.vector_search_val = q_text
                        st.rerun()
                with c_trash:
                    if st.button("🗑️", key=f"del_vec_{item_id}", help="Delete this log item"):
                        db.delete_vector_audit(item_id)
                        st.session_state.vector_audit_log = [
                            x for x in st.session_state.vector_audit_log if x["id"] != item_id]
                        st.rerun()

    # --- LEFT PANEL: ACTIVE VECTOR SEARCH & CLEAR ---
    with col_search_main:
        c_input, c_clear = st.columns([4.2, 1], gap="small")
        with c_input:
            active_search = st.text_input(
                "Direct Semantic Vector Query:",
                value=st.session_state.vector_search_val,
                placeholder="Type keywords (e.g., 'unsupervised learning', 'FIGURE/CHART', 'decision tree')...",
                label_visibility="collapsed"
            )
        with c_clear:
            if st.button("🧹 Clear Results", use_container_width=True):
                st.session_state.vector_search_val = ""
                st.rerun()

        if active_search:
            st.session_state.vector_search_val = active_search
            matched_chunks = vector_store.similarity_search(active_search, k=4)

            if not any(x["query"].lower() == active_search.lower() for x in st.session_state.vector_audit_log):
                ts = time.strftime("%H:%M")
                db.save_vector_audit(active_search, len(matched_chunks), ts)
                st.session_state.vector_audit_log = db.get_vector_audit_logs()

            st.markdown(
                f"**Found {len(matched_chunks)} closest matching text chunks for: `{active_search}`**")

            for idx, chunk in enumerate(matched_chunks, 1):
                st.markdown(f"""
                <div class="glass-card">
                    <div style="font-size:0.75rem; color:{theme['primary']}; font-weight:700; text-transform:uppercase;">Vector Chunk #{idx}</div>
                    <div style="margin-top:8px; font-size:0.92rem; color:#e2e8f0; line-height:1.6;">{chunk.page_content}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info(
                "Enter any concept above or click a past search from the **Audit Trail** to inspect indexed vectors.")

# ---------------------------------------------------------
# TAB 3: LANGGRAPH ARCHITECTURE VISUALIZER
# ---------------------------------------------------------
with tab_arch:
    st.markdown("### 🕸️ OniraRAG Cyclic State Execution")
    st.caption(
        "How your stateful LangGraph engine operates locally without cloud APIs.")

    col_chart, col_details = st.columns([1.2, 1])

    with col_chart:
        st.markdown("""
```mermaid
flowchart TD
    Start([User Input]) --> Ingest[Node: Hybrid Search ChromaDB + BM25]
    Ingest --> Rerank[Node: FlashRank Neural Re-Ranking]
    Rerank --> Grade{Node: Document Grader}
    Grade -- "Pass (Relevant)" --> Synth[Node: Live Token Streaming]
    Grade -- "Fail (Irrelevant)" --> Router{Retry Count < 1?}
    Router -- "Yes" --> Rewrite[Node: Query Optimizer]
    Rewrite --> Ingest
    Router -- "No" --> Web[Node: Live Web Fallback]
    Web --> Synth
    Synth --> Deliver([Deliver Grounded Output])
    """)
        with col_details:
            st.markdown(f"""
    <div class="glass-card">
        <h4 style="color:{theme['primary']}; margin-top:0;">🛡️ Core Architectural Safeguards</h4>
        <p><b>1. Multimodal Parsing:</b> Automatically extracts and transcribes figures and plots with Moondream.</p>
        <p><b>2. Persistent SQLite State:</b> Conversations, metadata, and audit logs persist across reboots.</p>
        <p><b>3. Hybrid & Re-Ranked:</b> Merges BM25 lexical precision with ChromaDB vectors via FlashRank.</p>
        <p><b>4. Live Web Fallback:</b> Automatically searches the web when local knowledge fails grading.</p>
        <p><b>5. Intelligence Export:</b> Download compiled Markdown briefings of entire session runs.</p>
    </div>
    """, unsafe_allow_html=True)
