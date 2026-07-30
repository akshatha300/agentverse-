from models.schema import QueryIntent
from memory.vector_store import VectorStore
from memory.entity_graph import EntityGraphManager
from memory.db_manager import DatabaseManager
from ingestion.tts_engine import TTSEngine
from ingestion.system_scanner import SystemFileScanner
from ingestion.pipeline import IngestionPipeline
from ingestion.audio_transcriber import AudioTranscriber
from agent.supervisor_agent import SupervisorAgent
import streamlit as st
import threading
import subprocess
import os
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _async_launch(p_str: str):
    try:
        p = Path(p_str).resolve()
        if sys.platform == "win32":
            os.startfile(str(p))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception as e:
        print(f"Error launching file {p_str}: {e}")


def open_local_file_in_os(file_path: str) -> tuple:
    """Instantly opens a real local file on the operating system asynchronously."""
    try:
        if not file_path:
            return False, "No file path specified."

        p = Path(file_path)

        if not p.exists():
            # Search user Explorer directories (Desktop, Downloads, Documents)
            found = False
            for u_dir in SystemFileScanner.get_standard_user_directories().values():
                candidate = u_dir / p.name
                if candidate.exists():
                    p = candidate
                    found = True
                    break
            if not found:
                return False, f"File not found on system: {p.name}"

        target_path_str = str(p.resolve())
        threading.Thread(
            target=_async_launch,
            args=(
                target_path_str,
            ),
            daemon=True).start()
        return True, f"Launching '{p.name}' in system viewer..."
    except Exception as e:
        return False, f"Failed to open file: {e}"


# Streamlit Page Configuration
st.set_page_config(
    page_title="Personal Multi-Modal Knowledge Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Theme CSS matching exact Cortex UI reference
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    /* Global Dark Theme Background */
    .stApp {
        background-color: #121215 !important;
        color: #f4f4f5 !important;
        font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif !important;
    }

    /* Force dark theme text across all elements, paragraphs, headers, spans, labels */
    html, body, .stApp, .stMarkdown, p, span, div, label, h1, h2, h3, h4, h5, h6, li {
        color: #f4f4f5 !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }

    .stCaption, [data-testid="stCaptionContainer"], .stCaption p, .stCaption span {
        color: #a1a1aa !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f4f4f5 !important;
    }

    label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span {
        color: #e4e4e7 !important;
        font-weight: 600 !important;
    }

    .stCheckbox label span, .stRadio label span, [data-testid="stCheckbox"] span {
        color: #d4d4d8 !important;
        font-weight: 500 !important;
    }

    /* Inputs & Text Area Dark Theme */
    .stTextInput input, .stTextArea textarea {
        color: #ffffff !important;
        background-color: #1a1a1e !important;
        border: 1px solid #2e2e38 !important;
        border-radius: 10px !important;
        padding: 12px 16px !important;
    }

    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 1px #2563eb !important;
    }

    .stTextInput input::placeholder {
        color: #61616e !important;
    }

    /* Expander Dark Styling */
    [data-testid="stExpander"] {
        background-color: #18181c !important;
        border: 1px solid #2e2e38 !important;
        border-radius: 12px !important;
    }

    [data-testid="stExpander"] summary span, [data-testid="stExpander"] summary div {
        color: #e4e4e7 !important;
        font-weight: 600 !important;
    }

    [data-testid="stExpander"] [data-testid="stExpanderDetails"] * {
        color: #d4d4d8 !important;
    }

    /* Buttons Dark Styling */
    div.stButton > button:not([kind="primary"]) {
        background-color: #1a1a1e !important;
        color: #e4e4e7 !important;
        border: 1px solid #2e2e38 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    div.stButton > button:not([kind="primary"]):hover {
        background-color: #27272a !important;
        color: #ffffff !important;
        border-color: #3f3f46 !important;
    }

    [data-testid="stFileUploader"] {
        background-color: #18181c !important;
        border: 1px dashed #3f3f46 !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }

    [data-testid="stFileUploader"] * {
        color: #d4d4d8 !important;
    }

    code, pre {
        color: #60a5fa !important;
        background-color: #141418 !important;
        border: 1px solid #27272a !important;
    }

    /* Sidebar Container Dark */
    [data-testid="stSidebar"] {
        background-color: #141417 !important;
        border-right: 1px solid #232328 !important;
        padding-top: 1.2rem !important;
    }

    /* Sidebar Brand Header (Cortex) */
    .sidebar-cortex-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 24px;
        padding: 0 4px;
    }
    .cortex-logo-icon {
        width: 36px;
        height: 36px;
        background: #1e3a8a;
        color: #60a5fa;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        flex-shrink: 0;
    }
    .cortex-brand-title {
        font-size: 22px;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .cortex-brand-sub {
        font-size: 13px;
        color: #71717a !important;
        margin-top: 2px;
    }

    /* Sidebar Nav Item Styling */
    .nav-item {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 14px;
        border-radius: 10px;
        font-size: 14px;
        font-weight: 600;
        color: #a1a1aa;
        margin-bottom: 4px;
    }
    .nav-item.active {
        background-color: #1e3a8a !important;
        color: #ffffff !important;
    }

    /* Sidebar Metric Cards Dark */
    .metric-card-dark {
        background: #1c1c21;
        border: 1px solid #2e2e38;
        border-radius: 12px;
        padding: 12px 14px;
        text-align: left;
    }
    .metric-val-dark {
        font-size: 20px;
        font-weight: 800;
        color: #ffffff !important;
        line-height: 1.2;
    }
    .metric-lbl-dark {
        font-size: 12px;
        color: #71717a !important;
        font-weight: 500;
        margin-top: 2px;
    }

    /* Main Page Top Header */
    .main-header-row {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        margin-bottom: 24px;
        padding-top: 8px;
    }
    .main-header-title {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff !important;
        letter-spacing: -0.03em;
        margin-bottom: 4px;
    }
    .main-header-sub {
        font-size: 15px;
        color: #a1a1aa !important;
    }
    .system-status-pill {
        background: rgba(34, 197, 94, 0.12);
        color: #4ade80 !important;
        border: 1px solid rgba(34, 197, 94, 0.3);
        border-radius: 9999px;
        padding: 6px 14px;
        font-size: 13px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    /* Search Hero Card Container */
    .search-hero-card {
        background: #18181c;
        border: 1px solid #2e2e38;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }
    .search-hero-label {
        font-size: 14px;
        font-weight: 600;
        color: #a1a1aa !important;
        margin-bottom: 12px;
    }

    /* Streamlit Tabs Styling matching Cortex Design */
    .stTabs [data-baseweb="tab-list"] {
        gap: 28px !important;
        background-color: transparent !important;
        padding: 0 !important;
        border-bottom: 1px solid #27272a !important;
        margin-bottom: 24px !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px !important;
        font-weight: 600 !important;
        color: #71717a !important;
        padding: 10px 0 !important;
        background-color: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        transition: all 0.2s ease !important;
    }
    .stTabs [aria-selected="true"] {
        color: #ffffff !important;
        font-weight: 700 !important;
        border-bottom: 2px solid #2563eb !important;
        background-color: transparent !important;
    }

    /* Primary Button Styling */
    div.stButton > button[kind="primary"] {
        background: #2563eb !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 22px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #1d4ed8 !important;
        transform: translateY(-1px);
    }

    /* Result Cards & Timeline Cards Dark */
    .result-card-dark, .timeline-card-v2 {
        background-color: #18181c;
        border: 1px solid #2e2e38;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 12px;
    }
    .result-title-dark, .timeline-filename-v2 {
        color: #ffffff !important;
        font-size: 16px;
        font-weight: 700;
    }
    .result-path-dark {
        color: #60a5fa !important;
        font-family: monospace;
        font-size: 13px;
        background: #141417;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid #27272a;
        margin: 6px 0;
        word-break: break-all;
    }

    /* Intent Badges Dark */
    .badge-intent-locational {
        background-color: rgba(3, 105, 161, 0.2);
        color: #38bdf8 !important;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 13px;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .badge-intent-temporal {
        background-color: rgba(180, 83, 9, 0.2);
        color: #fbbf24 !important;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 13px;
        border: 1px solid rgba(251, 191, 36, 0.3);
    }
    .badge-intent-semantic {
        background-color: rgba(21, 128, 61, 0.2);
        color: #4ade80 !important;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 13px;
        border: 1px solid rgba(74, 222, 128, 0.3);
    }
    .badge-intent-synthesis {
        background-color: rgba(107, 33, 168, 0.2);
        color: #c084fc !important;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 13px;
        border: 1px solid rgba(192, 132, 252, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session Services & Sub-Agents
@st.cache_resource
def get_services():
    db = DatabaseManager()
    vector_store = VectorStore()
    entity_graph = EntityGraphManager(db)
    pipeline = IngestionPipeline(db, vector_store, entity_graph)
    supervisor_agent = SupervisorAgent(db, vector_store, entity_graph)
    audio_transcriber = AudioTranscriber()
    return db, vector_store, entity_graph, pipeline, supervisor_agent, audio_transcriber


db, vector_store, entity_graph, pipeline, supervisor_agent, audio_transcriber = get_services()
reasoning_engine = supervisor_agent


# Instant Non-Blocking Startup
if "auto_scanned" not in st.session_state:
    st.session_state["auto_scanned"] = True


# Sidebar Configuration & Knowledge Stats matching reference design
with st.sidebar:
    st.markdown("""
    <div class="sidebar-cortex-brand">
        <div class="cortex-logo-icon">🧠</div>
        <div>
            <div class="cortex-brand-title">Cortex</div>
            <div class="cortex-brand-sub">Unified knowledge platform</div>
        </div>
    </div>
    <div style="margin-bottom: 20px;">
        <div class="nav-item active">📊 Overview</div>
        <div class="nav-item">🔍 Search</div>
        <div class="nav-item">🕒 Timeline</div>
        <div class="nav-item">📁 Library</div>
    </div>
    <div style="font-size:13px; font-weight:600; color:#71717a; margin-bottom:12px;">Index stats</div>
    """, unsafe_allow_html=True)

    doc_count = db.get_document_count()
    chunk_count = db.get_chunk_count()
    entity_count = db.get_entity_count()
    events_count = len(db.get_all_temporal_events())

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="metric-card-dark"><div class="metric-val-dark">{doc_count:,}</div><div class="metric-lbl-dark">docs</div></div>',
            unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-card-dark" style="margin-top:8px;"><div class="metric-val-dark">{entity_count:,}</div><div class="metric-lbl-dark">entities</div></div>',
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            f'<div class="metric-card-dark"><div class="metric-val-dark">{chunk_count:,}</div><div class="metric-lbl-dark">chunks</div></div>',
            unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-card-dark" style="margin-top:8px;"><div class="metric-val-dark">{events_count:,}</div><div class="metric-lbl-dark">events</div></div>',
            unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)

    if st.button("🔄 Scan file explorer", type="primary", use_container_width=True):
        with st.spinner("Ingestion Agent scanning User File Explorer folders..."):
            total_scanned = 0
            for path_dir in SystemFileScanner.get_standard_user_directories().values():
                if path_dir.exists():
                    res = supervisor_agent.ingestion_agent.execute_task(
                        path_dir, action="scan_directory")
                    total_scanned += res.get('processed_files', 0)
            st.success(
                f"Scan Complete! Discovered & processed {total_scanned} files across File Explorer.")
            st.rerun()

    if st.button("🗑️ Clear index", use_container_width=True):
        db.clear_database()
        st.warning("Memory Index cleared!")
        st.rerun()


# Main Content Header matching reference image
st.markdown("""
<div class="main-header-row">
    <div>
        <div class="main-header-title">Knowledge overview</div>
        <div class="main-header-sub">Search across pdfs, transcripts, vision OCR, and chat exports.</div>
    </div>
    <div>
        <span class="system-status-pill">● All systems operational</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Workspace Tabs matching exact reference layout
tab_search, tab_timeline, tab_documents = st.tabs([
    "Search",
    "Timeline",
    "Library"
])

# Helper for file icon & format badge mapping
def get_file_icon(source_type: str) -> str:
    s_type = str(source_type).lower()
    if "audio" in s_type:
        return "🎙️"
    elif "image" in s_type or "ocr" in s_type:
        return "🖼️"
    elif "chat" in s_type or "whatsapp" in s_type or "slack" in s_type:
        return "💬"
    return "📄"


def get_file_format_badge_html(file_name_or_path: str) -> str:
    ext = Path(file_name_or_path).suffix.lower()
    fname_lower = str(file_name_or_path).lower()

    if ext == ".pdf" or "pdf" in fname_lower:
        bg, color, label = "rgba(220, 38, 38, 0.15)", "#f87171", "PDF"
    elif ext in [".docx", ".doc"] or "doc" in fname_lower or "notes" in fname_lower:
        bg, color, label = "rgba(2, 132, 199, 0.15)", "#38bdf8", "DOC"
    elif ext in [".pptx", ".ppt"] or "ppt" in fname_lower or "presentation" in fname_lower or "deck" in fname_lower:
        bg, color, label = "rgba(180, 83, 9, 0.15)", "#fbbf24", "PPT"
    elif ext in [".xlsx", ".xls", ".csv"] or "xls" in fname_lower or "sheet" in fname_lower or "budget" in fname_lower:
        bg, color, label = "rgba(22, 163, 74, 0.15)", "#4ade80", "XLS"
    elif ext in [".mp3", ".wav", ".m4a", ".aac"] or "audio" in fname_lower or "voice" in fname_lower or "lecture" in fname_lower:
        bg, color, label = "rgba(124, 58, 237, 0.15)", "#c084fc", "AUD"
    elif ext in [".png", ".jpg", ".jpeg", ".webp"] or "image" in fname_lower or "ocr" in fname_lower or "receipt" in fname_lower:
        bg, color, label = "rgba(190, 18, 60, 0.15)", "#fb7185", "IMG"
    elif "chat" in fname_lower or "whatsapp" in fname_lower or "slack" in fname_lower:
        bg, color, label = "rgba(3, 105, 161, 0.15)", "#38bdf8", "CHAT"
    else:
        bg, color, label = "rgba(113, 113, 122, 0.15)", "#a1a1aa", "FILE"

    return f'<div style="width: 40px; height: 40px; background-color: {bg}; color: {color}; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 800; flex-shrink: 0; border: 1px solid {color}44;">{label}</div>'


# ----------------------------------------------------
# TAB 1: SEARCH & AI REASONING
# ----------------------------------------------------
with tab_search:
    st.markdown('<div class="search-hero-card"><div class="search-hero-label">Ask a question across your files and memory</div>', unsafe_allow_html=True)

    c_in1, c_in2 = st.columns([4, 1])
    with c_in1:
        query_input = st.text_input(
            "Search input",
            placeholder="Where is my resume document file?",
            key="search_query",
            label_visibility="collapsed"
        )
    with c_in2:
        search_clicked = st.button(
            "🔍 Search index",
            type="primary",
            use_container_width=True
        )

    # Quick Suggestion Pills
    c_p1, c_p2, c_p3 = st.columns([1.5, 1.5, 3])
    with c_p1:
        if st.button("transformers discussion", key="pill1", use_container_width=True):
            query_input = "transformers discussion"
            st.session_state["search_query"] = "transformers discussion"
            search_clicked = True
    with c_p2:
        if st.button("Q3 whiteboard notes", key="pill2", use_container_width=True):
            query_input = "Q3 whiteboard notes"
            st.session_state["search_query"] = "Q3 whiteboard notes"
            search_clicked = True

    st.markdown('</div>', unsafe_allow_html=True)

    audio_value = None
    with st.expander("🎙️ Record a voice query instead", expanded=False):
        audio_value = st.audio_input(
            "Record voice query:",
            key="voice_query_input"
        )

    st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
    c_check1, c_check2 = st.columns(2)
    with c_check1:
        enable_tts = st.checkbox(
            "Play voice response",
            value=False,
            key="cb_tts"
        )
    with c_check2:
        auto_open_loc = st.checkbox(
            "Auto-open file on match",
            value=False,
            key="cb_auto_open"
        )

    is_voice_triggered = False
    if audio_value:
        audio_bytes = audio_value.read()
        if audio_bytes:
            audio_hash = hash(audio_bytes)
            if st.session_state.get("last_processed_audio_hash") != audio_hash:
                with st.spinner("🎧 Transcribing your voice command..."):
                    transcribed_text = audio_transcriber.transcribe_bytes(audio_bytes)
                    if transcribed_text:
                        query_input = transcribed_text
                        st.session_state["search_query"] = transcribed_text
                        st.session_state["last_processed_audio_hash"] = audio_hash
                        is_voice_triggered = True
                        st.success(f"🗣️ **Voice Recognized:** \"{transcribed_text}\"")

    should_run_search = search_clicked or is_voice_triggered
    if not should_run_search and query_input and query_input.strip() and st.session_state.get("last_executed_query") != query_input.strip():
        should_run_search = True

    if should_run_search:
        if not query_input or not query_input.strip():
            st.warning("Please enter or record a search query.")
        else:
            st.session_state["last_executed_query"] = query_input.strip()
            with st.spinner("🤖 Supervisor Agent coordinating sub-agents..."):
                response = supervisor_agent.answer_query(query_input)

            # Intent Badge
            badge_map = {
                QueryIntent.LOCATIONAL: ("📍 File Location Search", "badge-intent-locational"),
                QueryIntent.TEMPORAL: ("📅 Timeline Event Search", "badge-intent-temporal"),
                QueryIntent.SEMANTIC: ("💡 Conceptual Search", "badge-intent-semantic"),
                QueryIntent.SYNTHESIS: ("📊 Multi-Document Synthesis", "badge-intent-synthesis"),
            }
            intent_label, badge_class = badge_map.get(
                response.intent, ("🔍 Search Result", "badge-intent-semantic"))

            st.markdown(
                f"**Detected Intent:** <span class='{badge_class}'>{intent_label}</span>",
                unsafe_allow_html=True)
            st.markdown("---")

            # Answer Response Section
            st.markdown("#### 🤖 Agent Response")
            st.markdown(response.answer)

            # Voice Response (TTS Playback)
            if enable_tts or is_voice_triggered:
                tts_audio = TTSEngine.text_to_audio_bytes(response.answer)
                if tts_audio:
                    st.audio(tts_audio, format="audio/mp3", autoplay=True)
                else:
                    st.components.v1.html(
                        TTSEngine.get_browser_speech_html(
                            response.answer), height=0)

            # File Cards Section
            if response.sources or response.direct_locations:
                st.markdown("---")
                st.markdown("#### 📂 Relevant Files & 1-Click System Openers")

                all_file_matches = []
                seen_files = set()

                for src in response.sources:
                    fp = src.get("file_path", "")
                    fn = src.get(
                        "file_name", Path(fp).name if fp else "Document")
                    norm_key = Path(fn if fn else fp).name.lower()
                    if norm_key and norm_key not in seen_files:
                        seen_files.add(norm_key)
                        all_file_matches.append({"name": fn, "path": fp})

                for dl in response.direct_locations:
                    fp = dl.get("path", "")
                    fn = dl.get("name", Path(fp).name if fp else "Document")
                    norm_key = Path(fn if fn else fp).name.lower()
                    if norm_key and norm_key not in seen_files:
                        seen_files.add(norm_key)
                        all_file_matches.append({"name": fn, "path": fp})

                if is_voice_triggered and auto_open_loc and all_file_matches:
                    top_f = all_file_matches[0]["path"]
                    ok_open, msg_open = open_local_file_in_os(top_f)
                    if ok_open:
                        st.toast(
                            f"⚡ Voice Auto-Opened: {all_file_matches[0]['name']}", icon="📂")

                for idx, match in enumerate(all_file_matches[:10], start=1):
                    f_path = match["path"]
                    f_name = match["name"]
                    badge_html = get_file_format_badge_html(f_name)

                    st.markdown(f"""
                    <div class="result-card-dark" style="display:flex; align-items:center; gap:14px;">
                        {badge_html}
                        <div style="flex-grow:1;">
                            <div class="result-title-dark">{f_name}</div>
                            <div class="result-path-dark">📁 {f_path}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    c1, c2 = st.columns([1.2, 1])
                    with c1:
                        if st.button(
                                f"⚡ Open in System App ({f_name[:20]})", key=f"btn_open_os_{idx}_{abs(hash(f_path))}", type="primary"):
                            ok, msg = open_local_file_in_os(f_path)
                            if ok:
                                st.toast(f"✅ {msg}", icon="📂")
                            else:
                                st.error(msg)
                    with c2:
                        p_obj = Path(f_path)
                        if p_obj.exists() and p_obj.is_file():
                            try:
                                with open(p_obj, "rb") as f_bytes:
                                    st.download_button(
                                        label=f"⬇️ Download / View ({p_obj.name[:20]})",
                                        data=f_bytes,
                                        file_name=p_obj.name,
                                        key=f"btn_dl_bin_{idx}_{abs(hash(f_path))}"
                                    )
                            except Exception:
                                pass
                    st.markdown(
                        "<div style='margin-bottom: 0.8rem;'></div>",
                        unsafe_allow_html=True)

            with st.expander("🛠️ Developer Details & Scoring Insights", expanded=False):
                st.markdown(
                    f"**Total Sources Scored:** `{len(response.sources)}` | **Temporal Events:** `{len(response.timeline_events)}`")
                if response.sources:
                    for idx, src in enumerate(response.sources, start=1):
                        st.markdown(
                            f"**[{idx}] {src['file_name']}** (Score: `{src['score']}` | Path: `{src['file_path']}`)")
                        st.code(src['content_snippet'], language="text")


# ----------------------------------------------------
# TAB 2: TEMPORAL TIMELINE VISUALIZER
# ----------------------------------------------------
with tab_timeline:
    st.markdown("""
    <div style="font-size:20px; font-weight:700; color:#ffffff; margin-bottom:4px;">📅 Timeline Visualizer</div>
    <div style="font-size:14px; color:#a1a1aa; margin-bottom:20px;">Chronological visual timeline of notes, chat messages, meetings, and events.</div>
    """, unsafe_allow_html=True)

    events = db.get_all_temporal_events(limit=100)

    if not events:
        st.info("No temporal events found in the database. Auto-scan or ingest files to populate timeline.")
    else:
        filter_keyword = st.text_input("Filter Timeline by keyword:", "")

        filtered_events = events
        if filter_keyword.strip():
            kw = filter_keyword.lower()
            filtered_events = [
                e for e in events
                if kw in e['title'].lower() or kw in e['description'].lower() or kw in e['source_file'].lower()
            ]

        unique_events = []
        seen_filenames = set()
        for evt in filtered_events:
            clean_name = evt.get('source_file') or (
                Path(
                    evt.get(
                        'source_path',
                        '')).name if evt.get('source_path') else 'Document')
            for pfx in ["Event in ", "Ingested ", "Source: "]:
                clean_name = clean_name.removeprefix(pfx)
            fname_key = clean_name.strip().lower()
            if fname_key and fname_key not in seen_filenames:
                seen_filenames.add(fname_key)
                evt['_clean_display_name'] = clean_name.strip()
                unique_events.append(evt)

        st.write(f"Showing **{len(unique_events)}** chronological events:")

        for idx, evt in enumerate(unique_events, start=1):
            entities_str = ", ".join(
                evt['entities_involved']) if evt['entities_involved'] else "N/A"
            file_name_display = evt.get('_clean_display_name', 'Document')
            badge_html = get_file_format_badge_html(file_name_display)

            st.markdown(f"""
            <div class="timeline-card-v2">
                <div class="timeline-header-v2" style="display:flex; align-items:center; justify-content:space-between; margin-bottom:8px;">
                    <div style="display:flex; align-items:center; gap:12px;">
                        {badge_html}
                        <div class="timeline-filename-v2">{file_name_display}</div>
                    </div>
                    <div style="font-size:13px; color:#a1a1aa;">{evt['timestamp']}</div>
                </div>
                <div style="font-size:14px; color:#d4d4d8; margin-bottom:12px;">{evt['description']}</div>
            </div>
            """, unsafe_allow_html=True)

            act_col1, act_col2 = st.columns([1.2, 4])
            with act_col1:
                if st.button(
                        "↗ Open file", key=f"btn_open_tm_v2_{idx}_{abs(hash(evt['source_path']))}"):
                    ok, msg = open_local_file_in_os(evt["source_path"])
                    if ok:
                        st.toast(f"✅ {msg}", icon="📂")
                    else:
                        st.error(msg)
            with act_col2, st.expander("v View details", expanded=False):
                st.markdown(f"👥 **Entities involved:** `{entities_str}`")
                st.markdown(f"📁 **Local Path:** `{evt['source_path']}`")
                st.markdown(
                    f"📄 **Source Type:** `{evt['source_type'].upper()}`")
                st.markdown(f"📌 **Event Title:** `{evt['title']}`")

            st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

# ----------------------------------------------------
# TAB 3: INDEXED LIBRARY
# ----------------------------------------------------
with tab_documents:
    st.markdown("""
    <div style="font-size:20px; font-weight:700; color:#ffffff; margin-bottom:4px;">📁 Indexed Library</div>
    <div style="font-size:14px; color:#a1a1aa; margin-bottom:20px;">All indexed documents stored in the Unified Memory Index.</div>
    """, unsafe_allow_html=True)

    docs = db.get_all_documents()
    if not docs:
        st.info("No documents currently stored in the memory index.")
    else:
        unique_docs = []
        seen_doc_names = set()
        for doc in docs:
            d_key = Path(doc.get('file_name') or doc.get(
                'file_path') or '').name.lower()
            if d_key and d_key not in seen_doc_names:
                seen_doc_names.add(d_key)
                unique_docs.append(doc)

        st.write(f"Total Unique Indexed Documents: **{len(unique_docs)}**")
        for doc in unique_docs:
            icon = get_file_icon(doc['source_type'])
            with st.expander(f"{icon} {doc['file_name']} ({doc['source_type'].upper()}) — Ingested: {doc['created_at'][:10]}"):
                st.markdown(f"**Doc ID:** `{doc['doc_id']}`")
                st.markdown(f"**Local Path:** `{doc['file_path']}`")
                st.markdown(f"**File Size:** `{doc['file_size']} bytes`")
                st.markdown(
                    f"**Direct Link:** [Open File](file:///{Path(doc['file_path']).as_posix()})")
