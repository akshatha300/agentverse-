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

# Custom Light Theme CSS matching exact UI reference
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    /* Base Page Theme & Typography */
    .stApp {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif !important;
    }

    /* Force dark text across all elements, paragraphs, headers, spans, labels */
    html, body, .stApp, .stMarkdown, p, span, div, label, h1, h2, h3, h4, h5, h6, li {
        color: #0f172a !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #0f172a !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }

    .stCaption, [data-testid="stCaptionContainer"], .stCaption p, .stCaption span {
        color: #64748b !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #1f2937 !important;
    }

    label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span {
        color: #111827 !important;
        font-weight: 600 !important;
    }

    .stCheckbox label span, .stRadio label span, [data-testid="stCheckbox"] span {
        color: #374151 !important;
        font-weight: 500 !important;
    }

    .stTextInput input, .stTextArea textarea {
        color: #111827 !important;
        background-color: #ffffff !important;
        border: 1px solid #d1d5db !important;
    }

    .stTextInput input::placeholder {
        color: #9ca3af !important;
    }

    [data-testid="stExpander"] {
        background-color: #ffffff !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 12px !important;
    }

    [data-testid="stExpander"] summary span, [data-testid="stExpander"] summary div {
        color: #111827 !important;
        font-weight: 600 !important;
    }

    [data-testid="stExpander"] [data-testid="stExpanderDetails"] * {
        color: #374151 !important;
    }

    div.stButton > button:not([kind="primary"]) {
        background-color: #ffffff !important;
        color: #374151 !important;
        border: 1px solid #d1d5db !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }

    div.stButton > button:not([kind="primary"]):hover {
        background-color: #f3f4f6 !important;
        color: #111827 !important;
        border-color: #9ca3af !important;
    }

    [data-testid="stFileUploader"] {
        background-color: #ffffff !important;
        border: 1px dashed #cbd5e1 !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }

    [data-testid="stFileUploader"] * {
        color: #374151 !important;
    }

    code, pre {
        color: #0284c7 !important;
        background-color: #f0f9ff !important;
        border: 1px solid #bae6fd !important;
    }

    /* Sidebar Container */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e5e7eb !important;
        padding-top: 1rem !important;
    }

    /* Sidebar Brand Header */
    .sidebar-brand-box {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        margin-bottom: 24px;
        padding: 4px 8px;
    }
    .sidebar-icon-box {
        width: 44px;
        height: 44px;
        background-color: #f0f3ff;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        color: #4f46e5;
        flex-shrink: 0;
    }
    .sidebar-title {
        font-size: 19px;
        font-weight: 700;
        color: #111827;
        margin: 0;
        line-height: 1.25;
    }
    .sidebar-subtitle {
        font-size: 13px;
        color: #6b7280;
        margin-top: 4px;
    }

    /* Section Label */
    .sidebar-section-title {
        font-size: 13px;
        font-weight: 600;
        color: #4b5563;
        margin-top: 20px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 6px;
        text-transform: capitalize;
    }

    /* Agent Cards in Sidebar */
    .agent-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        transition: all 0.2s ease;
    }
    .agent-card:hover {
        border-color: #cbd5e1;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.05);
    }
    .agent-card-header {
        font-size: 15px;
        font-weight: 600;
        color: #111827;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .badge-amber {
        background-color: #fffbeb;
        color: #b45309;
        font-size: 12px;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 6px;
        display: inline-block;
        border: 1px solid #fef3c7;
    }
    .badge-rose {
        background-color: #fff1f2;
        color: #be123c;
        font-size: 12px;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 6px;
        display: inline-block;
        border: 1px solid #ffe4e6;
    }
    .badge-teal {
        background-color: #f0fdf4;
        color: #15803d;
        font-size: 12px;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 6px;
        display: inline-block;
        border: 1px solid #dcfce7;
    }
    .badge-purple {
        background-color: #f5f3ff;
        color: #6d28d9;
        font-size: 12px;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 6px;
        display: inline-block;
        border: 1px solid #ede9fe;
    }

    /* Metric Cards */
    .metric-card-light {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 0.9rem 0.6rem;
        text-align: center;
    }
    .metric-value-light {
        font-size: 1.6rem;
        font-weight: 700;
        color: #4f46e5;
    }
    .metric-label-light {
        color: #6b7280;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Hero Banner Box with Soft Gradient Mesh */
    .hero-banner {
        background: linear-gradient(135deg, #eef2ff 0%, #faf5ff 50%, #f0f9ff 100%);
        border: 1px solid #e0e7ff;
        border-radius: 20px;
        padding: 30px 36px;
        margin-bottom: 28px;
        display: flex;
        align-items: center;
        gap: 22px;
        box-shadow: 0 4px 20px -2px rgba(79, 70, 229, 0.06);
    }
    .hero-banner-icon {
        width: 58px;
        height: 58px;
        background: #ffffff;
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
        color: #4f46e5;
        flex-shrink: 0;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.12);
        border: 1px solid #e0e7ff;
    }
    .hero-banner-title {
        font-size: 26px;
        font-weight: 800;
        color: #1e1b4b;
        margin-bottom: 4px;
        letter-spacing: -0.03em;
    }
    .hero-banner-sub {
        font-size: 15px;
        color: #4338ca;
        font-weight: 500;
    }

    /* Main Tab Subheaders */
    .tab-section-title {
        font-size: 21px;
        font-weight: 700;
        color: #111827;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .tab-section-desc {
        font-size: 14px;
        color: #6b7280;
        margin-bottom: 20px;
    }

    /* White Mode Containers */
    .mode-box {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        margin-bottom: 20px;
    }
    .mode-box-title {
        font-size: 16px;
        font-weight: 600;
        color: #111827;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Result Card Light */
    .result-card-light {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.03);
    }
    .result-title-light {
        color: #111827;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .result-path-light {
        color: #0284c7;
        font-family: monospace;
        font-size: 0.85rem;
        background: #f0f9ff;
        padding: 0.3rem 0.6rem;
        border-radius: 6px;
        margin: 0.4rem 0;
        word-break: break-all;
    }

    /* Timeline Cards Light - Refined V2 matching exact user reference image */
    .timeline-card-v2 {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 20px 24px 16px 24px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
    }
    .timeline-header-v2 {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }
    .timeline-title-group-v2 {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .timeline-icon-v2 {
        width: 38px;
        height: 38px;
        background-color: #f0f3ff;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        color: #4f46e5;
        flex-shrink: 0;
    }
    .timeline-filename-v2 {
        font-size: 15px;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.01em;
    }
    .timeline-date-v2 {
        font-size: 13px;
        font-weight: 500;
        color: #6b7280;
    }
    .timeline-desc-v2 {
        font-size: 14px;
        color: #4b5563;
        line-height: 1.5;
        margin-bottom: 12px;
    }

    /* Intent Badges Light */
    .badge-intent-locational {
        background-color: #e0f2fe;
        color: #0369a1;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-intent-temporal {
        background-color: #fef3c7;
        color: #b45309;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-intent-semantic {
        background-color: #dcfce7;
        color: #15803d;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-intent-synthesis {
        background-color: #f3e8ff;
        color: #6b21a8;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* Segmented Pill Tab Navigation Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background-color: #f1f5f9 !important;
        padding: 6px !important;
        border-radius: 14px !important;
        border: 1px solid #e2e8f0 !important;
        border-bottom: 1px solid #e2e8f0 !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 14px !important;
        font-weight: 600 !important;
        color: #64748b !important;
        padding: 10px 20px !important;
        border-radius: 10px !important;
        background-color: transparent !important;
        transition: all 0.15s ease !important;
    }
    .stTabs [aria-selected="true"] {
        color: #4f46e5 !important;
        font-weight: 700 !important;
        background-color: #ffffff !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06) !important;
        border-bottom: none !important;
    }

    /* Primary Button Styling */
    div.stButton > button[kind="primary"] {
        background: #4f46e5 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 22px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 5px rgba(79, 70, 229, 0.2) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #4338ca !important;
        transform: translateY(-1px);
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
    <div class="sidebar-brand-box">
        <div class="sidebar-icon-box">🗄️</div>
        <div>
            <div class="sidebar-title">Unified memory store</div>
            <div class="sidebar-subtitle">Multi-agent knowledge system</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section-title">📊 Knowledge Index Stats</div>
    """, unsafe_allow_html=True)

    doc_count = db.get_document_count()
    chunk_count = db.get_chunk_count()
    entity_count = db.get_entity_count()
    events_count = len(db.get_all_temporal_events())

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="metric-card-light"><div class="metric-value-light">{doc_count}</div><div class="metric-label-light">Docs</div></div>',
            unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-card-light" style="margin-top:8px;"><div class="metric-value-light">{entity_count}</div><div class="metric-label-light">Entities</div></div>',
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            f'<div class="metric-card-light"><div class="metric-value-light">{chunk_count}</div><div class="metric-label-light">Chunks</div></div>',
            unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-card-light" style="margin-top:8px;"><div class="metric-value-light">{events_count}</div><div class="metric-label-light">Events</div></div>',
            unsafe_allow_html=True)

    st.markdown(
        "<div style='margin-top: 15px;'></div>",
        unsafe_allow_html=True)
    st.markdown(
        "<div class='sidebar-section-title'>⚙️ Quick Actions</div>",
        unsafe_allow_html=True)

    if st.button("🌐 Scan User File Explorer", type="primary",
                 use_container_width=True):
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

    if st.button("🧹 Clear Index Database", use_container_width=True):
        db.clear_database()
        st.warning("Memory Index cleared!")
        st.rerun()


# Main Content Header Banner matching reference image
st.markdown("""
<div class="hero-banner">
    <div class="hero-banner-icon">🧠</div>
    <div>
        <div class="hero-banner-title">Personal multi-modal knowledge agent</div>
        <div class="hero-banner-sub">Intelligent search across pdfs, audio transcripts, vision and OCR whiteboards, and chat exports.</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Workspace Tabs matching exact reference layout
tab_search, tab_timeline, tab_documents = st.tabs([
    "📋 AI reasoning and search",
    "📅 Timeline visualizer",
    "📁 Indexed library"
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
        bg, color, label = "#fef2f2", "#dc2626", "PDF"
    elif ext in [".docx", ".doc"] or "doc" in fname_lower or "notes" in fname_lower:
        bg, color, label = "#f0f9ff", "#0284c7", "DOC"
    elif ext in [".pptx", ".ppt"] or "ppt" in fname_lower or "presentation" in fname_lower or "deck" in fname_lower:
        bg, color, label = "#fffbeb", "#b45309", "PPT"
    elif ext in [".xlsx", ".xls", ".csv"] or "xls" in fname_lower or "sheet" in fname_lower or "budget" in fname_lower:
        bg, color, label = "#f0fdf4", "#16a34a", "XLS"
    elif ext in [".mp3", ".wav", ".m4a", ".aac"] or "audio" in fname_lower or "voice" in fname_lower or "lecture" in fname_lower:
        bg, color, label = "#f5f3ff", "#7c3aed", "AUD"
    elif ext in [".png", ".jpg", ".jpeg", ".webp"] or "image" in fname_lower or "ocr" in fname_lower or "receipt" in fname_lower:
        bg, color, label = "#fff1f2", "#be123c", "IMG"
    elif "chat" in fname_lower or "whatsapp" in fname_lower or "slack" in fname_lower:
        bg, color, label = "#e0f2fe", "#0369a1", "CHAT"
    else:
        bg, color, label = "#f3f4f6", "#4b5563", "FILE"

    return f'<div style="width: 40px; height: 40px; background-color: {bg}; color: {color}; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 800; flex-shrink: 0; border: 1px solid {color}33;">{label}</div>'


# ----------------------------------------------------
# TAB 1: AI REASONING & SEARCH
# ----------------------------------------------------
with tab_search:
    st.markdown("""
    <div class="tab-section-title">📋 Ask questions across your files and memory</div>
    <div class="tab-section-desc">Try "Where is my resume document file?" or "What was discussed about transformers?"</div>
    """, unsafe_allow_html=True)

    query_input = st.text_input(
        "Enter query or ask a question:",
        placeholder="Where is my resume document file?",
        key="search_query"
    )
    
    search_clicked = st.button(
        "🔍 Search memory",
        type="primary",
        use_container_width=True
    )

    audio_value = None
    with st.expander("🎙️ Optional: Click to Record Voice Query (Microphone)", expanded=False):
        audio_value = st.audio_input(
            "Record voice query:",
            key="voice_query_input"
        )

    st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
    c_check1, c_check2 = st.columns(2)
    with c_check1:
        enable_tts = st.checkbox(
            "Play voice response (TTS)",
            value=False,
            key="cb_tts"
        )
    with c_check2:
        auto_open_loc = st.checkbox(
            "Auto-open file on voice locational match",
            value=False,
            key="cb_auto_open"
        )

    is_voice_triggered = False
    if audio_value:
        audio_bytes = audio_value.read()
        if audio_bytes:
            audio_hash = hash(audio_bytes)
            # Only process if this is a newly recorded audio clip
            if st.session_state.get("last_processed_audio_hash") != audio_hash:
                with st.spinner("🎧 Transcribing your voice command..."):
                    transcribed_text = audio_transcriber.transcribe_bytes(audio_bytes)
                    if transcribed_text:
                        query_input = transcribed_text
                        st.session_state["search_query"] = transcribed_text
                        st.session_state["last_processed_audio_hash"] = audio_hash
                        is_voice_triggered = True
                        st.success(f"🗣️ **Voice Recognized:** \"{transcribed_text}\"")

    # Perform search if Search button clicked, Enter pressed with non-empty text, or new Voice query recorded
    should_run_search = search_clicked or is_voice_triggered
    if not should_run_search and query_input and query_input.strip() and st.session_state.get("last_executed_query") != query_input.strip():
        # User typed a new query and submitted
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

            # Voice Response (TTS Playback) - ONLY if requested explicitly via checkbox or voice input
            if enable_tts or is_voice_triggered:
                tts_audio = TTSEngine.text_to_audio_bytes(response.answer)
                if tts_audio:
                    st.audio(tts_audio, format="audio/mp3", autoplay=True)
                else:
                    st.components.v1.html(
                        TTSEngine.get_browser_speech_html(
                            response.answer), height=0)

            # File Cards Section (Only when relevant search sources or
            # locations are returned)
            if response.sources or response.direct_locations:
                st.markdown("---")
                st.markdown("#### 📂 Relevant Files & 1-Click System Openers")

                # Combine sources & direct_locations for complete list of
                # matched files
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

                # Voice Auto-Open Top Match if Locational Intent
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
                    <div class="result-card-light" style="display:flex; align-items:center; gap:14px;">
                        {badge_html}
                        <div style="flex-grow:1;">
                            <div class="result-title-light">{f_name}</div>
                            <div class="result-path-light">📁 {f_path}</div>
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

            # Developer / Debug Expandable Details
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
    <div class="tab-section-title">📅 Timeline visualizer</div>
    <div class="tab-section-desc">Chronological visual timeline of notes, chat messages, meetings, and events.</div>
    """, unsafe_allow_html=True)

    events = db.get_all_temporal_events(limit=100)

    if not events:
        st.info(
            "No temporal events found in the database. Auto-scan or ingest files to populate timeline.")
    else:
        filter_keyword = st.text_input("Filter Timeline by keyword:", "")

        filtered_events = events
        if filter_keyword.strip():
            kw = filter_keyword.lower()
            filtered_events = [
                e for e in events
                if kw in e['title'].lower() or kw in e['description'].lower() or kw in e['source_file'].lower()
            ]

        # Enforce strict deduplication by normalized lowercased base filename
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
                <div class="timeline-header-v2">
                    <div class="timeline-title-group-v2">
                        {badge_html}
                        <div class="timeline-filename-v2">{file_name_display}</div>
                    </div>
                    <div class="timeline-date-v2">{evt['timestamp']}</div>
                </div>
                <div class="timeline-desc-v2">{evt['description']}</div>
            </div>
            """, unsafe_allow_html=True)

            act_col1, act_col2 = st.columns([1.2, 4])
            with act_col1:
                if st.button(
                        "↗ Open file", key=f"btn_open_tm_v2_{idx}_{abs(hash(evt['source_path']))}", type="secondary"):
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

            st.markdown(
                "<div style='margin-bottom: 12px;'></div>",
                unsafe_allow_html=True)

# ----------------------------------------------------
# TAB 3: INDEXED LIBRARY
# ----------------------------------------------------
with tab_documents:
    st.markdown("""
    <div class="tab-section-title">📁 Indexed library</div>
    <div class="tab-section-desc">All indexed documents stored in the Unified Memory Index.</div>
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
