# FILE AGENT: Unified Multi-Agent File & Memory Intelligence System

An autonomous Multi-Agent AI system built with Streamlit that scans, ingests, indexes, and searches across all local files, documents, audio recordings, images (OCR), and chat logs stored on your system.

## 🌟 Key Features

- **📄 Multi-Format Ingestion**: Parses PDFs, Word docs (`.docx`), Excel sheets (`.xlsx`), PowerPoint decks (`.pptx`), code files, chat logs, images (via OCR), and audio recordings (transcription).
- **🤖 Custom Multi-Agent Reasoning Engine**:
  - **Supervisor Agent**: Classifies queries into 4 intent categories (Locational, Temporal, Semantic, Synthesis).
  - **Specialized Sub-Agents**: Retrieval Agent, Graph Knowledge Agent, and Ingestion Agent.
- **🧠 Hybrid Memory & Knowledge Store**:
  - **Vector Store**: Semantic similarity search using text embeddings.
  - **Relational DB (SQLite)**: File metadata, system logs, and temporal timelines.
  - **Entity Knowledge Graph**: Relationship mapping between people, projects, dates, and topics.
- **🎙️ Voice Interaction**:
  - Speech-to-Text (STT) voice queries using microphone recording.
  - Text-to-Speech (TTS) audio response playback using `gTTS` and HTML5 Web Speech API fallback.
- **⚡ 1-Click System File Opener**: Open matching files directly in your computer's native file explorer.

---

## 🛠️ Tech Stack

- **Frontend / UI**: Streamlit (Python Web Application)
- **Agent Architecture**: Custom Multi-Agent System (Supervisor Orchestrator + Sub-Agents)
- **LLM APIs**: Groq API (`llama-3.3-70b-versatile`), Google Gemini API (`google-genai`), OpenAI API (`openai`)
- **Memory & Storage**: SQLite3 (`memory_engine.db`) + Custom Vector Store
- **Voice Engine**: Streamlit `st.audio_input` + `gTTS` / HTML5 Web Speech API + OpenAI Whisper / Gemini Audio

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/akshatha300/agentverse.git
cd agentverse
```

### 2. Set Up Environment Variables
Create a `.env` file in the root directory based on `.env.example`:
```env
GROQ_API_KEY=your_groq_api_key
DEFAULT_LLM_PROVIDER=groq
GROQ_MODEL=llama-3.3-70b-versatile
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
