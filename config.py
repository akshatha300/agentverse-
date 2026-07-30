import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Base Directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "user_memory_data"))
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "memory_engine.db"))

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Default Providers & Models
DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "groq")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Supported File Extensions
SUPPORTED_DOCS = {
    ".pdf",
    ".docx",
    ".doc",
    ".txt",
    ".md",
    ".csv",
    ".xlsx",
    ".pptx",
    ".json",
    ".py",
    ".ipynb",
    ".html",
    ".rtf"}
SUPPORTED_AUDIO = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SUPPORTED_CHATS = {".txt", ".json"}  # WhatsApp / Slack dumps

# RAG & Chunking Config
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
MAX_SEARCH_RESULTS = 8
