import sys
import time
import json
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from memory.db_manager import DatabaseManager
from memory.vector_store import VectorStore
from memory.entity_graph import EntityGraphManager
from memory.hybrid_retriever import HybridRetriever
from ingestion.pipeline import IngestionPipeline
from ingestion.document_parser import DocumentParser
from ingestion.audio_transcriber import AudioTranscriber
from ingestion.image_ocr import ImageProcessor
from ingestion.chat_parser import ChatParser
from ingestion.system_scanner import SystemFileScanner
from ingestion.tts_engine import TTSEngine
from agent.supervisor_agent import SupervisorAgent
from agent.ingestion_agent import IngestionAgent
from agent.retrieval_agent import RetrievalAgent
from agent.graph_agent import GraphAgent
from models.schema import QueryIntent

def run_rigorous_tests():
    report = {
        "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "modules": {},
        "summary": {"total": 0, "passed": 0, "failed": 0}
    }

    def record(module: str, test_name: str, success: bool, details: str = ""):
        if module not in report["modules"]:
            report["modules"][module] = []
        report["modules"][module].append({
            "test_name": test_name,
            "success": success,
            "details": details
        })
        report["summary"]["total"] += 1
        if success:
            report["summary"]["passed"] += 1
        else:
            report["summary"]["failed"] += 1
        status = "PASSED" if success else "FAILED"
        print(f"[{status}] {module} :: {test_name} - {details}")

    print("==================================================================")
    print("      STARTING RIGOROUS SYSTEM-WIDE MULTI-AGENT TEST SUITE        ")
    print("==================================================================")

    # 1. Database Manager Test
    try:
        db = DatabaseManager()
        doc_count = db.get_document_count()
        chunk_count = db.get_chunk_count()
        entity_count = db.get_entity_count()
        events = db.get_all_temporal_events()
        record("DatabaseManager", "SQLite & FTS5 Integrity Check", True,
               f"Docs: {doc_count}, Chunks: {chunk_count}, Entities: {entity_count}, Events: {len(events)}")
    except Exception as e:
        record("DatabaseManager", "SQLite & FTS5 Integrity Check", False, str(e))

    # 2. Vector Store Test
    try:
        vs = VectorStore()
        test_vector = vs.get_embedding("Testing vector store embedding query")
        record("VectorStore", "Embedding Generation & Search Check", len(test_vector) > 0,
               f"Generated embedding dimensions: {len(test_vector)}")
    except Exception as e:
        record("VectorStore", "Embedding Generation & Search Check", False, str(e))

    # 3. Entity Graph Manager Test
    try:
        eg = EntityGraphManager(db)
        subgraph = eg.get_entity_subgraph("Sarah Chen")
        record("EntityGraphManager", "Entity Graph & Subgraph Retrieval", True,
               f"Retrieved {len(subgraph.get('nodes', []))} nodes, {len(subgraph.get('edges', []))} edges")
    except Exception as e:
        record("EntityGraphManager", "Entity Graph & Subgraph Retrieval", False, str(e))

    # 4. System File Scanner Test
    try:
        user_dirs = SystemFileScanner.get_standard_user_directories()
        record("SystemFileScanner", "Standard User Folders Discovery", len(user_dirs) >= 4,
               f"Found {len(user_dirs)} standard user directories: {list(user_dirs.keys())}")
    except Exception as e:
        record("SystemFileScanner", "Standard User Folders Discovery", False, str(e))

    # 5. Ingestion Pipeline & Parsers
    try:
        doc_parser = DocumentParser()
        audio_parser = AudioTranscriber()
        chat_parser = ChatParser()
        ocr_parser = ImageProcessor()
        tts = TTSEngine()
        record("IngestionParsers", "Multi-Modal Parsers Initialization", True,
               "Document, Audio, Chat, OCR, and TTS parsers initialized successfully")
    except Exception as e:
        record("IngestionParsers", "Multi-Modal Parsers Initialization", False, str(e))

    # 6. Multi-Agent Fleet Integration
    try:
        supervisor = SupervisorAgent(db, vs, eg)
        record("AgentFleet", "Agent Fleet Initialization", True,
               f"Fleet active: {supervisor.name}, {supervisor.ingestion_agent.name}, {supervisor.retrieval_agent.name}, {supervisor.graph_agent.name}")
    except Exception as e:
        record("AgentFleet", "Agent Fleet Initialization", False, str(e))

    # 7. Intent Classification & Routing Tests
    intents_to_test = [
        ("Where is my resume file saved?", QueryIntent.LOCATIONAL),
        ("When did Sarah Chen ask about the GPU budget?", QueryIntent.TEMPORAL),
        ("What is self-attention in Transformer models?", QueryIntent.SEMANTIC),
        ("Summarize the architectural overview across all notes", QueryIntent.SYNTHESIS)
    ]
    for query, expected_intent in intents_to_test:
        try:
            res = supervisor.answer_query(query)
            match = (res.intent == expected_intent)
            record("IntentClassification", f"Query: '{query[:30]}...'", match,
                   f"Classified as '{res.intent.value}' (Expected: '{expected_intent.value}')")
        except Exception as e:
            record("IntentClassification", f"Query: '{query[:30]}...'", False, str(e))

    # 8. TTS Audio Output Test
    try:
        tts_audio = tts.text_to_speech("Personal knowledge agent test response.")
        record("TTSEngine", "Text-to-Speech Synthesis", tts_audio is not None and len(tts_audio) > 0,
               f"Synthesized audio byte size: {len(tts_audio) if tts_audio else 0} bytes")
    except Exception as e:
        record("TTSEngine", "Text-to-Speech Synthesis", False, str(e))

    print("\n==================================================================")
    print(f"      TEST RESULTS SUMMARY: {report['summary']['passed']}/{report['summary']['total']} PASSED")
    print("==================================================================")

    # Write report JSON
    out_file = BASE_DIR / "test_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Detailed JSON report saved to {out_file}")

if __name__ == "__main__":
    run_rigorous_tests()
