from models.schema import QueryIntent
from memory.vector_store import VectorStore
from memory.entity_graph import EntityGraphManager
from memory.db_manager import DatabaseManager
from agent.supervisor_agent import SupervisorAgent
import sys
from pathlib import Path

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def test_full_system():
    print("=== Testing Multi-Agent Personal Knowledge System ===")

    # 1. Initialize DB & Services & Supervisor Agent
    db = DatabaseManager()
    db.clear_database()
    vector_store = VectorStore()
    entity_graph = EntityGraphManager(db)

    supervisor_agent = SupervisorAgent(db, vector_store, entity_graph)
    ingestion_agent = supervisor_agent.ingestion_agent
    retrieval_agent = supervisor_agent.retrieval_agent
    graph_agent = supervisor_agent.graph_agent

    print("\n[Fleet Initialization] Active Sub-Agents:")
    print(f" - {supervisor_agent}")
    print(f" - {ingestion_agent}")
    print(f" - {retrieval_agent}")
    print(f" - {graph_agent}")

    # 2. Ingestion Agent Task
    print("\n[Step 1] Ingestion Agent: Scanning Real User Explorer Directories...")
    from ingestion.system_scanner import SystemFileScanner
    user_dirs = SystemFileScanner.get_standard_user_directories()
    total_processed = 0
    total_chunks = 0
    total_entities = 0

    for p_dir in user_dirs.values():
        if p_dir.exists():
            res = ingestion_agent.execute_task(p_dir, action="scan_directory")
            total_processed += res.get('processed_files', 0)
            total_chunks += res.get('total_chunks', 0)
            total_entities += res.get('total_entities', 0)

    if total_processed == 0:
        res = ingestion_agent.execute_task(BASE_DIR, action="scan_directory")
        total_processed += res.get('processed_files', 0)
        total_chunks += res.get('total_chunks', 0)
        total_entities += res.get('total_entities', 0)

    print(
        f"Ingestion Agent Complete: {total_processed} files processed, {total_chunks} chunks, {total_entities} entities extracted.")

    # 3. Check DB Counts
    doc_count = db.get_document_count()
    chunk_count = db.get_chunk_count()
    entity_count = db.get_entity_count()
    events = db.get_all_temporal_events()

    print("\n[Step 2] DB Statistics:")
    print(f" - Documents: {doc_count}")
    print(f" - Chunks: {chunk_count}")
    print(f" - Entities: {entity_count}")
    print(f" - Temporal Events: {len(events)}")

    assert doc_count > 0, "Document count should be > 0"
    assert chunk_count > 0, "Chunk count should be > 0"

    # 4. Retrieval Agent Direct Test
    print("\n[Step 3] Retrieval Agent Direct Task Test:")
    ret_res = retrieval_agent.execute_task(
        "document notes plan", intent=QueryIntent.SEMANTIC)
    print(f"Retrieval Agent output sources count: {len(ret_res['sources'])}")

    # 5. Graph Agent Direct Test
    print("\n[Step 4] Graph Agent Direct Task Test:")
    graph_res = graph_agent.execute_task("document notes")
    print(f"Graph Agent temporal events retrieved: {graph_res['event_count']}")

    # 6. Supervisor Agent Locational Query
    print("\n[Step 5] Supervisor Agent Locational Query Test:")
    loc_query = "Where is my document file?"
    res_loc = supervisor_agent.answer_query(loc_query)
    print(f"Query: {loc_query}")
    print(f"Intent Classified: {res_loc.intent.value}")
    print(f"Direct Locations Found: {len(res_loc.direct_locations)}")
    assert res_loc.intent == QueryIntent.LOCATIONAL

    # 7. Supervisor Agent Temporal Query
    print("\n[Step 6] Supervisor Agent Temporal Query Test:")
    temp_query = "When did Sarah Chen ask about the GPU budget?"
    res_temp = supervisor_agent.answer_query(temp_query)
    print(f"Query: {temp_query}")
    print(f"Intent Classified: {res_temp.intent.value}")
    assert res_temp.intent == QueryIntent.TEMPORAL

    # 8. Supervisor Agent Semantic Query
    print("\n[Step 7] Supervisor Agent Semantic Query Test:")
    sem_query = "What was discussed about multi-head self-attention mechanisms in Transformers?"
    res_sem = supervisor_agent.answer_query(sem_query)
    print(f"Query: {sem_query}")
    print(f"Intent Classified: {res_sem.intent.value}")
    assert res_sem.intent == QueryIntent.SEMANTIC

    print("\n[SUCCESS] ALL MULTI-AGENT SYSTEM TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_full_system()
