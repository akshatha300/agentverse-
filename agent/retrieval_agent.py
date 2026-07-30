from pathlib import Path
from typing import Any

from agent.base_agent import BaseAgent
from ingestion.pipeline import IngestionPipeline
from ingestion.system_scanner import SystemFileScanner
from memory.hybrid_retriever import HybridRetriever
from models.schema import QueryIntent


class RetrievalAgent(BaseAgent):
    """Memory Search & Retrieval Specialist Agent: Executes hybrid vector & FTS5 BM25 search, with live system File Explorer fallback."""

    def __init__(self, retriever: HybridRetriever,
                 pipeline: IngestionPipeline | None = None):
        super().__init__(
            name="Retrieval Agent",
            role="Hybrid Memory Search & Ranking Specialist",
            description="Searches unified memory using vector similarity, FTS5 keyword BM25 scoring, and live local file system scanning."
        )
        self.retriever = retriever
        self.pipeline = pipeline

    def execute_task(
            self, query: str, intent: QueryIntent = QueryIntent.SEMANTIC, **kwargs) -> dict[str, Any]:
        """Executes hybrid retrieval query and returns direct file locations and scored context snippets."""
        output = self.retriever.hybrid_search(query, intent=intent)
        search_results = output["results"]
        timeline_events_raw = output["timeline_events"]

        direct_locations = []
        sources = []
        seen_paths = set()

        for res in search_results:
            meta = res.get("metadata", {})
            f_path = meta.get("file_path", "")
            f_name = meta.get("file_name", "")
            s_type = meta.get("source_type", "doc")

            if f_path and f_path not in seen_paths:
                seen_paths.add(f_path)
                formatted_link = f"file:///{Path(f_path).as_posix()}"
                direct_locations.append({
                    "name": f_name,
                    "path": f_path,
                    "uri": formatted_link,
                    "type": s_type
                })

            sources.append({
                "record_id": res.get("record_id"),
                "file_name": f_name,
                "file_path": f_path,
                "created_at": meta.get("created_at", "N/A"),
                "content_snippet": res.get("content", "")[:500],
                "score": round(res.get("rrf_score", 0.0), 4)
            })

        # Live File Explorer Fallback: If no memory index matches found OR if
        # locational intent or query mentions 'where'/'resume'
        newly_ingested = False
        if not search_results or intent == QueryIntent.LOCATIONAL or "where" in query.lower(
        ) or "resume" in query.lower():
            system_matches = SystemFileScanner.search_system_files(query)
            for sm in system_matches:
                f_path = sm["file_path"]

                # Auto-ingest discovered file into unified memory index if
                # pipeline available
                if self.pipeline:
                    try:
                        p_file = Path(f_path)
                        if p_file.exists():
                            self.pipeline.process_file(p_file)
                            newly_ingested = True
                    except Exception as e:
                        print(
                            f"[RetrievalAgent] Auto-ingest live file error: {e}")

                if f_path not in seen_paths:
                    seen_paths.add(f_path)
                    formatted_link = f"file:///{Path(f_path).as_posix()}"
                    direct_locations.append({
                        "name": sm["file_name"],
                        "path": f_path,
                        "uri": formatted_link,
                        "type": sm["source_type"],
                        "is_live_system_match": True
                    })

            # If we newly ingested files, re-run hybrid_search so
            # search_results includes their parsed text content!
            if newly_ingested:
                re_output = self.retriever.hybrid_search(query, intent=intent)
                re_results = re_output["results"]
                if re_results:
                    search_results = re_results
                    timeline_events_raw = re_output["timeline_events"]
                    sources = []
                    for res in search_results:
                        meta = res.get("metadata", {})
                        sources.append({
                            "record_id": res.get("record_id"),
                            "file_name": meta.get("file_name", ""),
                            "file_path": meta.get("file_path", ""),
                            "created_at": meta.get("created_at", "N/A"),
                            "content_snippet": res.get("content", "")[:500],
                            "score": round(res.get("rrf_score", 0.0), 4)
                        })

        # If search_results is still empty but direct_locations has files,
        # retrieve chunks directly from DB for top matching file!
        if not search_results and direct_locations:
            for dl in direct_locations[:5]:
                f_path = dl["path"]
                try:
                    doc = self.retriever.db.get_document_by_path(f_path)
                    if doc:
                        chunks = self.retriever.db.get_chunks_by_doc_id(
                            doc["doc_id"])
                        for chk in chunks[:3]:
                            search_results.append({
                                "record_id": chk["record_id"],
                                "content": chk["content"],
                                "metadata": {
                                    "file_name": dl["name"],
                                    "file_path": f_path,
                                    "created_at": doc.get("created_at", "")
                                },
                                "rrf_score": 0.9
                            })
                            sources.append({
                                "record_id": chk["record_id"],
                                "file_name": dl["name"],
                                "file_path": f_path,
                                "created_at": doc.get("created_at", "N/A"),
                                "content_snippet": chk["content"][:500],
                                "score": 0.9
                            })
                except Exception as e:
                    print(
                        f"[RetrievalAgent] Direct doc chunk retrieval error: {e}")

        return {
            "agent": self.name,
            "query": query,
            "intent": intent.value if isinstance(intent, QueryIntent) else str(intent),
            "search_results": search_results,
            "timeline_events_raw": timeline_events_raw,
            "direct_locations": direct_locations,
            "sources": sources
        }
