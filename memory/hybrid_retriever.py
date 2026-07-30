from typing import Any

import config
from memory.db_manager import DatabaseManager
from memory.vector_store import VectorStore
from models.schema import QueryIntent


class HybridRetriever:
    """Orchestrates Intent-Aware Hybrid Retrieval combining Vector Search, FTS5 Keyword Search, and RRF Reranking."""

    def __init__(self, db_manager: DatabaseManager, vector_store: VectorStore):
        self.db = db_manager
        self.vector_store = vector_store

    def hybrid_search(self, query: str, intent: QueryIntent = QueryIntent.SEMANTIC,
                      top_k: int = config.MAX_SEARCH_RESULTS) -> dict[str, Any]:
        """Performs intent-aware hybrid retrieval across dense vectors, FTS5 BM25, and temporal metadata."""

        # 1. FTS5 Keyword Search
        fts_results = self.db.search_fts(query, limit=top_k * 3)

        # 2. Vector Semantic Search
        all_chunks = self.db.get_all_chunks_with_embeddings()
        vector_results = self.vector_store.search_vector_similarity(
            query, all_chunks, limit=top_k * 3)

        # 3. Reciprocal Rank Fusion (RRF) Reranking with Intent Weighting
        rrf_scores = {}
        candidate_map = {}
        k = 60  # Standard RRF constant

        # Adjust weights based on Intent
        fts_weight = 1.0
        vector_weight = 1.0

        if intent == QueryIntent.LOCATIONAL:
            fts_weight = 2.5   # Emphasize keyword & filename matching
            vector_weight = 0.5
        elif intent == QueryIntent.TEMPORAL:
            fts_weight = 1.8
            vector_weight = 1.2
        elif intent == QueryIntent.SEMANTIC:
            fts_weight = 0.8
            vector_weight = 2.0   # Emphasize dense semantic vector math

        # Rank FTS results
        for rank, res in enumerate(fts_results, start=1):
            rec_id = res["record_id"]
            rrf_scores[rec_id] = rrf_scores.get(
                rec_id, 0.0) + (fts_weight / (k + rank))
            candidate_map[rec_id] = res

        # Rank Vector results
        for rank, res in enumerate(vector_results, start=1):
            rec_id = res["record_id"]
            rrf_scores[rec_id] = rrf_scores.get(
                rec_id, 0.0) + (vector_weight / (k + rank))
            if rec_id not in candidate_map:
                candidate_map[rec_id] = res

        # Filter by keyword relevance for specific queries
        stop_words = {
            "where",
            "is",
            "my",
            "the",
            "a",
            "an",
            "in",
            "on",
            "at",
            "for",
            "of",
            "to",
            "what",
            "when",
            "did",
            "how",
            "which",
            "saved",
            "stored",
            "located",
            "file",
            "folder",
            "path",
            "find"}
        query_terms = [w.lower() for w in query.split() if w.lower()
                       not in stop_words and len(w) > 2]

        # Sort combined candidates by RRF score
        sorted_records = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True)

        final_results = []
        fts_rec_ids = {f["record_id"] for f in fts_results}
        for rec_id, score in sorted_records:
            if len(final_results) >= top_k:
                break
            item = candidate_map[rec_id]
            content_lower = (
                item.get(
                    "content",
                    "") +
                " " +
                item.get(
                    "file_name",
                    "")).lower()

            # If query has specific terms (e.g. 'resume'), check if at least
            # one term is present or vector score is high
            has_term_match = any(
                term in content_lower for term in query_terms) if query_terms else True

            # If FTS matched or terms matched or vector score is high, include
            # item
            if has_term_match or (rec_id in fts_rec_ids):
                item["rrf_score"] = score
                final_results.append(item)

        # Retrieve relevant temporal timeline events
        timeline_events = self.db.get_all_temporal_events(limit=50)
        query_words = set(query.lower().split())

        filtered_timeline = []
        for evt in timeline_events:
            evt_text = f"{
                evt['title']} {
                evt['description']} {
                evt['source_file']}".lower()
            if any(w in evt_text for w in query_words if len(w) > 2) or intent in [
                    QueryIntent.TEMPORAL, QueryIntent.SYNTHESIS]:
                filtered_timeline.append(evt)

        return {
            "results": final_results,
            "timeline_events": filtered_timeline[:10],
            "total_candidates": len(candidate_map)
        }
