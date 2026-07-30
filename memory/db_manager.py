import json
import sqlite3
from pathlib import Path
from typing import Any

import config
from models.schema import MemoryRecord, SourceMetadata


class DatabaseManager:
    """Manages SQLite database for metadata storage and FTS5 full-text search."""

    def __init__(self, db_path: Path = config.DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Documents metadata table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT,
                    file_path TEXT UNIQUE,
                    source_type TEXT,
                    file_size INTEGER,
                    created_at TEXT,
                    modified_at TEXT,
                    metadata_json TEXT
                )
            """)

            # Chunks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    record_id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    chunk_index INTEGER,
                    content TEXT,
                    summary_or_transcript TEXT,
                    embedding_json TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                )
            """)

            # SQLite FTS5 Virtual Table for BM25 Keyword Search
            cursor.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    record_id UNINDEXED,
                    doc_id UNINDEXED,
                    file_name,
                    content,
                    created_at,
                    source_type
                )
            """)

            # Entities table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT PRIMARY KEY,
                    name TEXT UNIQUE,
                    entity_type TEXT,
                    metadata_json TEXT
                )
            """)

            # Entity relations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS entity_relations (
                    relation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_entity_id TEXT,
                    target_entity_id TEXT,
                    relation_type TEXT,
                    weight REAL,
                    doc_id TEXT,
                    record_id TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                )
            """)

            # Temporal events table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS temporal_events (
                    event_id TEXT PRIMARY KEY,
                    title TEXT,
                    description TEXT,
                    timestamp TEXT,
                    source_file TEXT,
                    source_path TEXT,
                    source_type TEXT,
                    entities_json TEXT
                )
            """)
            conn.commit()

    def insert_document_and_chunks(
            self, doc_id: str, metadata: SourceMetadata, chunks: list[MemoryRecord]):
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Insert document metadata
            cursor.execute("""
                INSERT OR REPLACE INTO documents
                (doc_id, file_name, file_path, source_type, file_size, created_at, modified_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id,
                metadata.file_name,
                metadata.file_path,
                metadata.source_type.value,
                metadata.file_size_bytes,
                metadata.created_at,
                metadata.modified_at,
                json.dumps(metadata.model_dump())
            ))

            # Insert chunks and FTS
            for chunk in chunks:
                emb_str = json.dumps(
                    chunk.embedding) if chunk.embedding else None
                cursor.execute("""
                    INSERT OR REPLACE INTO chunks
                    (record_id, doc_id, chunk_index, content, summary_or_transcript, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    chunk.record_id,
                    chunk.doc_id,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.summary_or_transcript,
                    emb_str
                ))

                # Index in FTS5
                cursor.execute("""
                    INSERT OR REPLACE INTO chunks_fts
                    (rowid, record_id, doc_id, file_name, content, created_at, source_type)
                    VALUES ((SELECT rowid FROM chunks_fts WHERE record_id = ?), ?, ?, ?, ?, ?, ?)
                """, (
                    chunk.record_id,
                    chunk.record_id,
                    chunk.doc_id,
                    metadata.file_name,
                    chunk.content,
                    metadata.created_at,
                    metadata.source_type.value
                ))

            conn.commit()

    def search_fts(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Perform full-text keyword search using FTS5 (BM25 scoring)."""
        clean_query = "".join(
            [c for c in query if c.isalnum() or c.isspace()]).strip()
        if not clean_query:
            return []

        results = []
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # FTS5 BM25 search
            sql = """
                SELECT f.record_id, f.doc_id, f.file_name, f.content, f.created_at, f.source_type,
                       d.file_path, d.metadata_json, bm25(chunks_fts) as rank_score
                FROM chunks_fts f
                JOIN documents d ON f.doc_id = d.doc_id
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
            """
            try:
                rows = cursor.execute(
                    sql, (f'"{clean_query}" OR {clean_query}*', limit)).fetchall()
                for row in rows:
                    results.append({
                        "record_id": row["record_id"],
                        "doc_id": row["doc_id"],
                        "file_name": row["file_name"],
                        "content": row["content"],
                        "created_at": row["created_at"],
                        "source_type": row["source_type"],
                        "file_path": row["file_path"],
                        "metadata": json.loads(row["metadata_json"]),
                        "bm25_rank": row["rank_score"]
                    })
            except Exception as e:
                print(f"FTS Search error: {e}")

        return results

    def get_all_chunks_with_embeddings(self) -> list[dict[str, Any]]:
        results = []
        with self._get_connection() as conn:
            cursor = conn.cursor()
            sql = """
                SELECT c.record_id, c.doc_id, c.chunk_index, c.content, c.summary_or_transcript, c.embedding_json,
                       d.file_name, d.file_path, d.source_type, d.created_at, d.metadata_json
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
            """
            rows = cursor.execute(sql).fetchall()
            for row in rows:
                results.append({
                    "record_id": row["record_id"],
                    "doc_id": row["doc_id"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "summary_or_transcript": row["summary_or_transcript"],
                    "embedding": json.loads(row["embedding_json"]) if row["embedding_json"] else None,
                    "metadata": json.loads(row["metadata_json"])
                })
        return results

    def get_document_count(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            count = cursor.execute(
                "SELECT COUNT(*) FROM documents").fetchone()[0]
            return count

    def get_chunk_count(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            count = cursor.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return count

    def insert_entity(self, entity_id: str, name: str,
                      entity_type: str, metadata: dict | None = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR IGNORE INTO entities (entity_id, name, entity_type, metadata_json)
                VALUES (?, ?, ?, ?)
            """, (entity_id, name, entity_type, json.dumps(metadata or {})))
            conn.commit()

    def insert_entity_relation(self, source_id: str, target_id: str, rel_type: str,
                               weight: float = 1.0, doc_id: str | None = None, record_id: str | None = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO entity_relations (source_entity_id, target_entity_id, relation_type, weight, doc_id, record_id)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (source_id, target_id, rel_type, weight, doc_id, record_id))
            conn.commit()

    def insert_temporal_event(self, event_id: str, title: str, description: str, timestamp: str,
                              source_file: str, source_path: str, source_type: str, entities: list | None = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO temporal_events (event_id, title, description, timestamp, source_file, source_path, source_type, entities_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (event_id, title, description, timestamp, source_file, source_path, source_type, json.dumps(entities or [])))
            conn.commit()

    def get_all_temporal_events(
            self, limit: int = 100, deduplicate: bool = True) -> list[dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute("""
                SELECT event_id, title, description, timestamp, source_file, source_path, source_type, entities_json
                FROM temporal_events
                ORDER BY timestamp DESC
            """).fetchall()

            results = []
            seen_keys = set()

            def _clean_fname(val: str) -> str:
                if not val:
                    return ""
                s = str(val).strip()
                for pfx in ["Event in ", "Ingested ", "Source: "]:
                    s = s.removeprefix(pfx)
                return Path(s).name.lower()

            for row in rows:
                raw_name = row["source_file"] or row["source_path"] or ""
                file_key = _clean_fname(raw_name) or "document"
                entities = json.loads(
                    row["entities_json"]) if row["entities_json"] else []

                if deduplicate:
                    if file_key in seen_keys:
                        # Merge entities into existing event
                        for existing in results:
                            ex_raw = existing["source_file"] or existing["source_path"] or ""
                            if _clean_fname(ex_raw) == file_key:
                                for ent in entities:
                                    if ent not in existing["entities_involved"]:
                                        existing["entities_involved"].append(
                                            ent)
                                break
                        continue
                    seen_keys.add(file_key)

                results.append({
                    "event_id": row["event_id"],
                    "title": row["title"],
                    "description": row["description"],
                    "timestamp": row["timestamp"],
                    "source_file": row["source_file"],
                    "source_path": row["source_path"],
                    "source_type": row["source_type"],
                    "entities_involved": entities
                })

                if len(results) >= limit:
                    break

            return results

    def get_all_entities(self) -> list[dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute(
                "SELECT entity_id, name, entity_type, metadata_json FROM entities").fetchall()
            return [{"entity_id": r["entity_id"], "name": r["name"], "entity_type": r["entity_type"],
                     "metadata": json.loads(r["metadata_json"])} for r in rows]

    def get_entity_count(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            return cursor.execute(
                "SELECT COUNT(*) FROM entities").fetchone()[0]

    def get_all_documents(self) -> list[dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute("""
                SELECT doc_id, file_name, file_path, source_type, file_size, created_at, modified_at, metadata_json
                FROM documents
                ORDER BY created_at DESC
            """).fetchall()
            results = []
            for r in rows:
                results.append({
                    "doc_id": r["doc_id"],
                    "file_name": r["file_name"],
                    "file_path": r["file_path"],
                    "source_type": r["source_type"],
                    "file_size": r["file_size"],
                    "created_at": r["created_at"],
                    "modified_at": r["modified_at"],
                    "metadata": json.loads(r["metadata_json"]) if r["metadata_json"] else {}
                })
            return results

    def is_file_indexed(self, file_path: str, modified_at: str) -> bool:
        """Checks if a file path is already indexed with the same modified timestamp."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            row = cursor.execute(
                "SELECT modified_at FROM documents WHERE file_path = ?",
                (str(file_path),
                 )).fetchone()
            return bool(row and str(row["modified_at"]) == str(modified_at))

    def get_document_by_path(self, file_path: str) -> dict[str, Any] | None:
        """Retrieves document record by file path."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            row = cursor.execute("""
                SELECT doc_id, file_name, file_path, source_type, file_size, created_at, modified_at, metadata_json
                FROM documents
                WHERE file_path = ?
            """, (str(file_path),)).fetchone()
            if row:
                return {
                    "doc_id": row["doc_id"],
                    "file_name": row["file_name"],
                    "file_path": row["file_path"],
                    "source_type": row["source_type"],
                    "file_size": row["file_size"],
                    "created_at": row["created_at"],
                    "modified_at": row["modified_at"],
                    "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {}
                }
            return None

    def get_chunks_by_doc_id(self, doc_id: str) -> list[dict[str, Any]]:
        """Retrieves all chunk records for a given document ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute("""
                SELECT record_id, doc_id, chunk_index, content, summary_or_transcript, embedding_json
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC
            """, (doc_id,)).fetchall()
            results = []
            for row in rows:
                results.append({
                    "record_id": row["record_id"],
                    "doc_id": row["doc_id"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "summary_or_transcript": row["summary_or_transcript"],
                    "embedding": json.loads(row["embedding_json"]) if row["embedding_json"] else None
                })
            return results

    def clear_database(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM documents")
            cursor.execute("DELETE FROM chunks")
            cursor.execute("DELETE FROM chunks_fts")
            cursor.execute("DELETE FROM entities")
            cursor.execute("DELETE FROM entity_relations")
            cursor.execute("DELETE FROM temporal_events")
            conn.commit()
