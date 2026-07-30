import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import config
from ingestion.audio_transcriber import AudioTranscriber
from ingestion.chat_parser import ChatParser
from ingestion.document_parser import DocumentParser
from ingestion.image_ocr import ImageProcessor
from ingestion.system_scanner import SystemFileScanner
from memory.db_manager import DatabaseManager
from memory.entity_graph import EntityGraphManager
from memory.vector_store import VectorStore
from models.schema import IngestionSummary, MemoryRecord, SourceMetadata


class IngestionPipeline:
    """Orchestrates parsing, chunking, embedding generation, entity extraction, and memory storage."""

    def __init__(self, db_manager: DatabaseManager,
                 vector_store: VectorStore, entity_graph: EntityGraphManager):
        self.db = db_manager
        self.vector_store = vector_store
        self.entity_graph = entity_graph
        self.doc_parser = DocumentParser()
        self.audio_parser = AudioTranscriber()
        self.image_parser = ImageProcessor()
        self.chat_parser = ChatParser()

    def chunk_text(self, text: str, chunk_size: int = config.CHUNK_SIZE,
                   overlap: int = config.CHUNK_OVERLAP) -> list[str]:
        """Splits long text into overlapping chunks."""
        if not text or not text.strip():
            return []

        words = text.split()
        if len(words) <= chunk_size:
            return [" ".join(words)]

        chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunks.append(" ".join(chunk_words))
            if end >= len(words):
                break
            start += (chunk_size - overlap)
        return chunks

    def process_file(self, file_path: Path) -> dict[str, Any]:
        """Ingests a single file through the appropriate parser."""
        suffix = file_path.suffix.lower()
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"

        # Route parser
        if suffix in config.SUPPORTED_DOCS:
            parsed = self.doc_parser.parse_file(file_path)
        elif suffix in config.SUPPORTED_AUDIO:
            parsed = self.audio_parser.transcribe(file_path)
        elif suffix in config.SUPPORTED_IMAGES:
            parsed = self.image_parser.process_image(file_path)
        elif suffix in config.SUPPORTED_CHATS or "whatsapp" in file_path.name.lower():
            parsed = self.chat_parser.parse_whatsapp(file_path)
        elif "slack" in file_path.name.lower():
            parsed = self.chat_parser.parse_slack(file_path)
        else:
            # General text fallback
            parsed = self.doc_parser._parse_text(file_path)

        content = parsed["content"]
        metadata: SourceMetadata = parsed["metadata"]

        # Split into chunks
        text_chunks = self.chunk_text(content)
        memory_records = []

        total_entities = 0
        for idx, chunk_str in enumerate(text_chunks):
            record_id = f"{doc_id}_chk_{idx}"

            # Generate embedding
            embedding = self.vector_store.get_embedding(chunk_str)

            # Create MemoryRecord
            rec = MemoryRecord(
                record_id=record_id,
                doc_id=doc_id,
                chunk_index=idx,
                content=chunk_str,
                summary_or_transcript=content[:200] if idx == 0 else None,
                metadata=metadata,
                embedding=embedding
            )
            memory_records.append(rec)

            # Entity & Temporal extraction
            entity_info = self.entity_graph.extract_and_link_entities(
                doc_id=doc_id,
                chunk_id=record_id,
                content=chunk_str,
                source_file=metadata.file_name,
                source_path=metadata.file_path,
                source_type=metadata.source_type.value,
                created_at=metadata.created_at
            )
            total_entities += len(entity_info["entities"])

        # Insert document and chunks into DB
        self.db.insert_document_and_chunks(doc_id, metadata, memory_records)

        return {
            "doc_id": doc_id,
            "file_name": metadata.file_name,
            "chunks_count": len(memory_records),
            "entities_count": total_entities,
            "status": "success"
        }

    def process_directory(self, dir_path: Path) -> IngestionSummary:
        """Processes all supported files in a directory recursively, skipping excluded system/build directories."""
        if not dir_path.exists():
            return IngestionSummary(
                total_files_processed=0,
                successful_files=0,
                failed_files=0,
                total_chunks_created=0,
                total_entities_extracted=0,
                processed_details=[]
            )

        supported_exts = config.SUPPORTED_DOCS | config.SUPPORTED_AUDIO | config.SUPPORTED_IMAGES | config.SUPPORTED_CHATS
        files: list[Path] = []

        try:
            for dirpath, dirnames, filenames in os.walk(
                    dir_path, topdown=True):
                # Prune excluded folders (AppData, node_modules, .git,
                # __pycache__, etc.)
                dirnames[:] = [
                    d for d in dirnames if d not in SystemFileScanner.EXCLUDED_DIRS and not d.startswith(".")]

                for fname in filenames:
                    f_path = Path(dirpath) / fname
                    if f_path.suffix.lower() in supported_exts:
                        files.append(f_path)
        except Exception as e:
            print(
                f"[IngestionPipeline] Error scanning directory {dir_path}: {e}")

        successful = 0
        failed = 0
        total_chunks = 0
        total_entities = 0
        details = []

        for f in files:
            try:
                # Skip already indexed files if unmodified
                mod_time = datetime.fromtimestamp(
                    f.stat().st_mtime).isoformat()
                if self.db.is_file_indexed(str(f.resolve()), mod_time):
                    continue

                res = self.process_file(f)
                successful += 1
                total_chunks += res["chunks_count"]
                total_entities += res["entities_count"]
                details.append(res)
            except Exception as e:
                failed += 1
                details.append({
                    "file_name": f.name,
                    "error": str(e),
                    "status": "failed"
                })

        return IngestionSummary(
            total_files_processed=len(files),
            successful_files=successful,
            failed_files=failed,
            total_chunks_created=total_chunks,
            total_entities_extracted=total_entities,
            processed_details=details
        )
