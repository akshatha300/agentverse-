from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    PDF = "pdf"
    DOC = "doc"
    TEXT = "text"
    AUDIO = "audio"
    IMAGE = "image"
    WHATSAPP = "whatsapp"
    SLACK = "slack"
    NOTE = "note"


class QueryIntent(str, Enum):
    LOCATIONAL = "locational"   # Where is X saved?
    TEMPORAL = "temporal"       # When did Y happen / when was Z mentioned?
    SEMANTIC = "semantic"       # Search or summarize specific concepts
    SYNTHESIS = "synthesis"     # Multi-document overview / timeline


class EntityType(str, Enum):
    PERSON = "person"
    LOCATION = "location"
    DATE_EVENT = "date_event"
    TOPIC = "topic"
    FILE_SOURCE = "file_source"


class EntityNode(BaseModel):
    entity_id: str
    name: str
    entity_type: EntityType
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityRelation(BaseModel):
    source_entity_id: str
    target_entity_id: str
    relation_type: str  # e.g., "MENTIONED_IN", "SENT_BY", "OCCURRED_ON", "DISCUSSED"
    weight: float = 1.0
    doc_id: str | None = None
    record_id: str | None = None


class TemporalEvent(BaseModel):
    event_id: str
    title: str
    description: str
    timestamp: str  # ISO string or YYYY-MM-DD
    source_file: str
    source_path: str
    source_type: SourceType
    entities_involved: list[str] = Field(default_factory=list)


class SourceMetadata(BaseModel):
    file_name: str
    file_path: str
    source_type: SourceType
    file_size_bytes: int = 0
    created_at: str
    modified_at: str
    author_or_sender: str | None = "Unknown"
    title: str | None = None
    tags: list[str] = Field(default_factory=list)
    custom_metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryRecord(BaseModel):
    record_id: str
    doc_id: str
    chunk_index: int
    content: str
    summary_or_transcript: str | None = None
    metadata: SourceMetadata
    embedding: list[float] | None = None


class SearchResult(BaseModel):
    record: MemoryRecord
    score: float
    retrieval_method: str  # 'vector', 'bm25', 'temporal', 'hybrid'


class QueryResponse(BaseModel):
    query: str
    intent: QueryIntent
    answer: str
    direct_locations: list[dict[str, Any]] = Field(
        default_factory=list)  # [{'name': ..., 'path': ..., 'type': ...}]
    sources: list[dict[str, Any]] = Field(default_factory=list)
    temporal_context: str | None = None
    timeline_events: list[TemporalEvent] = Field(default_factory=list)
    entities: list[dict[str, Any]] = Field(default_factory=list)


class IngestionSummary(BaseModel):
    total_files_processed: int
    successful_files: int
    failed_files: int
    total_chunks_created: int
    total_entities_extracted: int
    processed_details: list[dict[str, Any]] = Field(default_factory=list)
