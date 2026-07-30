import re
from typing import Any

from memory.db_manager import DatabaseManager
from models.schema import EntityType


class EntityGraphManager:
    """Extracts, indexes, and queries entity relationships and temporal events across documents."""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    def extract_and_link_entities(self, doc_id: str, chunk_id: str, content: str, source_file: str,
                                  source_path: str, source_type: str, created_at: str) -> dict[str, Any]:
        """Extracts people, dates, events, and topics from content and connects them in the database."""
        extracted_entities = []
        extracted_events = []

        # 1. Date / Temporal Extraction Regex
        date_patterns = [
            r"\b(\d{4}-\d{2}-\d{2})\b",
            r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b",
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
            r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b"
        ]

        found_dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            for m in matches:
                date_str = m if isinstance(m, str) else m[0]
                found_dates.append(date_str)

        # 2. People / Sender extraction (capitalized names, WhatsApp senders,
        # @mentions)
        people_pattern = r"(?:@([a-zA-Z0-9_-]+)|\[?\d{2}/\d{2}/\d{2,4},?\s*\d{2}:\d{2}\]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?):)"
        people_matches = re.findall(people_pattern, content)
        found_people = set()
        for p in people_matches:
            name = p[0] or p[1]
            if name and len(name) > 1:
                found_people.add(name.strip())

        # 3. File entity
        file_entity_id = f"file_{doc_id}"
        self.db.insert_entity(
            file_entity_id, source_file, EntityType.FILE_SOURCE.value, {
                "path": source_path, "type": source_type})

        # Save extracted people
        for person in found_people:
            person_id = f"person_{person.lower().replace(' ', '_')}"
            self.db.insert_entity(person_id, person, EntityType.PERSON.value)
            self.db.insert_entity_relation(
                person_id, file_entity_id, "MENTIONED_IN", 1.0, doc_id, chunk_id)
            extracted_entities.append(
                {"id": person_id, "name": person, "type": "person"})

        # Save extracted dates & create temporal events
        for idx, date_str in enumerate(found_dates):
            date_id = f"date_{
                date_str.lower().replace(
                    ' ',
                    '_').replace(
                    '/',
                    '_')}"
            self.db.insert_entity(
                date_id, date_str, EntityType.DATE_EVENT.value)
            self.db.insert_entity_relation(
                file_entity_id, date_id, "OCCURRED_ON", 1.0, doc_id, chunk_id)
            extracted_entities.append(
                {"id": date_id, "name": date_str, "type": "date"})

            # Register temporal event
            event_id = f"evt_{chunk_id}_{idx}"
            summary_desc = content[:250] + \
                ("..." if len(content) > 250 else "")
            self.db.insert_temporal_event(
                event_id=event_id,
                title=f"Event in {source_file}",
                description=summary_desc,
                timestamp=date_str,
                source_file=source_file,
                source_path=source_path,
                source_type=source_type,
                entities=list(found_people)
            )
            extracted_events.append(event_id)

        # Also register file modification timestamp as fallback temporal event
        # if no date extracted
        if not found_dates and created_at:
            event_id = f"evt_{chunk_id}_created"
            summary_desc = content[:250] + \
                ("..." if len(content) > 250 else "")
            self.db.insert_temporal_event(
                event_id=event_id,
                title=f"Ingested {source_file}",
                description=summary_desc,
                timestamp=created_at[:10],
                source_file=source_file,
                source_path=source_path,
                source_type=source_type,
                entities=list(found_people)
            )

        return {"entities": extracted_entities, "events": extracted_events}

    def search_entities(self, query: str) -> list[dict[str, Any]]:
        all_entities = self.db.get_all_entities()
        query_lower = query.lower()
        matched = [e for e in all_entities if e["name"].lower(
        ) in query_lower or query_lower in e["name"].lower()]
        return matched
