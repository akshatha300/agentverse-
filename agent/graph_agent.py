from typing import Any

from agent.base_agent import BaseAgent
from memory.db_manager import DatabaseManager
from memory.entity_graph import EntityGraphManager
from models.schema import TemporalEvent


class GraphAgent(BaseAgent):
    """Knowledge Graph & Timeline Specialist Agent: Traverses entity relationships and temporal timelines."""

    def __init__(self, db_manager: DatabaseManager,
                 entity_graph: EntityGraphManager):
        super().__init__(
            name="Graph & Timeline Agent",
            role="Entity Graph & Chronological Timeline Specialist",
            description="Extracts entity network structures, traces relationships, and organizes temporal events."
        )
        self.db = db_manager
        self.entity_graph = entity_graph

    def execute_task(self, query: str, raw_timeline_events:
                     list[dict[str, Any]] | None = None, **kwargs) -> dict[str, Any]:
        """Performs entity graph lookup and formats temporal events."""
        matched_entities = self.entity_graph.search_entities(query)

        # Get all database temporal events if none passed directly
        if raw_timeline_events is None:
            raw_timeline_events = self.db.get_all_temporal_events(limit=50)

        timeline_events = []
        for e in raw_timeline_events:
            timeline_events.append(
                TemporalEvent(
                    event_id=e.get("event_id", ""),
                    title=e.get("title", ""),
                    description=e.get("description", ""),
                    timestamp=e.get("timestamp", ""),
                    source_file=e.get("source_file", ""),
                    source_path=e.get("source_path", ""),
                    source_type=e.get("source_type", ""),
                    entities_involved=e.get("entities_involved", [])
                )
            )

        return {
            "agent": self.name,
            "query": query,
            "matched_entities": matched_entities,
            "timeline_events": timeline_events,
            "event_count": len(timeline_events)
        }
