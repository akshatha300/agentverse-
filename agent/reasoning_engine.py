"""
Backwards Compatibility Module:
Exports SupervisorAgent as ReasoningEngine to support existing entry points.
"""

from agent.base_agent import BaseAgent
from agent.graph_agent import GraphAgent
from agent.ingestion_agent import IngestionAgent
from agent.retrieval_agent import RetrievalAgent
from agent.supervisor_agent import IntentClassifier, SupervisorAgent
from agent.supervisor_agent import SupervisorAgent as ReasoningEngine

__all__ = [
    "BaseAgent",
    "GraphAgent",
    "IngestionAgent",
    "IntentClassifier",
    "ReasoningEngine",
    "RetrievalAgent",
    "SupervisorAgent",
]
