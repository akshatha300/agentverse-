from typing import Any

import config
from agent.base_agent import BaseAgent
from agent.graph_agent import GraphAgent
from agent.ingestion_agent import IngestionAgent
from agent.retrieval_agent import RetrievalAgent
from ingestion.pipeline import IngestionPipeline
from memory.db_manager import DatabaseManager
from memory.entity_graph import EntityGraphManager
from memory.hybrid_retriever import HybridRetriever
from memory.vector_store import VectorStore
from models.schema import QueryIntent, QueryResponse, TemporalEvent


class IntentClassifier:
    """Classifies user queries into Locational, Temporal, Semantic, or Synthesis intent."""

    @staticmethod
    def classify(query: str) -> QueryIntent:
        q_lower = query.lower().strip()

        # Locational indicators
        if any(w in q_lower for w in ["where is", "where was", "which folder",
               "file path", "stored at", "saved in", "locate", "where can i find"]):
            return QueryIntent.LOCATIONAL

        # Temporal indicators
        if any(w in q_lower for w in ["when did", "when was", "what date",
               "timeline", "timestamp", "schedule", "deadline", "what time"]):
            return QueryIntent.TEMPORAL

        # Synthesis / Summary indicators
        if any(w in q_lower for w in [
               "summarize all", "overview of all", "everything about", "timeline overview", "recap"]):
            return QueryIntent.SYNTHESIS

        # Default to Semantic search
        return QueryIntent.SEMANTIC


class SupervisorAgent(BaseAgent):
    """
    Master Orchestrator Agent: Directs specialist sub-agents (Ingestion, Retrieval, Graph)
    and synthesizes multi-modal answers for the user.
    """

    def __init__(self, db_manager: DatabaseManager,
                 vector_store: VectorStore, entity_graph: EntityGraphManager):
        super().__init__(
            name="Supervisor Agent",
            role="System Orchestrator & Answer Synthesizer",
            description="Coordinates specialized sub-agents, routes intents, and synthesizes answers."
        )
        self.db = db_manager
        self.vector_store = vector_store
        self.entity_graph = entity_graph

        # Initialize Sub-Agents
        self.pipeline = IngestionPipeline(
            db_manager, vector_store, entity_graph)
        self.retriever = HybridRetriever(db_manager, vector_store)

        self.ingestion_agent = IngestionAgent(self.pipeline)
        self.retrieval_agent = RetrievalAgent(
            self.retriever, pipeline=self.pipeline)
        self.graph_agent = GraphAgent(db_manager, entity_graph)

    def execute_task(self, query: str, **kwargs) -> QueryResponse:
        """Coordinates sub-agents to answer the user query."""
        return self.answer_query(query)

    def answer_query(self, query: str) -> QueryResponse:
        # 1. Intent Classification
        intent = IntentClassifier.classify(query)

        # 2. Delegate to Retrieval Agent
        retrieval_output = self.retrieval_agent.execute_task(
            query, intent=intent)
        search_results = retrieval_output["search_results"]
        timeline_events_raw = retrieval_output["timeline_events_raw"]
        direct_locations = retrieval_output["direct_locations"]
        sources = retrieval_output["sources"]

        # 3. Delegate to Knowledge Graph Agent
        graph_output = self.graph_agent.execute_task(
            query, raw_timeline_events=timeline_events_raw)
        matched_entities = graph_output["matched_entities"]
        timeline_events = graph_output["timeline_events"]

        # 4. Synthesize Answer
        answer = self._synthesize_answer(
            query,
            intent,
            search_results,
            timeline_events,
            direct_locations)

        return QueryResponse(
            query=query,
            intent=intent,
            answer=answer,
            direct_locations=direct_locations,
            sources=sources,
            temporal_context=f"Found {
                len(timeline_events)} temporal reference points.",
            timeline_events=timeline_events,
            entities=matched_entities
        )

    def _synthesize_answer(self, query: str, intent: QueryIntent,
                           search_results: list[dict[str, Any]], timeline_events: list[TemporalEvent], direct_locations: list[dict[str, str]]) -> str:
        """Synthesizes structured output via LLM or local fallback synthesizer."""

        context_lines = []
        for idx, res in enumerate(search_results[:5], start=1):
            meta = res.get("metadata", {})
            context_lines.append(
                f"[{idx}] File: {meta.get('file_name')} (Path: {meta.get('file_path')})\n"
                f"    Date: {meta.get('created_at', 'Unknown')}\n"
                f"    Snippet: {res.get('content', '').strip()}\n"
            )
        context_block = "\n".join(
            context_lines) if context_lines else "No direct document content found."

        prompt = (
            f"You are the Supervisor AI Agent orchestrating the Personal Multi-Modal Knowledge Store.\n"
            f"User Query: '{query}'\n"
            f"Query Intent: {intent.value.upper()}\n\n"
            f"Sub-Agent Context Documents:\n{context_block}\n\n"
            f"Instructions:\n"
            f"1. Provide a precise, well-structured answer.\n"
            f"2. Cite exact source files and dates in parentheses e.g. (Source: filename.txt, 2026-07-12).\n"
            f"3. If locational, state the exact local file path.\n"
            f"4. Keep the tone helpful, technical, and concise."
        )

        # Try Groq (Ultra-fast Llama-3.3 70B inference)
        if config.GROQ_API_KEY:
            try:
                from openai import OpenAI
                client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=config.GROQ_API_KEY)
                resp = client.chat.completions.create(
                    model=config.GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=700
                )
                return resp.choices[0].message.content
            except Exception as e:
                print(f"Groq Synthesis error: {e}")

        # Try OpenAI
        if config.OPENAI_API_KEY:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=config.OPENAI_API_KEY)
                resp = client.chat.completions.create(
                    model=config.OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600
                )
                return resp.choices[0].message.content
            except Exception as e:
                print(f"OpenAI Synthesis error: {e}")

        # Try Gemini
        if config.GEMINI_API_KEY:
            try:
                from google import genai
                client = genai.Client(api_key=config.GEMINI_API_KEY)
                resp = client.models.generate_content(
                    model=config.GEMINI_MODEL,
                    contents=prompt
                )
                return resp.text
            except Exception as e:
                print(f"Gemini Synthesis error: {e}")

        # Local Fallback Synthesizer
        return self._local_fallback_synthesis(
            query, intent, search_results, timeline_events, direct_locations)

    def _local_fallback_synthesis(self, query: str, intent: QueryIntent,
                                  search_results: list[dict[str, Any]], timeline_events: list[TemporalEvent], direct_locations: list[dict[str, Any]]) -> str:
        if not search_results and not direct_locations:
            return f"❓ **No relevant files found for '{query}' in your index or local File Explorer.**\n\n*Tip: Go to the **Ingestion Manager** tab to scan specific folders or local drives.*"

        lines = []

        live_matches = [
            d for d in direct_locations if d.get("is_live_system_match")]
        if live_matches:
            lines.append(
                "⚡ **Found Matching File(s) in Your Local File Explorer:**\n")
            for lm in live_matches[:5]:
                lines.append(f"• 📄 **File:** `{lm['name']}`")
                lines.append(f"  📁 **Location:** `{lm['path']}`")
                lines.append(
                    "  *(Discovered directly from File Explorer & auto-indexed into memory)*\n")

        if search_results:
            lines.append(
                "\n### 📖 Retrieved Document Content & Text Snippets\n")
            seen_snippets = set()
            for idx, res in enumerate(search_results[:5], start=1):
                meta = res.get("metadata", {})
                f_name = meta.get("file_name", "Document")
                f_path = meta.get("file_path", "")
                snippet = res.get("content", "").strip()

                if snippet in seen_snippets:
                    continue
                seen_snippets.add(snippet)

                lines.append(f"**{idx}. File:** `{f_name}` (`{f_path}`)")
                lines.append(f"> {snippet[:500]}\n")

        return "\n".join(lines)
