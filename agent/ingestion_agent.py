from pathlib import Path
from typing import Any

from agent.base_agent import BaseAgent
from ingestion.pipeline import IngestionPipeline
from models.schema import IngestionSummary


class IngestionAgent(BaseAgent):
    """Autonomous Ingestion Specialist Agent: Watches, scans, parses, and indexes multi-modal local files."""

    def __init__(self, pipeline: IngestionPipeline):
        super().__init__(
            name="Ingestion Agent",
            role="Multi-Modal Data Parsing & Indexing Specialist",
            description="Scans local directories, parses PDFs, Audio, OCR, and Chat files into the Unified Memory Index."
        )
        self.pipeline = pipeline

    def execute_task(self, task_input: str | Path,
                     action: str = "scan_directory", **kwargs) -> dict[str, Any]:
        """
        Executes ingestion tasks:
        - action='scan_directory': Auto-scans directory path.
        - action='process_file': Processes a single file path.
        """
        path = Path(task_input)

        if action == "process_file":
            result = self.pipeline.process_file(path)
            return {
                "agent": self.name,
                "action": action,
                "status": "success",
                "result": result
            }

        else:  # scan_directory
            summary: IngestionSummary = self.pipeline.process_directory(path)
            return {
                "agent": self.name,
                "action": action,
                "status": "success",
                "processed_files": summary.successful_files,
                "failed_files": summary.failed_files,
                "total_chunks": summary.total_chunks_created,
                "total_entities": summary.total_entities_extracted,
                "summary": summary
            }
