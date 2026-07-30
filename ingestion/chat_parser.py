import re
from datetime import datetime
from pathlib import Path
from typing import Any

from models.schema import SourceMetadata, SourceType


class ChatParser:
    """Parses WhatsApp and Slack chat export files into timestamped message records."""

    @staticmethod
    def parse_whatsapp(file_path: Path) -> dict[str, Any]:
        stat = file_path.stat()
        created_time = datetime.fromtimestamp(stat.st_ctime).isoformat()
        modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat()

        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")

        # Standard WhatsApp format regex: [DD/MM/YY, HH:MM:SS] Sender: Message
        # or DD/MM/YY, HH:MM - Sender: Message
        pattern = r"(?:\[?(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4},\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\]?)\s*-?\s*([^:]+):\s*(.*)"

        matches = re.findall(pattern, raw_text)
        formatted_messages = []

        for date_str, sender, msg in matches:
            formatted_messages.append(
                f"[{date_str.strip()}] {sender.strip()}: {msg.strip()}")

        full_content = "\n".join(
            formatted_messages) if formatted_messages else raw_text

        meta = SourceMetadata(
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            source_type=SourceType.WHATSAPP,
            file_size_bytes=stat.st_size,
            created_at=created_time,
            modified_at=modified_time,
            title=f"WhatsApp Chat: {file_path.stem}"
        )

        return {"content": full_content, "metadata": meta}

    @staticmethod
    def parse_slack(file_path: Path) -> dict[str, Any]:
        stat = file_path.stat()
        created_time = datetime.fromtimestamp(stat.st_ctime).isoformat()
        modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat()

        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")

        meta = SourceMetadata(
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            source_type=SourceType.SLACK,
            file_size_bytes=stat.st_size,
            created_at=created_time,
            modified_at=modified_time,
            title=f"Slack Channel Export: {file_path.stem}"
        )

        return {"content": raw_text, "metadata": meta}
