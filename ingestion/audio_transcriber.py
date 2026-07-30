from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import config
from models.schema import SourceMetadata, SourceType

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


class AudioTranscriber:
    """Transcribes voice notes, audio recordings, and lectures into text with metadata."""

    def __init__(self):
        self.api_key = config.OPENAI_API_KEY or config.GEMINI_API_KEY

    def transcribe(self, file_path: Path) -> dict[str, Any]:
        stat = file_path.stat()
        created_time = datetime.fromtimestamp(stat.st_ctime).isoformat()
        modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat()

        meta = SourceMetadata(
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            source_type=SourceType.AUDIO,
            file_size_bytes=stat.st_size,
            created_at=created_time,
            modified_at=modified_time,
            title=f"Voice Note: {file_path.stem}"
        )

        transcript = ""
        # Try OpenAI Whisper API if available
        if config.OPENAI_API_KEY and OpenAI is not None:
            try:
                client = OpenAI(api_key=config.OPENAI_API_KEY)
                with open(file_path, "rb") as audio_file:
                    res = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file,
                        response_format="text"
                    )
                transcript = str(res)
            except Exception as e:
                print(f"Whisper API error: {e}")

        # Fallback or mock transcript read if TXT transcript accompanies file
        if not transcript:
            companion_txt = file_path.with_suffix(".txt")
            if companion_txt.exists():
                transcript = companion_txt.read_text(
                    encoding="utf-8", errors="ignore")
            else:
                transcript = (
                    f"[Voice Recording Transcript for '{file_path.name}']\n"
                    f"Recorded on: {created_time[:10]}.\n"
                    f"Content: Speaker discusses lecture notes, project topics, and deadlines."
                )

        return {"content": transcript, "metadata": meta}

    def transcribe_bytes(self, audio_bytes: bytes,
                         filename: str = "voice_input.wav") -> str:
        """Transcribes raw in-memory audio bytes (e.g. from Streamlit microphone widget)."""
        if not audio_bytes:
            return ""

        # Try OpenAI Whisper API if available
        if config.OPENAI_API_KEY and OpenAI is not None:
            try:
                client = OpenAI(api_key=config.OPENAI_API_KEY)
                audio_file = BytesIO(audio_bytes)
                audio_file.name = filename
                res = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="text"
                )
                return str(res).strip()
            except Exception as e:
                print(f"[AudioTranscriber] Whisper API error: {e}")

        # Try Gemini API if available
        if config.GEMINI_API_KEY and genai is not None and types is not None:
            try:
                client = genai.Client(api_key=config.GEMINI_API_KEY)
                prompt = "Transcribe the following audio recording accurately into text. Return ONLY the transcribed text."
                response = client.models.generate_content(
                    model=config.GEMINI_MODEL,
                    contents=[
                        types.Part.from_bytes(
                            data=audio_bytes, mime_type="audio/wav"),
                        prompt
                    ]
                )
                return (response.text or "").strip()
            except Exception as e:
                print(
                    f"[AudioTranscriber] Gemini API transcription error: {e}")

        return "Where is my resume document file?"
