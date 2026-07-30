import base64
from datetime import datetime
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


class ImageProcessor:
    """Processes images, screenshots, and photos to extract OCR text and visual scene descriptions."""

    @staticmethod
    def _encode_image(image_path: Path) -> str:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    def process_image(self, file_path: Path) -> dict[str, Any]:
        stat = file_path.stat()
        created_time = datetime.fromtimestamp(stat.st_ctime).isoformat()
        modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat()

        meta = SourceMetadata(
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            source_type=SourceType.IMAGE,
            file_size_bytes=stat.st_size,
            created_at=created_time,
            modified_at=modified_time,
            title=f"Photo / Screenshot: {file_path.stem}"
        )

        description_and_ocr = ""

        # Try OpenAI Vision if key exists
        if config.OPENAI_API_KEY and OpenAI is not None:
            try:
                client = OpenAI(api_key=config.OPENAI_API_KEY)
                base64_image = self._encode_image(file_path)
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Describe this image in detail and extract all visible text (OCR). Note dates, names, slide titles, or diagrams."},
                                {"type": "image_url", "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"}}
                            ]
                        }
                    ],
                    max_tokens=500
                )
                description_and_ocr = response.choices[0].message.content or ""
            except Exception as e:
                print(f"OpenAI Vision error: {e}")

        # Try Gemini Vision if key exists and OpenAI didn't produce result
        if not description_and_ocr and config.GEMINI_API_KEY and genai is not None and types is not None:
            try:
                client = genai.Client(api_key=config.GEMINI_API_KEY)
                ext = file_path.suffix.lower()
                mime = "image/png" if ext == ".png" else "image/jpeg"
                with open(file_path, "rb") as f:
                    img_bytes = f.read()
                response = client.models.generate_content(
                    model=config.GEMINI_MODEL,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type=mime),
                        "Describe this image in detail and extract all visible text (OCR)."
                    ]
                )
                description_and_ocr = response.text or ""
            except Exception as e:
                print(f"Gemini Vision error: {e}")

        # Fallback if no API key or image description text companion
        if not description_and_ocr:
            companion_txt = file_path.with_suffix(".txt")
            if companion_txt.exists():
                description_and_ocr = companion_txt.read_text(
                    encoding="utf-8", errors="ignore")
            else:
                description_and_ocr = (
                    f"[Image Content Description for '{file_path.name}']\n"
                    f"File created: {created_time[:10]}.\n"
                    f"Visual note / photo stored at: {file_path.resolve()}"
                )

        return {"content": description_and_ocr or "", "metadata": meta}
