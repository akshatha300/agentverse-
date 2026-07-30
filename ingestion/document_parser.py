from datetime import datetime
from pathlib import Path
from typing import Any

from models.schema import SourceMetadata, SourceType

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None


class DocumentParser:
    """Parses PDFs, DOCX, TXT, and Markdown files into raw text with temporal metadata."""

    @staticmethod
    def extract_file_metadata(file_path: Path,
                              source_type: SourceType) -> SourceMetadata:
        stat = file_path.stat()
        created_time = datetime.fromtimestamp(stat.st_ctime).isoformat()
        modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat()

        return SourceMetadata(
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            source_type=source_type,
            file_size_bytes=stat.st_size,
            created_at=created_time,
            modified_at=modified_time,
            title=file_path.stem
        )

    def parse_file(self, file_path: Path) -> dict[str, Any]:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(file_path)
        elif suffix in {".docx", ".doc"}:
            return self._parse_docx(file_path)
        else:
            # Fallback text parser for .txt, .md, .py, .json, .csv, .ipynb,
            # .html, .rtf, etc.
            return self._parse_text(file_path)

    def _parse_pdf(self, file_path: Path) -> dict[str, Any]:
        text_content = []
        if pypdf is not None:
            try:
                reader = pypdf.PdfReader(str(file_path))
                for idx, page in enumerate(reader.pages):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        text_content.append(
                            f"--- Page {idx + 1} ---\n{page_text}")
            except Exception as e:
                text_content.append(f"[PDF Extraction Error: {e!s}]")

        full_text = "\n\n".join(
            text_content) if text_content else f"Empty PDF: {file_path.name}"
        meta = self.extract_file_metadata(file_path, SourceType.PDF)
        return {"content": full_text, "metadata": meta}

    def _parse_docx(self, file_path: Path) -> dict[str, Any]:
        full_text = ""
        if docx is not None:
            try:
                doc = docx.Document(str(file_path))
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
                full_text = "\n\n".join(paragraphs)
            except Exception:
                full_text = file_path.read_text(errors="ignore")
        else:
            full_text = file_path.read_text(errors="ignore")

        meta = self.extract_file_metadata(file_path, SourceType.DOC)
        return {"content": full_text, "metadata": meta}

    def _parse_text(self, file_path: Path) -> dict[str, Any]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception as e:
            content = f"[File Read Note: {e!s} - {file_path.name}]"
        meta = self.extract_file_metadata(file_path, SourceType.TEXT)
        return {"content": content, "metadata": meta}
