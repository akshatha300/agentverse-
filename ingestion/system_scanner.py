import os
import string
import sys
from pathlib import Path
from typing import Any

import config


class SystemFileScanner:
    """
    Scans and searches local user drives (C:\\, D:\\, E:\\, etc.) and user directories
    (Desktop, Documents, Downloads, OneDrive, User Home) giving the agent complete access to the File Explorer.
    """

    # Excluded directories to prevent indexing build files, virtualenvs,
    # system caches, or huge OS binaries
    EXCLUDED_DIRS: set[str] = {
        "AppData", ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
        ".vscode", ".idea", "$Recycle.Bin", "System Volume Information", "Windows",
        "Program Files", "Program Files (x86)", ".gemini", ".cache", "site-packages",
        "msocache", "Recovery", "Config.Msi"
    }

    @staticmethod
    def get_standard_user_directories() -> dict[str, Path]:
        """Returns standard user directories on Windows / macOS / Linux that exist."""
        home = Path.home()
        dirs = {
            "User Home": home,
            "Desktop": home / "Desktop",
            "Documents": home / "Documents",
            "Downloads": home / "Downloads",
            "OneDrive": home / "OneDrive",
        }
        return {name: path for name, path in dirs.items() if path.exists()}

    @staticmethod
    def get_all_available_drives() -> dict[str, Path]:
        """Discovers all available drive letters (C:\\, D:\\, E:\\, etc.) and user home paths on the system."""
        roots = {}
        if sys.platform == "win32":
            for letter in string.ascii_uppercase:
                drive_path = Path(f"{letter}:\\")
                if drive_path.exists():
                    roots[f"Drive ({letter}:)"] = drive_path
        else:
            roots["Root (/)"] = Path("/")

        home = Path.home()
        if home.exists() and "User Home" not in roots:
            roots["User Home"] = home

        return roots

    @classmethod
    def search_system_files(
            cls, query: str, search_roots: list[Path] | None = None, max_results: int = 20) -> list[dict[str, Any]]:
        """
        Performs a fast live file system search across all local drives and directories for files matching query terms.
        """
        if not search_roots:
            # Default to all drive roots (C:\, D:\, etc.) + user home
            # directories for full File Explorer access!
            search_roots = list(cls.get_all_available_drives().values(
            )) + list(cls.get_standard_user_directories().values())

        stop_words = {
            "where", "is", "my", "the", "a", "an", "in", "on", "at", "for", "of", "to",
            "what", "when", "did", "how", "which", "saved", "stored", "located", "file",
            "folder", "path", "find", "cant", "can", "you", "me", "show", "get", "open"
        }
        query_terms = [term.lower() for term in query.split(
        ) if term.lower() not in stop_words and len(term) > 1]

        if not query_terms:
            return []

        supported_exts = config.SUPPORTED_DOCS | config.SUPPORTED_AUDIO | config.SUPPORTED_IMAGES | config.SUPPORTED_CHATS
        matches = []
        seen_paths = set()

        for root in search_roots:
            if len(matches) >= max_results:
                break
            if not root.exists():
                continue

            try:
                for dirpath, dirnames, filenames in os.walk(
                        root, topdown=True):
                    # Prune excluded subdirectories in-place
                    dirnames[:] = [
                        d for d in dirnames if d not in cls.EXCLUDED_DIRS and not d.startswith(".")]

                    for fname in filenames:
                        fname_lower = fname.lower()
                        ext = Path(fname).suffix.lower()
                        if ext not in supported_exts and not any(
                                fname_lower.endswith(e) for e in supported_exts):
                            continue

                        # Match query terms in filename
                        if any(term in fname_lower for term in query_terms):
                            full_path = Path(dirpath) / fname
                            abs_path_str = str(full_path.resolve())

                            if abs_path_str in seen_paths:
                                continue
                            seen_paths.add(abs_path_str)

                            try:
                                stat = full_path.stat()
                                matches.append({
                                    "file_name": fname,
                                    "file_path": abs_path_str,
                                    "file_size": stat.st_size,
                                    "modified_at": str(stat.st_mtime),
                                    "source_type": ext.lstrip(".") if ext else "txt"
                                })
                            except Exception:
                                pass

                            if len(matches) >= max_results:
                                break
                    if len(matches) >= max_results:
                        break
            except Exception as e:
                print(f"[SystemFileScanner] Error searching in {root}: {e}")

        return matches
