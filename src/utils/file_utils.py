"""
src/utils/file_utils.py

File hashing and JSON log management for tracking processed PDFs.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional


def get_file_hash(file_path: str, chunk_size: int = 4096) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


class ProcessedLog:
    """Manages persistent log of already processed PDFs (by hash)."""

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.data = self._load()

    def _load(self) -> Dict:
        """Load JSON log; return empty dict if file missing, empty, or corrupted."""
        if not self.log_path.exists():
            return {}

        try:
            # Check if file is empty
            if self.log_path.stat().st_size == 0:
                print(f"Warning: {self.log_path} is empty. Starting fresh.")
                return {}

            with open(self.log_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            print(f"Warning: Could not load {self.log_path} due to {e}. Starting fresh.")
            # Optionally backup the corrupted file
            backup_path = self.log_path.with_suffix(".json.corrupted")
            try:
                self.log_path.rename(backup_path)
                print(f"Backed up corrupted log to {backup_path}")
            except OSError:
                pass
            return {}

    def save(self):
        """Write current data to JSON file."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def is_processed(self, file_path: str) -> bool:
        """Check if a file has been processed (by hash)."""
        file_hash = get_file_hash(file_path)
        return file_hash in self.data

    def mark_processed(self, file_path: str, metadata: Optional[Dict] = None):
        """Mark a file as successfully processed."""
        file_hash = get_file_hash(file_path)
        self.data[file_hash] = {
            "path": str(file_path),
            "status": "embedded",
            "metadata": metadata or {}
        }
        self.save()