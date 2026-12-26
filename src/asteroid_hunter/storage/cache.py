"""Resumable, disk-bounded LRU cache for JWST FITS and Roman WFI ASDF downloads."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class CacheManager:
    """Tracks cached space-telescope frames and enforces a configurable byte budget via LRU eviction."""

    def __init__(self, cache_dir: Path | str, max_bytes: int = 2 * 1024**3) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.manifest_path = self.cache_dir / "manifest.json"
        self._entries: dict[str, dict[str, Any]] = self._load_manifest()

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_manifest(self) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def path_for(self, key: str, filename: str) -> Path:
        safe_key = key.replace("/", "_").replace(":", "_")
        subdir = self.cache_dir / safe_key
        subdir.mkdir(parents=True, exist_ok=True)
        return subdir / filename

    def get(self, key: str) -> Path | None:
        entry = self._entries.get(key)
        if not entry:
            return None
        path = Path(entry["path"])
        if not path.exists():
            self._entries.pop(key, None)
            self._save_manifest()
            return None
        entry["last_access"] = time.time()
        self._save_manifest()
        return path

    def register(self, key: str, path: Path, metadata: dict[str, Any] | None = None) -> list[str]:
        """Register a downloaded file and evict least-recently-used entries if over budget."""
        size = path.stat().st_size if path.exists() else 0
        now = time.time()
        self._entries[key] = {
            "path": str(path),
            "size_bytes": size,
            "created": now,
            "last_access": now,
            "metadata": metadata or {},
        }
        evicted = self.enforce_budget(protected_keys={key})
        self._save_manifest()
        return evicted

    def total_bytes(self) -> int:
        total = 0
        for entry in self._entries.values():
            p = Path(entry["path"])
            if p.exists():
                total += p.stat().st_size
        return total

    def enforce_budget(self, protected_keys: set[str] | None = None) -> list[str]:
        protected = protected_keys or set()
        evicted: list[str] = []
        # Remove stale entries whose files disappeared
        for k in list(self._entries.keys()):
            if not Path(self._entries[k]["path"]).exists():
                self._entries.pop(k, None)

        total = self.total_bytes()
        if total <= self.max_bytes:
            return evicted

        # Sort oldest-accessed first
        ordered = sorted(
            self._entries.items(),
            key=lambda kv: kv[1].get("last_access", 0.0),
        )
        for key, entry in ordered:
            if total <= self.max_bytes:
                break
            if key in protected:
                continue
            path = Path(entry["path"])
            size = path.stat().st_size if path.exists() else 0
            try:
                if path.exists():
                    path.unlink()
                # Clean empty parent folder inside cache_dir
                if path.parent != self.cache_dir and path.parent.exists() and not any(path.parent.iterdir()):
                    path.parent.rmdir()
            except OSError:
                pass
            self._entries.pop(key, None)
            total = max(0, total - size)
            evicted.append(key)

        return evicted

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._entries),
            "total_bytes": self.total_bytes(),
            "max_bytes": self.max_bytes,
            "utilization_pct": round(100.0 * self.total_bytes() / max(1, self.max_bytes), 2),
        }
