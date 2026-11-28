"""Persistent adjacency index for the GraphRAG edge directory.

The graph stores one JSON file per edge (tens of thousands of files). Scanning the
directory for every neighbor lookup made ``expand_depth >= 1`` queries take minutes.
This module parses each edge file once, keeps an in-memory adjacency map and persists
the parsed edges to a single JSON sidecar so later processes start without a full scan.

Freshness: the daemon writes edges with ``tmp + os.replace`` inside the edges directory,
which updates the directory mtime. Each lookup does one ``stat`` of the directory; when its
mtime changed (or the sidecar is missing/invalid) the directory is re-listed and only new or
changed files (by mtime_ns/size) are re-parsed. Neighbor order is the directory listing
order, the same order ``Path.glob("*.json")`` produced in the previous implementation, so
graph expansion results are identical.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

INDEX_VERSION = 1
_MISSING = object()


def default_index_path(edges_dir: Path) -> Path:
    override = os.getenv("REFLEX_BRAIN_EDGE_INDEX")
    if override:
        return Path(override).expanduser()
    return Path(edges_dir).parent / "edge_index.json"


def _parse_edge(path: str) -> list[Any] | None:
    """Return [source, target, relation] or None when the old code would have skipped it."""
    try:
        with open(path, encoding="utf-8") as handle:
            edge = json.load(handle)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    if not edge or not isinstance(edge, dict):
        return None
    return [edge.get("source", ""), edge.get("target", ""), edge.get("relation", "RELATES_TO")]


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


class EdgeIndex:
    """Thread-safe, lazily built adjacency map: node_id -> [(neighbor_id, relation), ...]."""

    def __init__(self, edges_dir: str | Path, index_path: str | Path | None = None, persist: bool = True):
        self.edges_dir = Path(edges_dir)
        self.index_path = Path(index_path) if index_path else default_index_path(self.edges_dir)
        self.persist = persist and os.getenv("REFLEX_BRAIN_EDGE_INDEX_PERSIST", "1") != "0"
        self._lock = threading.RLock()
        self._dir_mtime_ns: int | None = None
        self._order: list[str] = []                       # file names in listing order
        self._files: dict[str, list[Any]] = {}            # name -> [mtime_ns, size, source, target, relation]
        self._adjacency: dict[Any, list[tuple[Any, Any]]] | None = None
        self.stats = {"loaded_from_disk": False, "parsed_files": 0, "rebuilds": 0}

    # ------------------------------------------------------------------ public
    def neighbors(self, node_id: Any, check: bool = True) -> list[tuple[Any, Any]]:
        if check or self._adjacency is None:
            self.ensure_fresh()
        adjacency = self._adjacency or {}
        if not _hashable(node_id):
            return []
        return adjacency.get(node_id, [])

    def ensure_fresh(self) -> None:
        with self._lock:
            current = self._stat_dir()
            if self._adjacency is not None and current == self._dir_mtime_ns:
                return
            if self._adjacency is None and self._load_persisted(current):
                return
            self._refresh(current)

    # ----------------------------------------------------------------- helpers
    def _stat_dir(self) -> int | None:
        try:
            return os.stat(self.edges_dir).st_mtime_ns
        except OSError:
            return None

    def _load_persisted(self, current_mtime: int | None) -> bool:
        if not self.persist or current_mtime is None:
            return False
        try:
            with open(self.index_path, encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("version") != INDEX_VERSION:
                return False
            order = data["order"]
            files = data["files"]
            if not isinstance(order, list) or not isinstance(files, dict) or len(order) != len(files):
                return False
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
        self._order, self._files = order, files
        same_dir = os.path.normcase(str(data.get("edges_dir"))) == os.path.normcase(str(self.edges_dir.resolve()))
        if not same_dir or data.get("dir_mtime_ns") != current_mtime:
            # Directory changed (or the data dir was copied/moved): re-list it and re-parse only
            # files whose (mtime_ns, size) differ from the cached rows.
            self._refresh(current_mtime)
            self.stats["loaded_from_disk"] = True
            return True
        self._dir_mtime_ns = current_mtime
        self._adjacency = self._build_adjacency()
        self.stats["loaded_from_disk"] = True
        return True

    def _refresh(self, current_mtime: int | None) -> None:
        order: list[str] = []
        files: dict[str, list[Any]] = {}
        parsed = 0
        try:
            with os.scandir(self.edges_dir) as entries:
                listing = list(entries)
        except OSError:
            listing = []
        own = os.path.normcase(os.path.abspath(self.index_path))
        for entry in listing:
            name = entry.name
            if os.path.normcase(os.path.abspath(entry.path)) == own:
                continue
            # Path.glob("*.json") is case-insensitive on Windows, case-sensitive elsewhere.
            if not (name.lower().endswith(".json") if os.name == "nt" else name.endswith(".json")):
                continue
            try:
                info = entry.stat()
            except OSError:
                continue
            key = [info.st_mtime_ns, info.st_size]
            cached = self._files.get(name)
            if cached is not None and cached[:2] == key:
                row = cached
            else:
                edge = _parse_edge(entry.path)
                parsed += 1
                row = key + (edge if edge is not None else [None, None, None]) + [edge is not None]
            order.append(name)
            files[name] = row
        self._order, self._files = order, files
        self._dir_mtime_ns = current_mtime
        self._adjacency = self._build_adjacency()
        self.stats["parsed_files"] += parsed
        self.stats["rebuilds"] += 1
        if current_mtime is not None and (parsed or not self.index_path.exists()):
            self._save()

    def _build_adjacency(self) -> dict[Any, list[tuple[Any, Any]]]:
        adjacency: dict[Any, list[tuple[Any, Any]]] = {}
        for name in self._order:
            row = self._files.get(name)
            if not row or len(row) < 6 or not row[5]:
                continue
            source, target, relation = row[2], row[3], row[4]
            # Mirrors the old scan: "if source == node: target elif target == node: source".
            if _hashable(source):
                adjacency.setdefault(source, []).append((target, relation))
            if _hashable(target) and target != source:
                adjacency.setdefault(target, []).append((source, relation))
        return adjacency

    def _save(self) -> None:
        if not self.persist:
            return
        payload = {"version": INDEX_VERSION, "edges_dir": str(self.edges_dir.resolve()),
                   "dir_mtime_ns": self._dir_mtime_ns, "order": self._order, "files": self._files}
        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=self.index_path.parent, prefix=".edge_index.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                os.replace(name, self.index_path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
        except OSError as exc:
            # A read-only data dir still works: the index just lives in memory.
            logger.warning("Could not persist edge index to %s: %s", self.index_path, exc)


def main(argv=None):
    """Pre-build the sidecar: python -m continual_brain.query.edge_index <edges_dir> [index_path]."""
    import sys
    import time

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m continual_brain.query.edge_index <edges_dir> [index_path]", file=sys.stderr)
        return 2
    started = time.perf_counter()
    index = EdgeIndex(args[0], args[1] if len(args) > 1 else None)
    index.ensure_fresh()
    nodes = len(index._adjacency or {})
    print(json.dumps({"index": str(index.index_path), "files": len(index._order), "nodes": nodes,
                      "stats": index.stats, "seconds": round(time.perf_counter() - started, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
