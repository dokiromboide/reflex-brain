"""Fill and audit the GraphRAG graph stored under ``<data-dir>/brain``.

Two operations, both safe to re-run (skills are not added here: hermes-skill-search and the
skill router already index them):

* :func:`sync_index` makes ``brain_index.faiss`` + ``brain_nodes_map.json`` match the node
  files: missing nodes are embedded and added, entries whose node file is gone (and duplicate
  entries) are dropped. Existing vectors are kept, never re-embedded.
* :func:`audit` reports the gaps without changing anything: dangling edges, isolated nodes,
  nodes missing from the vector index, and stale index entries.

File layout matches the daemon and :class:`~continual_brain.query.brain_querier.BrainQuerier`:
one JSON file per node (``node_path``) and one per edge.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continual_brain.query.brain_querier import EMBED_DIM, node_path

SAMPLE = 20  # ids listed per problem in audit reports


Embedder = Callable[[Sequence[str]], Any]  # texts -> array-like (n, dim), L2-normalised


# ------------------------------------------------------------------------------------ paths
@dataclass(frozen=True)
class BrainPaths:
    root: Path  # <data-dir>/brain

    @classmethod
    def from_data_dir(cls, data_dir: str | os.PathLike) -> BrainPaths:
        return cls(Path(data_dir).expanduser() / "brain")

    @property
    def nodes(self) -> Path:
        return self.root / "nodes"

    @property
    def edges(self) -> Path:
        return self.root / "edges"

    @property
    def index(self) -> Path:
        return self.root / "brain_index.faiss"

    @property
    def map(self) -> Path:
        return self.root / "brain_nodes_map.json"

    def ensure(self) -> None:
        self.nodes.mkdir(parents=True, exist_ok=True)
        self.edges.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def node_text(data: dict) -> str:
    """Text used for embeddings: same precedence as the topic builder, label as last resort."""
    content = (
        data.get("content") or (data.get("properties") or {}).get("content") or data.get("text")
    )
    return str(content or data.get("label") or "")


def iter_nodes(nodes_dir: Path) -> Iterable[tuple[str, dict]]:
    """(node_id, data) for every readable node file; the id is the ``id`` field or the file stem."""
    if not nodes_dir.is_dir():
        return
    for path in sorted(nodes_dir.glob("*.json")):
        data = _read_json(path)
        if isinstance(data, dict):
            yield str(data.get("id") or path.stem), data


def iter_edges(edges_dir: Path) -> Iterable[tuple[Path, dict]]:
    if not edges_dir.is_dir():
        return
    for path in sorted(edges_dir.glob("*.json")):
        data = _read_json(path)
        if isinstance(data, dict) and data:
            yield path, data


# ------------------------------------------------------------------------------ vector index
def default_embedder(batch_size: int = 64) -> Embedder:
    def embed(texts: Sequence[str]) -> Any:
        from continual_brain.query.brain_querier import get_embedder

        return get_embedder().encode(
            list(texts), batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True
        )

    return embed


def load_index(paths: BrainPaths) -> tuple[Any, list[str]]:
    """(faiss index, id list). A missing index gives an empty one; a mismatched map raises."""
    import faiss

    if not paths.index.exists():
        if paths.map.exists():
            raise ValueError(
                f"{paths.map} exists without {paths.index}; remove it or restore the index"
            )
        return faiss.IndexFlatIP(EMBED_DIM), []
    index = faiss.read_index(str(paths.index))
    ids = _read_json(paths.map)
    if (
        not isinstance(ids, list)
        or not all(isinstance(v, str) for v in ids)
        or len(ids) != index.ntotal
    ):
        raise ValueError(
            f"{paths.map} is missing or does not match {paths.index} "
            f"(index has {index.ntotal} vectors); legacy pickle maps need a supervised migration"
        )
    return index, ids


def _save_index(paths: BrainPaths, index: Any, ids: list[str]) -> None:
    import faiss

    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".faiss.tmp", dir=paths.root)
    os.close(fd)
    try:
        faiss.write_index(index, tmp)
        os.replace(tmp, paths.index)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".map.tmp", dir=paths.root)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(ids, handle)
    os.replace(tmp, paths.map)


def sync_index(
    paths: BrainPaths, embed: Embedder | None = None, batch_size: int = 64, dry_run: bool = False
) -> dict[str, Any]:
    """Add missing nodes to the vector index and drop entries without a node file."""
    import numpy as np

    paths.ensure()
    index, ids = load_index(paths)
    present = {node_path(paths.nodes, nid) for nid, _ in iter_nodes(paths.nodes)}
    keep_rows: list[int] = []
    kept_ids: list[str] = []
    seen_files: set[Path] = set()
    for row, nid in enumerate(ids):
        file = node_path(paths.nodes, nid)
        if file in present and file not in seen_files:
            keep_rows.append(row)
            kept_ids.append(nid)
            seen_files.add(file)
    missing = [
        (nid, data)
        for nid, data in iter_nodes(paths.nodes)
        if node_path(paths.nodes, nid) not in seen_files
    ]
    report = {
        "indexed_before": len(ids),
        "removed": len(ids) - len(kept_ids),
        "added": len(missing),
        "indexed_after": len(kept_ids) + len(missing),
        "dry_run": dry_run,
    }
    if dry_run or (not missing and len(kept_ids) == len(ids)):
        return report

    if len(kept_ids) != len(ids):  # rebuild from the kept vectors (IndexFlat supports reconstruct)
        import faiss

        vectors = (
            np.stack([index.reconstruct(r) for r in keep_rows])
            if keep_rows
            else np.zeros((0, index.d), dtype=np.float32)
        )
        index = faiss.IndexFlatIP(index.d)
        if len(vectors):
            index.add(vectors.astype(np.float32))
    embed = embed or default_embedder(batch_size)
    new_ids = list(kept_ids)
    for start in range(0, len(missing), batch_size):
        chunk = missing[start : start + batch_size]
        vectors = np.asarray(embed([node_text(data)[:4000] for _, data in chunk]), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(chunk), index.d):
            raise ValueError(
                f"embedder returned shape {vectors.shape}, expected ({len(chunk)}, {index.d})"
            )
        index.add(vectors)
        new_ids.extend(nid for nid, _ in chunk)
    _save_index(paths, index, new_ids)
    return report


# ------------------------------------------------------------------------------------- audit
def audit(paths: BrainPaths) -> dict[str, Any]:
    """Report graph gaps. Read-only."""
    node_ids = dict(iter_nodes(paths.nodes))
    files = {node_path(paths.nodes, nid) for nid in node_ids}
    degree: dict[str, int] = dict.fromkeys(node_ids, 0)
    dangling: list[str] = []
    edge_count = 0
    for path, edge in iter_edges(paths.edges):
        edge_count += 1
        ends = [edge.get("source"), edge.get("target")]
        if not all(isinstance(e, str) and e and node_path(paths.nodes, e) in files for e in ends):
            dangling.append(path.name)
            continue
        for end in ends:
            if end in degree:
                degree[end] += 1
    isolated = sorted(nid for nid, d in degree.items() if d == 0)

    report: dict[str, Any] = {
        "nodes": len(node_ids),
        "edges": edge_count,
        "dangling_edges": len(dangling),
        "dangling_edges_sample": dangling[:SAMPLE],
        "isolated_nodes": len(isolated),
        "isolated_nodes_sample": isolated[:SAMPLE],
    }
    try:
        _, ids = load_index(paths)
        indexed = {node_path(paths.nodes, nid) for nid in ids}
        not_indexed = sorted(nid for nid in node_ids if node_path(paths.nodes, nid) not in indexed)
        stale = [nid for nid in ids if node_path(paths.nodes, nid) not in files]
        report.update(
            {
                "indexed": len(ids),
                "not_indexed": len(not_indexed),
                "not_indexed_sample": not_indexed[:SAMPLE],
                "stale_index_entries": len(stale),
                "duplicate_index_entries": len(ids) - len(set(ids)),
            }
        )
    except (ValueError, ImportError) as exc:
        report["index_error"] = str(exc)
    return report
