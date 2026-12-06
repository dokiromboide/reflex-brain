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


def meta_path(index_path: str | os.PathLike) -> Path:
    """Sidecar recording which embedding model built the index (``brain_index.meta.json``)."""
    return Path(index_path).with_suffix(".meta.json")


def index_model(index_path: str | os.PathLike) -> str | None:
    data = _read_json(meta_path(index_path))
    return data.get("embed_model") if isinstance(data, dict) else None


def index_model_problem(index_path: str | os.PathLike, ntotal: int) -> str | None:
    """Why the saved vectors may not match the model in use, or None when they do.

    Vectors from different models must never share an index (same 384 dims, so nothing fails
    loudly: search just returns noise). An index without a sidecar predates model tracking.
    """
    from continual_brain.query.brain_querier import embed_model_id

    if ntotal == 0:
        return None
    built_with, current = index_model(index_path), embed_model_id()
    if built_with is None:
        return (f"{index_path} has {ntotal} vectors from an unrecorded embedding model (index built before "
                f"model tracking); current model is {current!r}. Run `reflex-brain graph sync-index --rebuild`.")
    if built_with != current:
        return (f"{index_path} was built with {built_with!r} but the current model is {current!r}. "
                "Run `reflex-brain graph sync-index --rebuild`, or set REFLEX_EMBED_MODEL back.")
    return None


def _save_index(
    paths: BrainPaths, index: Any, ids: list[str], index_path: Path | None = None, map_path: Path | None = None
) -> None:
    import faiss

    index_path, map_path = Path(index_path or paths.index), Path(map_path or paths.map)
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".faiss.tmp", dir=index_path.parent)
    os.close(fd)
    try:
        faiss.write_index(index, tmp)
        os.replace(tmp, index_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".map.tmp", dir=map_path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(ids, handle)
    os.replace(tmp, map_path)
    from continual_brain.query.brain_querier import embed_model_id

    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".meta.tmp", dir=index_path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"embed_model": embed_model_id(), "dim": int(index.d)}, handle)
    os.replace(tmp, meta_path(index_path))


def index_lock(index_path: str | os.PathLike, timeout: float = 120.0) -> Any:
    """Inter-process lock for the graph vector index (daemon, MCP server and CLI share it)."""
    from filelock import FileLock

    return FileLock(str(index_path) + ".lock", timeout=timeout)


def _merge_from_disk(holder: Any, index_path: Path, map_path: Path) -> bool:
    """Make ``holder`` a superset of the saved index (caller holds the lock). True if it changed."""
    import faiss

    disk_ids = _read_json(map_path) if index_path.exists() else None
    mine = list(holder.id_map)
    if not (isinstance(disk_ids, list) and set(disk_ids) - set(mine)):
        return False
    disk_index = faiss.read_index(str(index_path))
    if disk_index.ntotal != len(disk_ids):
        raise ValueError(f"{map_path} does not match {index_path}; run `reflex-brain graph sync-index`")
    known = set(disk_ids)
    for row, nid in enumerate(mine):
        if nid not in known:
            disk_index.add(holder.index.reconstruct(row).reshape(1, -1))
            disk_ids.append(nid)
            known.add(nid)
    holder.index, holder.id_map = disk_index, disk_ids
    return True


def merge_and_save(holder: Any, paths: BrainPaths, index_path: Path | None = None,
                   map_path: Path | None = None) -> None:
    """Save ``holder.index``/``holder.id_map`` without losing vectors another process saved meanwhile.

    Under the index lock: if the files on disk hold ids this process does not have, the disk index
    becomes the base and this process's extra vectors are appended to it (``IndexFlat`` reconstruct).
    ``holder`` is updated in place so later searches see the merged index. Caller holds no lock.
    """
    index_path, map_path = Path(index_path or paths.index), Path(map_path or paths.map)
    with index_lock(index_path):
        _merge_from_disk(holder, index_path, map_path)
        _save_index(paths, holder.index, list(holder.id_map), index_path, map_path)


def sync_index(
    paths: BrainPaths, embed: Embedder | None = None, batch_size: int = 64, dry_run: bool = False,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Add missing nodes to the vector index and drop entries without a node file.

    ``rebuild=True`` discards every stored vector and re-embeds all nodes with the current model
    (required after changing ``REFLEX_EMBED_MODEL``; refused otherwise to avoid mixing models).
    """
    paths.ensure()
    with index_lock(paths.index):
        return _sync_index_locked(paths, embed, batch_size, dry_run, rebuild)


def _sync_index_locked(
    paths: BrainPaths, embed: Embedder | None, batch_size: int, dry_run: bool, rebuild: bool = False
) -> dict[str, Any]:
    import faiss
    import numpy as np

    from continual_brain.query.brain_querier import embed_model_id

    if rebuild:
        index, ids = faiss.IndexFlatIP(EMBED_DIM), list[str]()
        ids_on_disk = _read_json(paths.map)  # count only: a broken map must not block a rebuild
        previous = len(ids_on_disk) if isinstance(ids_on_disk, list) else 0
    else:
        index, ids = load_index(paths)
        problem = index_model_problem(paths.index, index.ntotal)
        if problem and not dry_run:
            raise ValueError(problem)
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
        "model": embed_model_id(),
        "rebuild": rebuild,
        "indexed_before": previous if rebuild else len(ids),
        "removed": len(ids) - len(kept_ids),
        "added": len(missing),
        "indexed_after": len(kept_ids) + len(missing),
        "dry_run": dry_run,
    }
    if not rebuild:
        report["model_problem"] = index_model_problem(paths.index, index.ntotal)
    if dry_run or (not rebuild and not missing and len(kept_ids) == len(ids)):
        return report

    if len(kept_ids) != len(ids):  # rebuild from the kept vectors (IndexFlat supports reconstruct)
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
        report["index_model"] = index_model(paths.index)
        report["model_problem"] = index_model_problem(paths.index, len(ids))
    except (ValueError, ImportError) as exc:
        report["index_error"] = str(exc)
    return report
