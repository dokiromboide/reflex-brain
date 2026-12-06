"""Fill and audit the GraphRAG graph stored under ``<data-dir>/brain``.

Three operations, all idempotent and safe to re-run:

* :func:`ingest_skills` turns every Hermes ``SKILL.md`` into a ``skill`` node, plus
  ``skill_category`` and ``skill_tag`` nodes and the edges between them
  (``IN_CATEGORY``, ``HAS_TAG``, ``RELATED_SKILL``). Skills removed from disk (or disabled in
  the Hermes ``config.yaml``) are pruned. Only nodes/edges this module created are touched:
  they carry ``origin: hermes_skills``.
* :func:`sync_index` makes ``brain_index.faiss`` + ``brain_nodes_map.json`` match the node
  files: missing nodes are embedded and added, entries whose node file is gone (and duplicate
  entries) are dropped. Existing vectors are kept, never re-embedded.
* :func:`audit` reports the gaps without changing anything: dangling edges, isolated nodes,
  nodes missing from the vector index, stale index entries and skills not yet in the graph.

File layout matches the daemon and :class:`~continual_brain.query.brain_querier.BrainQuerier`:
one JSON file per node (``node_path``) and one per edge; writes are ``tmp + os.replace``
inside the same directory so the edge index and node cache notice them.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continual_brain.query.brain_querier import EMBED_DIM, node_path

ORIGIN = "hermes_skills"
SKILL_PREFIX, CATEGORY_PREFIX, TAG_PREFIX = "skill_", "skillcat_", "skilltag_"
BODY_CHARS = 1500
SAMPLE = 20  # ids listed per problem in audit reports

_FM = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)(.*)", re.S)
_HEAD = re.compile(r"^#{1,4}\s+(.+?)\s*$", re.M)
_REF = re.compile(r"[`\"']([A-Za-z0-9][A-Za-z0-9_.:-]{1,80})[`\"']")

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


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value))[:60] or "node"


def edge_file(edges_dir: Path, source: str, relation: str, target: str) -> Path:
    """Same naming as the daemon's ``edge_path``."""
    return edges_dir / f"{safe_name(source)}_{safe_name(relation)}_{safe_name(target)}.json"


def _read_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def write_json_if_changed(path: Path, data: dict) -> bool:
    """Atomic write; skipped when the file already holds ``data`` (keeps directory mtimes stable)."""
    if _read_json(path) == data:
        return False
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return True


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


# ----------------------------------------------------------------------------- hermes skills
@dataclass
class HermesSkill:
    name: str
    path: str
    category: str
    description: str
    tags: list[str]
    related: list[str]
    text: str
    body: str


def parse_frontmatter(raw: str) -> tuple[dict, str]:
    match = _FM.match(raw)
    if not match:
        return {}, raw
    block = match.group(1)
    data: Any = None
    try:
        import yaml

        data = yaml.safe_load(block)
    except Exception:  # missing PyYAML or invalid YAML: tolerant fallback below
        data = None
    if not isinstance(data, dict):
        data = {}
        for line in block.splitlines():  # top-level "key: value" only
            key, _, value = line.partition(":")
            if key and not key.startswith((" ", "\t", "-")) and value.strip():
                data[key.strip()] = value.strip().strip("\"'")
    return data, match.group(2)


def _str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [v for v in re.split(r"[,\s]+", value.strip("[] ")) if v]
    if not isinstance(value, list):
        return []
    return [str(v).strip().strip("\"'") for v in value if str(v).strip()]


def _hermes_meta(fm: dict) -> dict:
    meta = fm.get("metadata")
    hermes = meta.get("hermes") if isinstance(meta, dict) else None
    return hermes if isinstance(hermes, dict) else {}


def load_skill(skills_dir: Path, skill_md: Path) -> HermesSkill | None:
    try:
        raw = skill_md.read_text(encoding="utf-8", errors="replace")[:60000]
    except OSError:
        return None
    fm, body = parse_frontmatter(raw)
    name = str(fm.get("name") or skill_md.parent.name).strip()
    if not name:
        return None
    rel = skill_md.parent.relative_to(skills_dir).as_posix()
    category = rel.split("/")[0] if "/" in rel else ""
    hermes = _hermes_meta(fm)
    tags = sorted({t.lower() for t in _str_list(fm.get("tags")) + _str_list(hermes.get("tags"))})
    related = _str_list(fm.get("related_skills")) + _str_list(hermes.get("related_skills"))
    description = " ".join(str(fm.get("description") or "").split())
    heads = "; ".join(h.strip("#* ").strip() for h in _HEAD.findall(body)[:12])
    snippet = " ".join(_HEAD.sub("", body).split())[:BODY_CHARS]
    parts = [
        name.replace("-", " ").replace("_", " "),
        f"category: {category.replace('-', ' ')}" if category else "",
        description,
        f"tags: {', '.join(tags)}" if tags else "",
        f"topics: {heads}" if heads else "",
        snippet,
    ]
    text = ". ".join(p for p in parts if p)
    return HermesSkill(name, str(skill_md), category, description, tags, related, text, body)


def scan_skills(
    skills_dir: str | os.PathLike, disabled: Iterable[str] = ()
) -> dict[str, HermesSkill]:
    """{name: skill} for every ``SKILL.md`` under ``skills_dir`` (hidden dirs skipped, first name wins)."""
    root = Path(skills_dir).expanduser()
    skip = {d.lower() for d in disabled}
    found: dict[str, HermesSkill] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "node_modules")
        if "SKILL.md" not in filenames:
            continue
        skill = load_skill(root, Path(dirpath) / "SKILL.md")
        if skill and skill.name.lower() not in skip and skill.name not in found:
            found[skill.name] = skill
    return found


def read_disabled(config_path: str | os.PathLike | None) -> list[str]:
    """``skills.disabled`` from the Hermes ``config.yaml`` (empty when missing/unreadable)."""
    if not config_path:
        return []
    try:
        import yaml

        cfg = yaml.safe_load(Path(config_path).expanduser().read_text(encoding="utf-8"))
        disabled = ((cfg or {}).get("skills") or {}).get("disabled") or []
        return sorted(str(x) for x in disabled)
    except Exception:
        return []


def skill_node_id(name: str) -> str:
    return SKILL_PREFIX + name


def _body_refs(skill: HermesSkill, known: dict[str, str]) -> set[str]:
    """Other skills named in quotes/backticks in the body (case-insensitive exact name match)."""
    refs = set()
    for token in _REF.findall(skill.body):
        name = known.get(token.lower())
        if name and name != skill.name:
            refs.add(name)
    return refs


def build_skill_graph(skills: dict[str, HermesSkill]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Desired nodes {id: data} and edges {(source, relation, target) key: data} for ``skills``."""
    nodes: dict[str, dict] = {}
    edges: dict[str, dict] = {}
    known = {name.lower(): name for name in skills}

    def add_edge(source: str, relation: str, target: str, weight: float = 1.0) -> None:
        edges[f"{source}\x00{relation}\x00{target}"] = {
            "source": source,
            "relation": relation,
            "target": target,
            "weight": weight,
            "origin": ORIGIN,
        }

    for name in sorted(skills):
        skill = skills[name]
        sid = skill_node_id(name)
        nodes[sid] = {
            "id": sid,
            "type": "skill",
            "label": name,
            "content": skill.text,
            "origin": ORIGIN,
            "properties": {
                "name": name,
                "description": skill.description,
                "category": skill.category,
                "tags": skill.tags,
                "path": skill.path,
            },
        }
        if skill.category:
            cid = CATEGORY_PREFIX + skill.category
            nodes.setdefault(
                cid,
                {
                    "id": cid,
                    "type": "skill_category",
                    "label": skill.category,
                    "content": f"Hermes skill category: {skill.category}",
                    "origin": ORIGIN,
                },
            )
            add_edge(sid, "IN_CATEGORY", cid)
        for tag in skill.tags:
            tid = TAG_PREFIX + tag
            nodes.setdefault(
                tid,
                {
                    "id": tid,
                    "type": "skill_tag",
                    "label": tag,
                    "content": f"Hermes skill tag: {tag}",
                    "origin": ORIGIN,
                },
            )
            add_edge(sid, "HAS_TAG", tid)
        declared = {known[r.lower()] for r in skill.related if r.lower() in known} - {name}
        for other in sorted(declared):
            add_edge(sid, "RELATED_SKILL", skill_node_id(other))
        for other in sorted(_body_refs(skill, known) - declared):
            add_edge(sid, "RELATED_SKILL", skill_node_id(other), weight=0.5)
    return nodes, edges


def ingest_skills(
    paths: BrainPaths, skills_dir: str | os.PathLike, disabled: Iterable[str] = ()
) -> dict[str, Any]:
    """Write the skill subgraph and prune what this module wrote before but no longer applies."""
    paths.ensure()
    skills = scan_skills(skills_dir, disabled)
    nodes, edges = build_skill_graph(skills)
    report = {
        "skills": len(skills),
        "nodes_written": 0,
        "edges_written": 0,
        "nodes_removed": 0,
        "edges_removed": 0,
        "unchanged": 0,
    }

    wanted_node_files = {node_path(paths.nodes, nid) for nid in nodes}
    for nid, data in nodes.items():
        if write_json_if_changed(node_path(paths.nodes, nid), data):
            report["nodes_written"] += 1
        else:
            report["unchanged"] += 1
    wanted_edge_files = set()
    for data in edges.values():
        path = edge_file(paths.edges, data["source"], data["relation"], data["target"])
        wanted_edge_files.add(path)
        if write_json_if_changed(path, data):
            report["edges_written"] += 1
        else:
            report["unchanged"] += 1

    # Prune only our own files (origin marker), never daemon/curated content.
    for path, data in iter_edges(paths.edges):
        if data.get("origin") == ORIGIN and path not in wanted_edge_files:
            path.unlink(missing_ok=True)
            report["edges_removed"] += 1
    for prefix in (SKILL_PREFIX, CATEGORY_PREFIX, TAG_PREFIX):
        for path in paths.nodes.glob(f"{prefix}*.json"):
            data = _read_json(path)
            if (
                isinstance(data, dict)
                and data.get("origin") == ORIGIN
                and path not in wanted_node_files
            ):
                path.unlink(missing_ok=True)
                report["nodes_removed"] += 1
    return report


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
def audit(
    paths: BrainPaths, skills_dir: str | os.PathLike | None = None, disabled: Iterable[str] = ()
) -> dict[str, Any]:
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
    if skills_dir:
        skills = scan_skills(skills_dir, disabled)
        missing = sorted(n for n in skills if node_path(paths.nodes, skill_node_id(n)) not in files)
        report.update(
            {
                "skills_on_disk": len(skills),
                "skills_missing": len(missing),
                "skills_missing_sample": missing[:SAMPLE],
            }
        )
    return report
