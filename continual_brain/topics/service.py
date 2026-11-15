"""MCP-facing topic operations: reflex_topic / reflex_topics and cluster-on-write.

Everything here is optional: without ``brain/clusters.json`` the tools answer with a clear
"not built" message and writes behave exactly as before.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from pathlib import Path

from continual_brain.topics.index import TIER_NAMES, TopicIndex, default_path
from continual_brain.topics.text import norm

logger = logging.getLogger(__name__)

SOURCES = ("graph", "lessons", "memories", "conversations", "entities")
DEFAULT_INCLUDE = ("graph", "lessons", "memories")
TIER_FOR = {"graph": "c", "conversations": "t", "entities": "e"}
NOT_BUILT = ("Topic index not built for this data dir. Build it with: "
             "reflex-brain topics build --data-dir <REFLEX_DATA_DIR> (reflex_query still works).")

_indexes: dict[str, TopicIndex] = {}
_lock = threading.Lock()
_extra_cache: dict = {}
_lazy_items: dict = {}


def get_index(data_dir: Path) -> TopicIndex:
    path = default_path(data_dir)
    key = str(path)
    with _lock:
        if key not in _indexes:
            _indexes[key] = TopicIndex(path)
        return _indexes[key]


def _env_limit(name):
    try:
        return max(int(os.getenv(name, "0") or 0), 0)
    except ValueError:
        return 0


def _clip(text, limit):
    text = str(text or "")
    return text if not limit or len(text) <= limit else text[:max(limit - 1, 0)] + "…"


# ------------------------------------------------------------------------------ embeddings
def _embed_one(text: str):
    from continual_brain.query.brain_querier import get_embedder
    return get_embedder().encode(text, normalize_embeddings=True)


async def embed_text(text: str, required: bool = False):
    try:
        return await asyncio.to_thread(_embed_one, text)
    except Exception as exc:  # model missing offline: resolution falls back to labels/keywords
        if required:
            raise
        logger.warning("Topic embedding unavailable (%s); using labels/keywords only", exc)
        return None


async def assign_cluster(index: TopicIndex, text: str) -> tuple[str | None, float]:
    """Nearest topic centroid for new content (reflex_remember / new lessons)."""
    if os.getenv("REFLEX_TOPIC_ASSIGN_ON_WRITE", "1") != "1" or not index.available:
        return None, 0.0
    vec = await embed_text(text)
    if vec is None:
        return None, 0.0
    return index.nearest(vec)


# ------------------------------------------------------------------------- new graph nodes
def unseen_graph_nodes(index: TopicIndex, querier) -> dict:
    """Graph nodes added to FAISS after the last build: nearest centroid, computed once per change."""
    if querier is None or not index.available:
        return {}
    try:
        faiss_mgr = querier.brain_faiss
        id_map = faiss_mgr.id_map
    except AttributeError:
        return {}
    key = (id(index.data), len(id_map))
    if _extra_cache.get("key") == key:
        return _extra_cache["rows"]
    from continual_brain.query.brain_querier import load_json, node_path
    from continual_brain.topics.build import classify_tier

    rows = {}
    nodes_dir = Path(querier.brain_querier.nodes_dir)
    for pos, node_id in enumerate(id_map):
        if node_id in index.node_map:
            continue
        data = load_json(node_path(nodes_dir, node_id)) or {}
        tier = classify_tier(node_id, data) if data else "noise"
        if tier == "noise":
            rows[node_id] = ["ruido", "n", str(data.get("type", "unknown")), 0.0]
            continue
        try:
            vec = faiss_mgr.index.reconstruct(pos)
        except Exception:
            continue
        cid, sim = index.nearest(vec)
        if cid:
            rows[node_id] = [cid, {"curated": "c", "transcript": "t", "entity": "e"}[tier],
                             str(data.get("type", "unknown")), round(sim, 3)]
    _extra_cache.update(key=key, rows=rows)
    return rows


# --------------------------------------------------------------------------------- listing
def topics_payload(index: TopicIndex, include_conversations: bool = False) -> dict:
    if not index.available:
        return {"available": False, "message": NOT_BUILT, "topics": []}
    data = index.data
    return {"available": True, "built_at": data.get("built_at"), "method": data.get("method", {}).get("name"),
            "topics": index.topics(include_conversations),
            "hint": "Pass a topic label, id (p01/c012/f_errores) or free text to reflex_topic."}


def status_summary(index: TopicIndex) -> dict:
    try:
        if not index.available:
            return {"available": False}
        d = index.data
        kinds = {}
        for c in d.get("clusters", {}).values():
            kinds[c.get("kind")] = kinds.get(c.get("kind"), 0) + 1
        return {"available": True, "built_at": d.get("built_at"), "clusters": kinds,
                "nodes": len(d.get("nodes", {})), "lessons": len(d.get("lessons", {}))}
    except Exception as exc:  # status must never fail
        return {"available": False, "error": str(exc)}


# ----------------------------------------------------------------------------- the topic
async def topic_payload(args: dict, index: TopicIndex, store, querier=None) -> dict:
    if not index.available:
        raise ValueError(NOT_BUILT)
    topic = args["topic"]
    include = list(dict.fromkeys(args.get("include") or DEFAULT_INCLUDE))
    detail = args.get("detail", "compact")
    page_size = int(args.get("page_size", 50))
    page = int(args.get("page", 1))
    offset = int(args["offset"]) if args.get("offset") is not None else (page - 1) * page_size
    include_untrusted = bool(args.get("include_untrusted", False))

    vec = await embed_text(topic)
    resolution = index.resolve(topic, vec)
    if args.get("clusters"):
        wanted = [c for c in args["clusters"] if c in index.clusters]
        resolution = {"clusters": [leaf for c in wanted for leaf in index.leaves(c)], "facets": [], "nodes": {},
                      "matches": [{"id": c, "label": index.clusters[c]["path"], "how": "explicit"} for c in wanted]}
    clusters = set(resolution["clusters"])
    extra = await asyncio.to_thread(unseen_graph_nodes, index, querier) if querier is not None else {}

    tiers = tuple(TIER_FOR[s] for s in include if s in TIER_FOR) + (("n",) if "ruido" in clusters else ())
    graph_rows = index.graph_members(resolution, tiers=("c", "t", "e", "n"), extra_nodes=extra)
    available = {}
    for row in graph_rows:
        available[TIER_NAMES[row[2]]] = available.get(TIER_NAMES[row[2]], 0) + 1
    graph_rows = [r for r in graph_rows if r[2] in tiers]
    graph_ids = {r[0] for r in graph_rows}

    # Lessons: sidecar map, then DB cluster_id, then lazy nearest-centroid for unseen ones.
    lessons, memories = [], []
    facet_types = set()
    for fid in resolution.get("facets", []):
        facet_types |= set(index.facets.get(fid, {}).get("types", []))
    all_lessons = await store.list_lessons(limit=1_000_000)
    lesson_rows, merged = [], {}
    for lesson in all_lessons:
        status = getattr(lesson.status, "value", lesson.status)
        if status != "accepted" and not include_untrusted:
            continue
        node = index.lesson_nodes.get(lesson.id)
        if node and node in graph_ids:
            merged.setdefault(node, []).append(lesson.id)
            continue
        cid = index.lesson_map.get(lesson.id) or (lesson.cluster_id if lesson.cluster_id in index.clusters else None)
        if cid is None:
            cid = await _lazy_cluster(index, "lesson", lesson.id, f"{lesson.title}\n{lesson.content}")
        if node and facet_types:
            row = index.node_map.get(node) or extra.get(node)
            in_facet = bool(row) and row[2] in facet_types
            ok = in_facet and (not clusters or cid in clusters)
        elif facet_types and not clusters:
            ok = False
        else:
            ok = cid in clusters
        if ok:
            lesson_rows.append((lesson, cid))
    available["lessons"] = len(lesson_rows) + sum(len(v) for v in merged.values())
    if "lessons" in include:
        lessons = lesson_rows

    all_memories = await store.list_memories(limit=1_000_000)
    mem_rows = []
    for memory in all_memories:
        if memory.context.get("trust_level") == "untrusted" and not include_untrusted:
            continue
        cid = (memory.cluster_id if memory.cluster_id in index.clusters else None) or index.memory_map.get(memory.id)
        if cid is None:
            cid = await _lazy_cluster(index, "memory", memory.id, memory.content)
        if cid in clusters:
            mem_rows.append((memory, cid))
    available["memories"] = len(mem_rows)
    if "memories" in include:
        memories = mem_rows

    # Unified, de-duplicated, ordered item list (memories, curated graph, lessons, transcripts, entities).
    items = []
    for memory, cid in sorted(memories, key=lambda mc: -mc[0].importance):
        items.append(("memory", memory.id, "memory", cid, memory))
    for row in graph_rows:
        if row[2] == "c":
            items.append(("graph", row[0], row[3], row[1], row))
    for lesson, cid in lessons:
        items.append(("lesson", lesson.id, "lesson", cid, lesson))
    for row in graph_rows:
        if row[2] != "c":
            items.append(({"t": "conversation", "e": "entity"}.get(row[2], "noise"), row[0], row[3], row[1], row))

    # De-duplicate identical bodies (same text stored as node and lesson, re-imported copies, ...).
    nodes_dir = _nodes_dir(querier, index)
    cache: dict = {}
    unique, seen_text, duplicates = [], {}, 0
    for item in items:
        title, content = await asyncio.to_thread(_title_content, item, nodes_dir, cache)
        key = norm(f"{title} {content}")[:500]
        if key and key in seen_text:
            duplicates += 1
            first = seen_text[key]
            if item[0] == "lesson":
                merged.setdefault(first[1], []).append(item[1])
            continue
        if key:
            seen_text[key] = item
        unique.append(item)
    items = unique

    total = len(items)
    page_items = items[offset:offset + page_size]
    rendered = [_render(*item, index, cache, merged, detail) for item in page_items]

    breakdown = {}
    for _, _, _, cid, _ in items:
        breakdown[cid] = breakdown.get(cid, 0) + 1
    payload = {
        "topic": topic, "detail": detail, "included": include,
        "resolved": {"clusters": [{**index.cluster_info(c), "items": breakdown.get(c, 0)} for c in resolution["clusters"]],
                     "facets": [{"id": f, "label": index.facets[f]["label"]} for f in resolution.get("facets", [])],
                     "individual_nodes": len(resolution.get("nodes") or {}),
                     "matches": resolution.get("matches", [])[:20]},
        "total": total, "available": available, "duplicates_removed": duplicates,
        "lessons_merged_into_nodes": sum(len(v) for v in merged.values()),
        "page": page if args.get("offset") is None else None, "page_size": page_size, "offset": offset,
        "pages": max(1, -(-total // page_size)),
        "next_page": (page + 1) if args.get("offset") is None and offset + page_size < total else None,
        "items": rendered,
    }
    if args.get("offset") is not None and offset + page_size < total:
        payload["next_offset"] = offset + page_size
    if not resolution["clusters"] and not resolution.get("facets"):
        payload["hint"] = "No topic matched. Call reflex_topics to see topic names, or use reflex_query."
    hidden = {k: v for k, v in available.items() if k not in include and v}
    if hidden:
        payload["not_included"] = hidden
    return payload if detail == "full" else _cap_compact(payload, offset)


async def _lazy_cluster(index: TopicIndex, kind: str, item_id: str, text: str):
    key = (kind, item_id, id(index.data))
    if key in _lazy_items:
        return _lazy_items[key]
    cid, _ = await assign_cluster(index, text)
    _lazy_items[key] = cid
    return cid


def _nodes_dir(querier, index: TopicIndex) -> Path:
    if querier is not None:
        try:
            return Path(querier.brain_querier.nodes_dir)
        except AttributeError:
            pass
    return index.path.parent / "nodes"


def _title_content(item, nodes_dir, cache) -> tuple[str, str]:
    source, item_id, _, _, obj = item
    if source in ("graph", "conversation", "entity", "noise"):
        if item_id not in cache:
            from continual_brain.query.brain_querier import load_json, node_path
            cache[item_id] = load_json(node_path(nodes_dir, item_id)) or {}
        from continual_brain.topics.build import node_text
        data = cache[item_id]
        return str(data.get("label") or item_id), node_text(data)
    if source == "lesson":
        return obj.title, obj.content
    return "", obj.content


def _render(source, item_id, itype, cid, obj, index, cache, merged, detail) -> dict:
    full = detail == "full"
    entry = {"id": item_id, "source": source, "type": itype, "cluster": index.clusters.get(cid, {}).get("path", cid)}
    title, content = _title_content((source, item_id, itype, cid, obj), None, cache)
    entry["title"] = title or _clip(content, 80)
    if source == "conversation":
        props = cache.get(item_id, {}).get("properties") or {}
        entry["session"] = props.get("session") or props.get("session_id")
        entry["role"] = props.get("role")
    if source == "memory":
        entry["importance"], entry["tags"] = obj.importance, obj.tags
    if item_id in merged:
        entry["also_stored_as"] = merged[item_id]
    entry["content"] = content if full else _clip(content, min(_env_limit("REFLEX_MAX_RESULT_CHARS") or 300, 300))
    return entry


def _cap_compact(payload: dict, offset: int) -> dict:
    """compact mode honours REFLEX_MAX_RESPONSE_CHARS without losing items: snippets go first, then
    titles shrink, and only then the page is cut short (with next_offset to continue exactly there)."""
    cap = _env_limit("REFLEX_MAX_RESPONSE_CHARS")

    def size():
        return len(json.dumps(payload, ensure_ascii=False))

    if not cap or size() <= cap:
        return payload
    payload["resolved"]["matches"] = payload["resolved"]["matches"][:5]
    for entry in payload["items"]:
        entry.pop("content", None)
    payload["snippets_omitted"] = True
    if size() <= cap:
        return payload
    for entry in payload["items"]:
        entry["title"] = _clip(entry.get("title"), 60)
        entry.pop("duplicate_of_previous", None)
    if size() > cap:
        payload.update(truncated=True, next_page=None, next_offset=offset + len(payload["items"]),
                       hint="Page cut by the server size cap: continue with offset=next_offset (or use detail=full).")
    while size() > cap and len(payload["items"]) > 1:
        payload["items"].pop()
        payload["next_offset"] = offset + len(payload["items"])
    return payload
