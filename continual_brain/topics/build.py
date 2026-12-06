"""Build the topic-cluster sidecar (``brain/clusters.json``) for every memory item.

Method (chosen by measured quality, see docs/topics in the team notes):

1. Tiers. Graph nodes are split into *curated* facts (concept, principle, process, character, system,
   error_lesson, knowledge, clean preferences, ...), *transcripts* (conversation_node, message,
   tool_call), *entities* (spaCy NER, ``entity_*``) and *noise* (auto-extracted ``pref_`` fragments).
2. Topic graph over curated nodes: k-NN cosine graph of the existing FAISS vectors plus the explicit
   typed edges between curated nodes. Louvain (networkx) gives the *parent* topics; Louvain again on
   each parent's induced subgraph gives the *child* clusters (hierarchy by construction).
3. Lessons inherit the cluster of the graph node they were curated from (``graphrag_node:<id>``
   evidence); other lessons and memories go to the nearest child centroid.
4. Transcripts: weighted vote of their k nearest curated neighbours (min cosine ``transcript_tau``);
   the rest are grouped into conversation-only clusters (spherical k-means); tool output -> ruido.
5. Entities: label propagation over MENTIONS edges from the transcripts that mention them.
6. Labels: TF-IDF keywords; optionally Gemini (short Spanish label + aliases), preserving the
   previous label when the old cluster maps cleanly onto the new one.

Nothing in ``brain/nodes`` is rewritten. The output is written atomically.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import os
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from continual_brain.topics.labels import GeminiLabeler, keyword_label, keywords
from continual_brain.topics.text import norm

logger = logging.getLogger(__name__)

SIDECAR_VERSION = 1
TRANSCRIPT_TYPES = {"conversation_node", "message", "tool_call"}
NOISE_ID, CONV_PARENT_ID = "ruido", "conversaciones"
TIER_CODES = {"curated": "c", "transcript": "t", "entity": "e", "noise": "n"}

# Type facets: topics defined by node type rather than by content ("todos los errores").
FACETS = {
    "f_errores": {"label": "Errores guardados", "types": ["error_lesson", "bug", "failure_mode", "issue"],
                  "aliases": ["errores", "error", "bugs", "bug", "fallos", "fallo", "lecciones de error",
                              "errores guardados", "problemas", "error_lesson"]},
    "f_preferencias": {"label": "Preferencias del usuario", "types": ["preference"],
                       "aliases": ["preferencias", "preferencia", "gustos", "estilo del usuario",
                                   "preferencias del usuario"]},
    "f_personajes": {"label": "Personajes", "types": ["character", "character_group"],
                     "aliases": ["personajes", "personaje", "characters"]},
    "f_principios": {"label": "Principios y reglas", "types": ["principle", "rule", "technical_rule",
                                                                "operational_constraint"],
                     "aliases": ["principios", "reglas", "normas", "principles"]},
    "f_procesos": {"label": "Procesos", "types": ["process", "procedure", "method"],
                   "aliases": ["procesos", "procedimientos", "flujos", "proceso"]},
}

DEFAULTS = {
    "knn": 8, "edge_weight": 1.0, "parent_resolution": 0.8, "child_resolution": 1.0, "seeds": 5,
    "min_child": 3, "single_child_max": 10, "transcript_knn": 10, "transcript_tau": 0.45,
    "conv_cluster_size": 300, "entity_min_votes": 2, "entity_min_share": 0.5,
}


def _embed_model_id() -> str:
    from continual_brain.query.brain_querier import embed_model_id
    return embed_model_id()


def _np():
    import numpy as np
    return np


def _node_file(nodes_dir: Path, node_id: str) -> Path:
    from continual_brain.query.brain_querier import node_path
    return node_path(nodes_dir, node_id)


def node_text(data: dict) -> str:
    content = data.get("content")
    if not content:
        content = (data.get("properties") or {}).get("content") or data.get("text") or ""
    return str(content)


def classify_tier(node_id: str, data: dict) -> str:
    ntype = str(data.get("type") or "unknown")
    if ntype.startswith("entity"):
        return "entity"
    if ntype in TRANSCRIPT_TYPES:
        return "transcript"
    props = data.get("properties") or {}
    if ntype == "preference" and str(node_id).startswith("pref_") and "key" in props and "value" in props:
        return "noise"  # auto-extracted key/value fragments, not real preferences
    return "curated"


def is_tool_noise(text: str) -> bool:
    from continual_brain.query.brain_querier import TOOL_OUTPUT_INDICATORS
    low = text.lower()
    return len(text.strip()) < 40 or any(ind.lower() in low for ind in TOOL_OUTPUT_INDICATORS)


# ----------------------------------------------------------------------------------- loading
def load_inputs(data_dir: Path, log=print) -> dict:
    np = _np()
    import faiss

    brain = data_dir / "brain"
    index = faiss.read_index(str(brain / "brain_index.faiss"))
    ids = json.loads((brain / "brain_nodes_map.json").read_text(encoding="utf-8"))
    vectors = index.reconstruct_n(0, index.ntotal).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-9)
    log(f"vectors: {len(ids)}")
    nodes, nodes_dir = {}, brain / "nodes"
    for node_id in ids:
        try:
            data = json.loads(_node_file(nodes_dir, node_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"id": node_id, "type": "unknown", "label": node_id}
        nodes[node_id] = {
            "type": str(data.get("type") or "unknown"), "label": str(data.get("label") or node_id),
            "legacy_id": data.get("legacy_id"), "text": node_text(data)[:4000],
            "community": data.get("community"), "tier": classify_tier(node_id, data)}
    log(f"nodes loaded: {len(nodes)}")
    from continual_brain.query.edge_index import EdgeIndex
    edge_index = EdgeIndex(brain / "edges")
    edge_index.ensure_fresh()
    edges = [(r[2], r[3], r[4]) for r in edge_index._files.values() if r and len(r) >= 6 and r[5]]
    log(f"edges: {len(edges)}")
    lessons, memories = [], []
    db = data_dir / "continual.db"
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            lessons = [dict(zip(("id", "title", "content", "evidence", "cluster_id", "status"), row)) for row in
                       con.execute("select id, title, content, evidence, cluster_id, status from lessons")]
            memories = [dict(zip(("id", "content", "cluster_id", "context"), row)) for row in
                        con.execute("select id, content, cluster_id, context from memories")]
        finally:
            con.close()
    old_labels = {}
    try:
        old_labels = json.loads((brain / "cluster_labels.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {"ids": ids, "vectors": vectors, "nodes": nodes, "edges": edges, "lessons": lessons,
            "memories": memories, "old_labels": old_labels}


def lesson_source_node(lesson: dict, nodes: dict, by_legacy: dict) -> str | None:
    try:
        evidence = json.loads(lesson.get("evidence") or "[]")
    except ValueError:
        return None
    for item in evidence if isinstance(evidence, list) else []:
        source = str((item or {}).get("source", ""))
        if source.startswith("graphrag_node:"):
            key = source.split(":", 1)[1]
            return by_legacy.get(key) or (key if key in nodes else None)
    return None


# -------------------------------------------------------------------------------- clustering
def knn_graph(vectors, k: int, extra_edges=(), extra_weight: float = 1.0):
    import faiss
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(len(vectors)))
    if len(vectors) < 2:
        return graph
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    sims, neigh = index.search(vectors, min(k + 1, len(vectors)))
    for i in range(len(vectors)):
        for sim, j in zip(sims[i], neigh[i]):
            j = int(j)
            if j < 0 or j == i or sim <= 0:
                continue
            w = float(sim)
            if graph.has_edge(i, j):
                graph[i][j]["weight"] = max(graph[i][j]["weight"], w)
            else:
                graph.add_edge(i, j, weight=w)
    for i, j in extra_edges:
        if i != j:
            if graph.has_edge(i, j):
                graph[i][j]["weight"] += extra_weight
            else:
                graph.add_edge(i, j, weight=extra_weight)
    return graph


def best_louvain(graph, resolution: float, seeds: int):
    """Louvain over several seeds; keep the partition with the highest modularity."""
    import networkx as nx

    best, best_q = None, -1.0
    for seed in range(max(seeds, 1)):
        comms = nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
        q = nx.community.modularity(graph, comms, weight="weight")
        if q > best_q:
            best, best_q = comms, q
    ordered = sorted((sorted(c) for c in best), key=lambda c: (-len(c), c[0]))
    return ordered, best_q


def spherical_kmeans(vectors, k: int, seed: int = 0, iters: int = 50):
    np = _np()
    n = len(vectors)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centers = [vectors[rng.integers(n)]]
    for _ in range(1, k):
        dist = np.clip(1 - np.max(np.stack(centers) @ vectors.T, axis=0), 0, None) ** 2
        total = dist.sum()
        centers.append(vectors[rng.choice(n, p=dist / total)] if total > 0 else vectors[rng.integers(n)])
    centers = np.stack(centers)
    assign = np.zeros(n, dtype=int)
    for _ in range(iters):
        assign = np.argmax(vectors @ centers.T, axis=1)
        new = np.stack([vectors[assign == j].sum(0) if (assign == j).any() else centers[j] for j in range(k)])
        new /= np.linalg.norm(new, axis=1, keepdims=True).clip(1e-9)
        if np.allclose(new, centers):
            break
        centers = new
    return assign, centers


def silhouette_cosine(vectors, labels, max_points: int = 3000, seed: int = 0) -> float:
    np = _np()
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return 0.0
    idx = np.arange(len(vectors))
    if len(idx) > max_points:
        idx = np.random.default_rng(seed).choice(idx, max_points, replace=False)
    v, lab = vectors[idx], labels[idx]
    dist = 1 - v @ v.T
    uniq = np.unique(lab)
    masks = {u: lab == u for u in uniq}
    scores = []
    for i in range(len(v)):
        own = masks[lab[i]].copy()
        own[i] = False
        if not own.any():
            scores.append(0.0)
            continue
        a = dist[i, own].mean()
        b = min(dist[i, masks[u]].mean() for u in uniq if u != lab[i])
        scores.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(scores))


def _cap(label: str) -> str:
    label = " ".join(str(label).split())
    return label[:1].upper() + label[1:]


def centroid(vectors):
    np = _np()
    c = vectors.mean(0)
    return c / max(float(np.linalg.norm(c)), 1e-9)


# ------------------------------------------------------------------------------------- build
def build_clusters(inputs: dict, params: dict | None = None, labeler: GeminiLabeler | None = None,
                   embed=None, log=print) -> dict:
    """Return the sidecar dict. ``embed(texts) -> normalized vectors`` is needed for lessons that
    are not linked to a graph node and for memories."""
    np = _np()
    import networkx as nx

    p = {**DEFAULTS, **(params or {})}
    ids, vectors, nodes = inputs["ids"], inputs["vectors"], inputs["nodes"]
    pos = {node_id: i for i, node_id in enumerate(ids)}
    t0 = time.perf_counter()

    curated = [nid for nid in ids if nodes[nid]["tier"] == "curated"]
    cpos = {nid: i for i, nid in enumerate(curated)}
    cvec = vectors[[pos[n] for n in curated]]
    explicit = [(cpos[s], cpos[t]) for s, t, _ in inputs["edges"] if s in cpos and t in cpos]
    graph = knn_graph(cvec, p["knn"], explicit, p["edge_weight"])
    parents, q_parent = best_louvain(graph, p["parent_resolution"], p["seeds"])
    log(f"curated={len(curated)} explicit_edges={len(explicit)} parents={len(parents)} Q={q_parent:.3f}")

    # Children: Louvain on each parent's induced subgraph; tiny groups merge into the closest sibling.
    child_of = np.full(len(curated), -1)
    child_parent, child_members = [], []
    for pi, members in enumerate(parents):
        groups = [members]
        if len(members) > p["single_child_max"]:
            sub = graph.subgraph(members).copy()
            comms, _ = best_louvain(sub, p["child_resolution"], p["seeds"])
            big = [c for c in comms if len(c) >= p["min_child"]]
            small = [i for c in comms if len(c) < p["min_child"] for i in c]
            if not big:
                big, small = [members], []
            cents = np.stack([centroid(cvec[c]) for c in big])
            for i in small:
                big[int(np.argmax(cents @ cvec[i]))].append(i)
            groups = big
        for g in groups:
            child_of[g] = len(child_members)
            child_parent.append(pi)
            child_members.append(sorted(g))
    flat_comms = [set(m) for m in child_members]
    q_child = nx.community.modularity(graph, flat_comms, weight="weight")
    sil_parent = silhouette_cosine(cvec, np.array([next(i for i, m in enumerate(parents) if j in set(m))
                                                   for j in range(len(curated))]))
    sil_child = silhouette_cosine(cvec, child_of)
    log(f"children={len(child_members)} Q={q_child:.3f} silhouette parent={sil_parent:.3f} child={sil_child:.3f}")

    # Ids: parents p01.., children c001..
    parent_ids = [f"p{i + 1:02d}" for i in range(len(parents))]
    child_ids = [f"c{i + 1:03d}" for i in range(len(child_members))]
    child_cent = np.stack([centroid(cvec[m]) for m in child_members])

    assign = {}  # node_id -> (cluster_id, score)
    for j, nid in enumerate(curated):
        ci = child_of[j]
        assign[nid] = (child_ids[ci], float(child_cent[ci] @ cvec[j]))
    for nid in ids:
        if nodes[nid]["tier"] == "noise":
            assign[nid] = (NOISE_ID, 0.0)

    # Transcripts: k-NN vote over curated nodes.
    import faiss
    cindex = faiss.IndexFlatIP(cvec.shape[1])
    cindex.add(cvec)
    transcripts = [nid for nid in ids if nodes[nid]["tier"] == "transcript"]
    leftovers = []
    if transcripts:
        tvec = vectors[[pos[n] for n in transcripts]]
        sims, neigh = cindex.search(tvec, min(p["transcript_knn"], len(curated)))
        for row, nid in enumerate(transcripts):
            if is_tool_noise(nodes[nid]["text"]):
                assign[nid] = (NOISE_ID, 0.0)
                continue
            votes = Counter()
            for sim, j in zip(sims[row], neigh[row]):
                if j >= 0 and sim >= p["transcript_tau"]:
                    votes[child_of[int(j)]] += float(sim)
            if votes:
                ci = votes.most_common(1)[0][0]
                assign[nid] = (child_ids[ci], float(child_cent[ci] @ tvec[row]))
            else:
                leftovers.append(nid)
    conv_ids, conv_members = [], []
    if leftovers:
        lvec = vectors[[pos[n] for n in leftovers]]
        k = max(1, round(len(leftovers) / p["conv_cluster_size"]))
        labels_, centers = spherical_kmeans(lvec, k, seed=0)
        for ci in range(len(centers)):
            members = [leftovers[i] for i in np.where(labels_ == ci)[0]]
            if not members:
                continue
            cid = f"v{len(conv_ids) + 1:02d}"
            conv_ids.append(cid)
            conv_members.append(members)
            for nid in members:
                assign[nid] = (cid, float(centers[ci] @ vectors[pos[nid]]))
    assigned_tr = sum(1 for n in transcripts if assign.get(n, ("",))[0].startswith("c"))
    log(f"transcripts={len(transcripts)} to_topics={assigned_tr} conv_clusters={len(conv_ids)} "
        f"leftover={len(leftovers)}")

    # Entities: label propagation over MENTIONS edges from assigned transcripts.
    votes = defaultdict(Counter)
    for src, dst, rel in inputs["edges"]:
        for a, b in ((src, dst), (dst, src)):
            if b in nodes and nodes[b]["tier"] == "entity" and a in assign and assign[a][0] != NOISE_ID:
                votes[b][assign[a][0]] += 1
    for nid in ids:
        if nodes[nid]["tier"] != "entity":
            continue
        counts = votes.get(nid)
        if counts:
            cid, n = counts.most_common(1)[0]
            total = sum(counts.values())
            if n >= p["entity_min_votes"] and n / total >= p["entity_min_share"]:
                assign[nid] = (cid, round(n / total, 3))
                continue
        assign[nid] = (NOISE_ID, 0.0)

    # Lessons: inherit from their source node, otherwise nearest child centroid.
    by_legacy = {d["legacy_id"]: nid for nid, d in nodes.items() if d.get("legacy_id")}
    lesson_assign, lesson_node, pending = {}, {}, []
    for lesson in inputs["lessons"]:
        src = lesson_source_node(lesson, nodes, by_legacy)
        if src:
            lesson_node[lesson["id"]] = src
        if src and src in assign and assign[src][0] not in (NOISE_ID,):
            lesson_assign[lesson["id"]] = assign[src][0]
        else:
            pending.append(("lesson", lesson["id"], f"{lesson['title']}\n{lesson['content']}"))
    memory_assign = {}
    for memory in inputs["memories"]:
        pending.append(("memory", memory["id"], memory["content"]))
    if pending and embed is not None:
        pvec = np.asarray(embed([t for _, _, t in pending]), dtype=np.float32)
        for (kind, item_id, _), vec in zip(pending, pvec):
            ci = int(np.argmax(child_cent @ vec))
            (lesson_assign if kind == "lesson" else memory_assign)[item_id] = child_ids[ci]

    # Keywords from curated text (+ lessons) per child; transcripts for conversation clusters.
    docs = defaultdict(list)
    for nid in curated:
        docs[assign[nid][0]].append(f"{nodes[nid]['label']} {nodes[nid]['text'][:600]}")
    for lesson in inputs["lessons"]:
        if lesson["id"] in lesson_assign and lesson["id"] not in lesson_node:
            docs[lesson_assign[lesson["id"]]].append(f"{lesson['title']} {lesson['content'][:600]}")
    for cid, members in zip(conv_ids, conv_members):
        docs[cid] = [nodes[n]["text"][:600] for n in members[:400]]
    kw = keywords(docs)

    # Previous labels: keep the old label when its members map cleanly onto the new child.
    old_labels = inputs.get("old_labels") or {}
    old_votes = defaultdict(Counter)
    old_sizes = Counter()
    for nid in curated:
        old = nodes[nid].get("community")
        if old:
            old_votes[assign[nid][0]][old] += 1
            old_sizes[old] += 1
    old_map = {}
    for cid, counts in old_votes.items():
        old, n = counts.most_common(1)[0]
        total = sum(counts.values())
        if n >= 2 and n / total >= 0.5 and n / old_sizes[old] >= 0.5:
            old_map[cid] = {"old_cluster": old, "old_label": old_labels.get(old), "share": round(n / total, 2)}

    # Labels.
    titles = defaultdict(list)
    for nid in curated:
        if nodes[nid]["type"] not in ("person", "account", "lead_synthesis", "company"):
            titles[assign[nid][0]].append(nodes[nid]["label"])
    info = {cid: {"label": keyword_label(kw.get(cid, []), cid), "aliases": []} for cid in child_ids + conv_ids}
    parent_info = {}
    for pi, pid in enumerate(parent_ids):
        kids = [child_ids[i] for i, par in enumerate(child_parent) if par == pi]
        pkw = keywords({pid: [d for k in kids for d in docs[k]], "_rest": [d for c, ds in docs.items()
                                                                          if c not in kids for d in ds]})[pid]
        parent_info[pid] = {"label": keyword_label(pkw, pid), "aliases": [], "keywords": pkw}
        if labeler is None:
            continue
        payload = [{"id": k, "keywords": kw.get(k, []), "titles": titles.get(k, []),
                    "old_label": (old_map.get(k) or {}).get("old_label")} for k in kids]
        try:
            result = labeler.label_children(", ".join(pkw[:6]), payload)
            parent_info[pid]["label"] = _cap(str(result.get("parent") or parent_info[pid]["label"])[:40])
            parent_info[pid]["aliases"] = [str(a).lower()[:40] for a in result.get("parent_aliases", [])][:8]
            for k, v in (result.get("children") or {}).items():
                if k in info and isinstance(v, dict) and v.get("label"):
                    info[k] = {"label": _cap(str(v["label"]).replace("/", " ")[:40]),
                               "aliases": [str(a).lower()[:40] for a in v.get("aliases", [])][:6]}
            log(f"labelled {pid}: {parent_info[pid]['label']}")
        except Exception as exc:
            logger.warning("Gemini labels for %s failed (%s); keeping keyword labels", pid, exc)
    if labeler is not None and conv_ids:
        try:
            result = labeler.label_flat([{"id": c, "keywords": kw.get(c, [])} for c in conv_ids])
            for k, v in (result or {}).items():
                if k in info and isinstance(v, dict) and v.get("label"):
                    info[k] = {"label": _cap(str(v["label"]).replace("/", " ")[:40]),
                               "aliases": [str(a).lower()[:40] for a in v.get("aliases", [])][:5]}
        except Exception as exc:
            logger.warning("Gemini labels for conversation clusters failed (%s)", exc)

    # Assemble sidecar.
    sizes = defaultdict(Counter)
    for nid, (cid, _) in assign.items():
        sizes[cid][nodes[nid]["tier"]] += 1
    for cid in lesson_assign.values():
        sizes[cid]["lesson"] += 1
    for cid in memory_assign.values():
        sizes[cid]["memory"] += 1

    def r(vec):
        return [round(float(x), 5) for x in vec]

    clusters = {}
    for pi, pid in enumerate(parent_ids):
        kids = [child_ids[i] for i, par in enumerate(child_parent) if par == pi]
        pc = centroid(cvec[[j for k in kids for j in child_members[child_ids.index(k)]]])
        clusters[pid] = {"label": parent_info[pid]["label"], "path": parent_info[pid]["label"], "kind": "parent",
                         "parent": None, "children": kids, "keywords": parent_info[pid]["keywords"],
                         "aliases": parent_info[pid]["aliases"], "centroid": r(pc),
                         "size": dict(sum((sizes[k] for k in kids), Counter()))}
    for i, cid in enumerate(child_ids):
        pid = parent_ids[child_parent[i]]
        clusters[cid] = {"label": info[cid]["label"], "path": f"{clusters[pid]['label']}/{info[cid]['label']}",
                         "kind": "topic", "parent": pid, "children": [], "keywords": kw.get(cid, []),
                         "aliases": info[cid]["aliases"], "centroid": r(child_cent[i]),
                         "size": dict(sizes[cid]), **({"previous": old_map[cid]} if cid in old_map else {})}
    if conv_ids:
        clusters[CONV_PARENT_ID] = {"label": "Conversaciones", "path": "Conversaciones", "kind": "parent",
                                    "parent": None, "children": conv_ids, "keywords": [],
                                    "aliases": ["conversaciones sin tema curado"], "centroid": None,
                                    "size": dict(sum((sizes[k] for k in conv_ids), Counter()))}
        for cid, members in zip(conv_ids, conv_members):
            clusters[cid] = {"label": info[cid]["label"], "path": f"Conversaciones/{info[cid]['label']}",
                             "kind": "conversation", "parent": CONV_PARENT_ID, "children": [],
                             "keywords": kw.get(cid, []), "aliases": info[cid]["aliases"],
                             "centroid": r(centroid(vectors[[pos[n] for n in members]])),
                             "size": dict(sizes[cid])}
    clusters[NOISE_ID] = {"label": "Ruido", "path": "Ruido", "kind": "noise", "parent": None, "children": [],
                          "keywords": [], "aliases": ["ruido", "basura", "noise"], "centroid": None,
                          "size": dict(sizes[NOISE_ID])}

    quality = {
        "curated_nodes": len(curated), "explicit_edges": len(explicit), "parents": len(parent_ids),
        "children": len(child_ids), "conversation_clusters": len(conv_ids),
        "modularity_parent": round(q_parent, 4), "modularity_child": round(q_child, 4),
        "silhouette_parent": round(sil_parent, 4), "silhouette_child": round(sil_child, 4),
        "transcripts": len(transcripts), "transcripts_to_topics": assigned_tr,
        "noise": {tier: c for tier, c in Counter(nodes[n]["tier"] for n, (cid, _) in assign.items()
                                                  if cid == NOISE_ID).items()},
        "previous_labels_kept": len(old_map), "seconds": round(time.perf_counter() - t0, 1),
    }
    return {
        "version": SIDECAR_VERSION,
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "embed_model": _embed_model_id(),
        "method": {"name": "louvain-knn+edges/2-level", "params": p, "labeler": "gemini" if labeler else "keywords"},
        "quality": quality,
        "faiss_ntotal": len(ids),
        "clusters": clusters,
        "facets": FACETS,
        "nodes": {nid: [cid, TIER_CODES[nodes[nid]["tier"]], nodes[nid]["type"], round(score, 3)]
                  for nid, (cid, score) in assign.items()},
        "lessons": lesson_assign,
        "lesson_nodes": lesson_node,
        "memories": memory_assign,
        # Curated member vectors (float16, base64) so topic resolution can seed from the best hits.
        "member_text": {nid: norm(f"{nodes[nid]['label']} {nodes[nid]['text'][:500]}") for nid in curated},
        "curated_edges": sorted({tuple(sorted((curated[i], curated[j]))) for i, j in explicit if i != j}),
        "member_vectors": {"ids": curated, "dim": int(cvec.shape[1]),
                           "f16": base64.b64encode(cvec.astype(np.float16).tobytes()).decode("ascii")},
    }


def write_sidecar(sidecar: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".clusters.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(sidecar, handle, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def apply_db_assignments(db_path: Path, sidecar: dict) -> dict:
    """Write lessons.cluster_id / memories.cluster_id from the sidecar (one transaction)."""
    con = sqlite3.connect(str(db_path), timeout=30)
    try:
        with con:
            n_l = sum(con.execute("update lessons set cluster_id=? where id=? and coalesce(cluster_id,'')<>?",
                                  (cid, lid, cid)).rowcount for lid, cid in sidecar.get("lessons", {}).items())
            n_m = sum(con.execute("update memories set cluster_id=? where id=? and coalesce(cluster_id,'')<>?",
                                  (cid, mid, cid)).rowcount for mid, cid in sidecar.get("memories", {}).items())
    finally:
        con.close()
    return {"lessons_updated": n_l, "memories_updated": n_m}


def default_embedder():
    from continual_brain.query.brain_querier import get_embedder

    def embed(texts):
        return get_embedder().encode(list(texts), batch_size=32, show_progress_bar=False,
                                     normalize_embeddings=True)
    return embed


def run_build(data_dir: str | Path, out: str | Path | None = None, labeler: str = "keywords",
              env_file: str | None = None, gemini_model: str = "gemini-flash-lite-latest",
              params: dict | None = None, apply_db: bool = False, log=print) -> dict:
    from continual_brain.topics.labels import read_env_key

    data_dir = Path(data_dir)
    inputs = load_inputs(data_dir, log=log)
    gem = None
    if labeler == "gemini":
        key = read_env_key(env_file=env_file)
        if key:
            gem = GeminiLabeler(key, gemini_model)
        else:
            log("GEMINI_API_KEY not found; using keyword labels")
    sidecar = build_clusters(inputs, params=params, labeler=gem, embed=default_embedder(), log=log)
    target = Path(out) if out else data_dir / "brain" / "clusters.json"
    write_sidecar(sidecar, target)
    result = {"sidecar": str(target), "quality": sidecar["quality"]}
    if apply_db:
        result["db"] = apply_db_assignments(data_dir / "continual.db", sidecar)
    return result


def relabel_paths(sidecar: dict) -> None:
    """Recompute child paths after manual label edits."""
    for cid, c in sidecar["clusters"].items():
        if not c.get("parent"):
            c["path"] = c["label"]
        elif c["parent"] in sidecar["clusters"]:
            c["path"] = f"{sidecar['clusters'][c['parent']]['label']}/{c['label']}"


__all__ = ["build_clusters", "load_inputs", "run_build", "write_sidecar", "apply_db_assignments",
           "classify_tier", "FACETS", "NOISE_ID", "norm", "relabel_paths"]
