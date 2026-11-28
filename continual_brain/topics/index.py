"""Runtime view of the topic sidecar: topic resolution, membership, nearest-centroid assignment.

The sidecar is optional: when it is missing every method degrades gracefully (``available`` is
False) and the MCP tools say how to build it. Reloads automatically when the file changes.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from continual_brain.topics.text import norm, stem, tokens

TIER_NAMES = {"c": "graph", "t": "conversations", "e": "entities", "n": "noise"}
TIER_ORDER = {"c": 0, "t": 1, "e": 2, "n": 3}
# Most informative types first ("by type/importance").
TYPE_RANK = {t: i for i, t in enumerate([
    "project", "character", "character_group", "location", "organization", "concept", "principle", "rule",
    "technical_rule", "decision", "process", "procedure", "method", "system", "architecture_pattern",
    "knowledge", "research_note", "research_synthesis", "lesson", "error_lesson", "bug", "failure_mode",
    "issue", "preference", "task", "milestone", "artifact", "skill", "tool", "event", "LORE",
    "conversation_node", "message", "tool_call"])}
GENERIC = {"todo", "todos", "toda", "todas", "tema", "temas", "lo", "de", "del", "la", "el"}


def default_path(data_dir: Path) -> Path:
    override = os.getenv("REFLEX_TOPIC_INDEX")
    return Path(override).expanduser() if override else Path(data_dir) / "brain" / "clusters.json"


def _stems(text: str) -> set[str]:
    return {stem(t) for t in tokens(text)}


class TopicIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._mtime = None
        self.data = None

    # ------------------------------------------------------------------ loading
    def ensure(self) -> bool:
        with self._lock:
            try:
                mtime = os.stat(self.path).st_mtime_ns
            except OSError:
                self.data, self._mtime = None, None
                return False
            if self.data is not None and mtime == self._mtime:
                return True
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._prepare(data)
            self.data, self._mtime = data, mtime
            return True

    @property
    def available(self) -> bool:
        return self.ensure()

    def _prepare(self, data: dict) -> None:
        import numpy as np

        clusters = data.get("clusters", {})
        self.clusters = clusters
        self.facets = data.get("facets", {})
        self.node_map = data.get("nodes", {})
        self.lesson_map = data.get("lessons", {})
        self.lesson_nodes = data.get("lesson_nodes", {})
        self.memory_map = data.get("memories", {})
        self.members = {}
        for node_id, row in self.node_map.items():
            self.members.setdefault(row[0], []).append(node_id)
        self.cent_ids = [cid for cid, c in clusters.items() if c.get("centroid")]
        self.cent = (np.asarray([clusters[c]["centroid"] for c in self.cent_ids], dtype=np.float32)
                     if self.cent_ids else np.zeros((0, 384), dtype=np.float32))
        self.leaf_ids = [cid for cid in self.cent_ids if clusters[cid].get("kind") == "topic"]
        self.leaf_cent = (np.asarray([clusters[c]["centroid"] for c in self.leaf_ids], dtype=np.float32)
                          if self.leaf_ids else np.zeros((0, 384), dtype=np.float32))
        self.member_text = data.get("member_text") or {}
        self.curated_adj = {}
        for a, b in data.get("curated_edges") or []:
            self.curated_adj.setdefault(a, set()).add(b)
            self.curated_adj.setdefault(b, set()).add(a)
        mv = data.get("member_vectors") or {}
        self.member_ids, self.member_vecs = [], None
        if mv.get("f16") and mv.get("ids"):
            import base64
            arr = np.frombuffer(base64.b64decode(mv["f16"]), dtype=np.float16).astype(np.float32)
            self.member_vecs = arr.reshape(len(mv["ids"]), int(mv.get("dim", 384)))
            self.member_ids = list(mv["ids"])
        self.vocab = {}
        for cid, c in clusters.items():
            names = [c.get("label", ""), c.get("path", ""), *c.get("aliases", [])]
            self.vocab[cid] = {"names": {norm(x) for x in names if x} | {cid},
                               "strong": set().union(*(_stems(x) for x in names)) if names else set(),
                               "label": {t for t in _stems(c.get("label", "")) if len(t) >= 3},
                               "weak": {stem(k) for k in c.get("keywords", [])}}
        self.facet_vocab = {fid: {"names": {norm(x) for x in [f["label"], *f.get("aliases", [])]} | {fid},
                                  "stems": set().union(*(_stems(x) for x in [f["label"], *f.get("aliases", [])]))}
                            for fid, f in self.facets.items()}

    # ------------------------------------------------------------------ helpers
    def leaves(self, cid: str) -> list[str]:
        c = self.clusters.get(cid)
        if not c:
            return []
        if c.get("children"):
            out = []
            for child in c["children"]:
                out.extend(self.leaves(child))
            return out
        return [cid]

    def nearest(self, vector, kinds=("topic",)) -> tuple[str | None, float]:
        """Nearest leaf centroid for a normalized vector (used to cluster new items on write)."""
        import numpy as np

        if not self.ensure() or not len(self.leaf_ids):
            return None, 0.0
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-9)
        sims = self.leaf_cent @ vec
        i = int(np.argmax(sims))
        return self.leaf_ids[i], float(sims[i])

    def topics(self, include_conversations: bool = False) -> list[dict]:
        if not self.ensure():
            return []
        out = []
        for cid, c in self.clusters.items():
            if c.get("parent") or c.get("kind") == "noise":
                continue
            if c.get("kind") == "parent" and cid == "conversaciones" and not include_conversations:
                continue
            row = {"id": cid, "label": c["label"], "counts": _counts(c.get("size", {}))}
            kids = [{"id": k, "label": self.clusters[k]["label"], "counts": _counts(self.clusters[k].get("size", {}))}
                    for k in c.get("children", []) if k in self.clusters]
            if len(kids) > 1 or (kids and kids[0]["label"] != c["label"]):
                row["children"] = kids
            out.append(row)
        out.sort(key=lambda r: -(r["counts"].get("graph", 0) + r["counts"].get("lessons", 0)))
        for fid, f in self.facets.items():
            types = set(f["types"])
            n = sum(1 for row in self.node_map.values() if row[1] == "c" and row[2] in types)
            out.append({"id": fid, "label": f["label"], "kind": "facet", "counts": {"graph": n}})
        noise = self.clusters.get("ruido")
        if noise:
            out.append({"id": "ruido", "label": noise["label"], "kind": "noise", "counts": _counts(noise.get("size", {}))})
        return out

    # --------------------------------------------------------------- resolution
    def resolve(self, topic: str, query_vec=None, tau: float = 0.42, delta: float = 0.06,
                strong_extra_tau: float = 0.62, seed_k: int = 30, seed_tau: float = 0.35,
                seed_share: float = 0.12, seed_single: float = 0.6, straggler_tau: float = 0.55,
                rare_share: float = 0.08) -> dict:
        """topic -> leaf clusters (+ type facets, + individual "straggler" nodes).

        Order of evidence: exact facet name > exact cluster id/label/alias > label/alias token
        overlap > centroid similarity > member seeds (best hits vote for their clusters) >
        keywords. Curated nodes outside the chosen clusters that mention a rare query term, or
        are very similar to the query, are added individually (``nodes``)."""
        import numpy as np

        empty = {"clusters": [], "facets": [], "nodes": {}, "matches": []}
        if not self.ensure():
            return empty
        q = norm(topic)
        qstems = {stem(t) for t in tokens(topic)} - GENERIC
        matches, selected, facets = [], [], []

        if q in self.clusters:  # explicit cluster id
            return self._finish(self.leaves(q), [], [{"id": q, "label": self.clusters[q]["path"], "how": "id"}])
        exact_facets = [fid for fid, fv in self.facet_vocab.items() if q in fv["names"]]
        if exact_facets:
            return self._finish([], exact_facets, [{"id": f, "label": self.facets[f]["label"], "how": "facet"}
                                                   for f in exact_facets])
        for fid, fv in self.facet_vocab.items():
            if qstems and qstems & fv["stems"]:
                facets.append(fid)
        facet_stems = set().union(*(self.facet_vocab[f]["stems"] for f in facets)) if facets else set()
        rest = qstems - facet_stems
        vec = None if query_vec is None else _unit(query_vec)

        exact = [cid for cid, v in self.vocab.items() if q in v["names"]]
        if exact:
            for cid in exact:
                matches.append({"id": cid, "label": self.clusters[cid]["path"], "how": "exact"})
                selected.extend(self.leaves(cid))
            return self._finish(selected, [], matches,
                                self._stragglers(selected, qstems, vec, straggler_tau, rare_share))
        if facets and not rest:
            matches += [{"id": f, "label": self.facets[f]["label"], "how": "facet"} for f in facets]
            return self._finish([], facets, matches)

        target = rest or qstems
        strong = []
        if target:
            for cid, v in self.vocab.items():
                if self.clusters[cid].get("kind") == "noise":
                    continue
                hit = len(target & v["strong"]) / len(target)
                # The request names the whole topic ("configuración de Alfa" names topic "Alfa").
                names_topic = bool(v["label"]) and v["label"] <= target
                if hit >= 0.5 or names_topic:
                    strong.append((max(hit, 1.0 if names_topic else 0.0), cid))
        if strong:
            top = 0.5  # every cluster that shares most of the request words (not only the best one)
            for hit, cid in sorted(strong, reverse=True):
                if hit >= top:
                    matches.append({"id": cid, "label": self.clusters[cid]["path"], "how": "label",
                                    "score": round(hit, 2)})
                    selected.extend(self.leaves(cid))
        if vec is not None and len(self.cent_ids):
            sims = self.cent @ vec
            best = float(sims.max())
            cut = max(strong_extra_tau, best - delta) if strong else max(tau, best - delta)
            for i in np.argsort(-sims):
                if sims[i] < cut:
                    break
                cid = self.cent_ids[i]
                if self.clusters[cid].get("kind") == "noise":
                    continue
                matches.append({"id": cid, "label": self.clusters[cid]["path"], "how": "centroid",
                                "score": round(float(sims[i]), 3)})
                selected.extend(self.leaves(cid))
            # Seeds: the best-matching curated members vote for their clusters ("search, then return
            # the whole cluster"). Stricter when labels already matched, to protect precision.
            if self.member_vecs is not None and len(self.member_ids):
                msims = self.member_vecs @ vec
                votes, seeds, best_seed = {}, {}, {}
                for i in np.argsort(-msims)[:seed_k]:
                    if msims[i] < seed_tau:
                        break
                    row = self.node_map.get(self.member_ids[i])
                    if not row:
                        continue
                    votes[row[0]] = votes.get(row[0], 0.0) + float(msims[i])
                    seeds[row[0]] = seeds.get(row[0], 0) + 1
                    best_seed[row[0]] = max(best_seed.get(row[0], 0.0), float(msims[i]))
                total = sum(votes.values())
                min_seeds, min_share = (3, 0.2) if strong else (2, seed_share)
                for cid, v in sorted(votes.items(), key=lambda kv: -kv[1]):
                    enough = seeds[cid] >= min_seeds or (not strong and best_seed[cid] >= seed_single)
                    if total and v / total >= min_share and enough and cid not in selected:
                        matches.append({"id": cid, "label": self.clusters[cid]["path"], "how": "seeds",
                                        "score": round(v / total, 2), "seeds": seeds[cid]})
                        selected.append(cid)
        if not selected and target:
            weak = [(len(target & v["weak"]) / len(target), cid) for cid, v in self.vocab.items()]
            weak = [(h, c) for h, c in weak if h >= 0.5]
            if weak:
                top = max(h for h, _ in weak)
                for h, cid in weak:
                    if h >= top:
                        matches.append({"id": cid, "label": self.clusters[cid]["path"], "how": "keyword",
                                        "score": round(h, 2)})
                        selected.extend(self.leaves(cid))
        stragglers = self._stragglers(selected, target, vec, straggler_tau, rare_share) if selected else {}
        # Facet words next to a topic ("personajes y reglas de el proyecto") must not narrow the topic:
        # recall first, so the whole topic is returned (facets only act alone, e.g. "errores").
        return self._finish(selected, [] if selected else facets, matches, stragglers)

    def _stragglers(self, selected, terms, vec, tau, rare_share) -> dict:
        """Curated nodes outside the selected clusters that clearly belong to the request: they
        mention a rare query term (lexical) or are very close to the query vector (semantic)."""
        import numpy as np

        chosen = set(selected)
        out = {}
        texts = self.member_text
        if terms and texts:
            limit = max(3, int(len(texts) * rare_share))
            for term in terms:
                if len(term) < 4:
                    continue
                pattern = " " + term
                hits = [nid for nid, t in texts.items() if pattern in " " + t]
                if 0 < len(hits) <= limit:
                    for nid in hits:
                        row = self.node_map.get(nid)
                        if row and row[0] not in chosen:
                            out.setdefault(nid, "lexical")
        if vec is not None and self.member_vecs is not None and len(self.member_ids):
            msims = self.member_vecs @ vec
            for i in np.where(msims >= tau)[0]:
                nid = self.member_ids[int(i)]
                row = self.node_map.get(nid)
                if row and row[0] not in chosen:
                    out.setdefault(nid, "semantic")
        if os.getenv("REFLEX_TOPIC_EDGE_HOP", "1") == "1" and self.curated_adj:
            # One hop over explicit curated edges ("CurseForge" -> "Rate-limit bulk CurseForge").
            members = [n for n, row in self.node_map.items() if row[0] in chosen and row[1] == "c"]
            for nid in members + list(out):
                for other in self.curated_adj.get(nid, ()):
                    row = self.node_map.get(other)
                    if row and row[0] not in chosen and other not in out:
                        out[other] = "edge"
        return out

    def _finish(self, selected, facets, matches, nodes=None) -> dict:
        seen, leaves = set(), []
        for cid in selected:
            if cid not in seen:
                seen.add(cid)
                leaves.append(cid)
        return {"clusters": leaves, "facets": facets, "nodes": nodes or {}, "matches": matches}

    # --------------------------------------------------------------- membership
    def graph_members(self, resolution: dict, tiers=("c",), extra_nodes: dict | None = None) -> list[tuple]:
        """[(node_id, cluster_id, tier, type, score)] ordered by tier, type rank, cluster, score;
        individually matched nodes (stragglers) come after the cluster members of their tier."""
        if not self.ensure():
            return []
        rows = dict(self.node_map)
        if extra_nodes:
            rows.update(extra_nodes)
        clusters = set(resolution.get("clusters", []))
        singles = resolution.get("nodes") or {}
        facet_types = set()
        for fid in resolution.get("facets", []):
            facet_types |= set(self.facets.get(fid, {}).get("types", []))
        out = []
        for node_id, row in rows.items():
            cid, tier, ntype, score = row[0], row[1], row[2], row[3]
            if tier not in tiers:
                continue
            if clusters and facet_types:
                ok = cid in clusters and ntype in facet_types
            elif clusters:
                ok = cid in clusters
            elif facet_types:
                ok = tier == "c" and ntype in facet_types
            else:
                ok = False
            if ok or (node_id in singles and (not facet_types or ntype in facet_types)):
                out.append((node_id, cid, tier, ntype, score))
        order = {cid: i for i, cid in enumerate(resolution.get("clusters", []))}
        out.sort(key=lambda r: (TIER_ORDER.get(r[2], 9), r[0] in singles, TYPE_RANK.get(r[3], 50),
                                order.get(r[1], 999), -float(r[4] or 0), r[0]))
        return out

    def tier_counts(self, resolution: dict, extra_nodes: dict | None = None) -> dict:
        counts = {}
        for row in self.graph_members(resolution, tiers=("c", "t", "e"), extra_nodes=extra_nodes):
            name = TIER_NAMES[row[2]]
            counts[name] = counts.get(name, 0) + 1
        return counts

    def cluster_info(self, cid: str) -> dict:
        c = self.clusters.get(cid, {})
        return {"id": cid, "label": c.get("label"), "path": c.get("path"), "parent": c.get("parent")}


def _unit(vector):
    import numpy as np
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vec / max(float(np.linalg.norm(vec)), 1e-9)


def _counts(size: dict) -> dict:
    return {k: v for k, v in {"graph": size.get("curated", 0), "lessons": size.get("lesson", 0),
                              "memories": size.get("memory", 0), "conversations": size.get("transcript", 0),
                              "entities": size.get("entity", 0), "noise": size.get("noise", 0)}.items() if v}
