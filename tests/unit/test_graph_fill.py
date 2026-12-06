"""Graph filling: vector index sync, audit and daemon indexing."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import continual_brain.core  # noqa: F401  (import order: avoids the query<->core import cycle)
from continual_brain.graph.fill import (
    BrainPaths,
    audit,
    load_index,
    sync_index,
)
from continual_brain.query.brain_querier import EMBED_DIM, BrainQuerier, FAISSManager, node_path


def fake_embed(texts):
    """Deterministic, L2-normalised vectors (no model download)."""
    out = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        vec = np.random.default_rng(seed).standard_normal(EMBED_DIM).astype(np.float32)
        out.append(vec / np.linalg.norm(vec))
    return np.stack(out)


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _seed(paths: BrainPaths) -> None:
    """Small curated graph: a concept, two related nodes and the edges between them."""
    nodes = {
        "concept_graph": {
            "type": "concept",
            "label": "GraphRAG",
            "content": "Graph retrieval over memory nodes",
        },
        "process_backup": {
            "type": "process",
            "label": "Backup",
            "content": "Back up brain/ before migrations",
        },
        "standalone": {
            "type": "principle",
            "label": "Standalone",
            "content": "A node with no edges",
        },
        "msg_1": {
            "type": "conversation_node",
            "label": "Msg 1",
            "properties": {"content": "hablamos del grafo"},
        },
    }
    for nid, data in nodes.items():
        _write(node_path(paths.nodes, nid), {"id": nid, **data})
    _write(
        paths.edges / "e1.json",
        {"source": "concept_graph", "target": "process_backup", "relation": "RELATES_TO"},
    )
    _write(
        paths.edges / "e2.json",
        {"source": "msg_1", "target": "concept_graph", "relation": "MENTIONS"},
    )


def _paths(tmp_path) -> BrainPaths:
    paths = BrainPaths(tmp_path / "data" / "brain")
    paths.ensure()
    return paths


def _node(paths: BrainPaths, node_id: str):
    return json.loads(node_path(paths.nodes, node_id).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- vector index
def test_sync_index_adds_missing_and_drops_stale(tmp_path):
    paths = _paths(tmp_path)
    _seed(paths)
    n_nodes = len(list(paths.nodes.glob("*.json")))

    report = sync_index(paths, embed=fake_embed, batch_size=3)
    assert report["added"] == n_nodes and report["removed"] == 0
    index, ids = load_index(paths)
    assert index.ntotal == len(ids) == n_nodes and len(set(ids)) == n_nodes

    # nothing to do -> files untouched
    mtime = paths.index.stat().st_mtime_ns
    assert sync_index(paths, embed=fake_embed)["added"] == 0
    assert paths.index.stat().st_mtime_ns == mtime

    kept_vector = index.reconstruct(ids.index("concept_graph"))
    node_path(paths.nodes, "standalone").unlink()
    node_path(paths.nodes, "msg_7").write_text(
        json.dumps({"id": "msg_7", "type": "conversation_node", "properties": {"content": "hola"}}),
        encoding="utf-8",
    )
    report = sync_index(paths, embed=fake_embed)
    assert report["removed"] == 1 and report["added"] == 1
    index, ids = load_index(paths)
    assert "standalone" not in ids and ids[-1] == "msg_7" and index.ntotal == len(ids)
    np.testing.assert_allclose(
        index.reconstruct(ids.index("concept_graph")), kept_vector
    )  # not re-embedded
    np.testing.assert_allclose(
        index.reconstruct(ids.index("msg_7")), fake_embed(["hola"])[0], rtol=1e-6
    )


def test_sync_index_dry_run_and_bad_map(tmp_path):
    paths = _paths(tmp_path)
    _seed(paths)
    assert sync_index(paths, embed=fake_embed, dry_run=True)["added"] > 0
    assert not paths.index.exists()
    sync_index(paths, embed=fake_embed)
    paths.map.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        sync_index(paths, embed=fake_embed)


def test_filled_graph_is_queryable_by_brain_querier(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _seed(paths)
    sync_index(paths, embed=fake_embed)

    class Embedder:
        def encode(self, text):
            return fake_embed([text])[0]

    import continual_brain.query.brain_querier as bq

    monkeypatch.setattr(bq, "get_embedder", lambda: Embedder())
    node = _node(paths, "concept_graph")
    querier = BrainQuerier(FAISSManager(str(paths.index), str(paths.map)), paths.nodes, paths.edges)
    out = querier.query(node["content"], top_k=1, expand_depth=1)
    assert "GraphRAG (concept)" in out
    assert "Backup (process) [RELATES_TO]" in out


# ------------------------------------------------------------------------------- audit
def test_audit_reports_gaps(tmp_path):
    paths = _paths(tmp_path)
    before = audit(paths)
    assert before["nodes"] == 0 and before["edges"] == 0

    _seed(paths)
    node_path(paths.nodes, "lonely").write_text(
        json.dumps({"id": "lonely", "type": "concept"}), encoding="utf-8"
    )
    (paths.edges / "broken.json").write_text(
        json.dumps({"source": "concept_graph", "target": "gone", "relation": "RELATES_TO"}),
        encoding="utf-8",
    )
    report = audit(paths)
    assert report["dangling_edges"] == 1 and report["dangling_edges_sample"] == ["broken.json"]
    assert "lonely" in report["isolated_nodes_sample"]
    assert report["indexed"] == 0 and report["not_indexed"] == report["nodes"]

    sync_index(paths, embed=fake_embed)
    report = audit(paths)
    assert report["not_indexed"] == 0 and report["stale_index_entries"] == 0
    assert "standalone" in report["isolated_nodes_sample"]


# ------------------------------------------------------------------------------- daemon
def test_daemon_batch_actually_fills_the_vector_index(tmp_path, monkeypatch):
    """Regression: process_batch used to write nodes but never add any vector to FAISS."""
    import continual_brain.daemon.processor as proc

    paths = _paths(tmp_path)
    monkeypatch.setattr(proc, "NODES_DIR", paths.nodes)
    monkeypatch.setattr(proc, "EDGES_DIR", paths.edges)

    class Model:
        def __init__(self, *_):
            pass

        def encode(self, texts, **_):
            return fake_embed(texts)

    monkeypatch.setattr(proc, "get_sentence_transformers", lambda: Model)

    class Extractor:
        def extract(self, text):
            return [{"text": "Hermes", "label": "TECH_STACK", "start": 0, "end": 6}]

    faiss_mgr = proc.FAISSManager(paths.index, paths.map)
    processor = proc.MessageProcessor(
        Extractor(),
        proc.NodeWriter(),
        proc.EdgeWriter(),
        faiss_mgr,
        proc.BatchEmbedder(batch_size=2),
    )
    msgs = [{"id": i, "role": "user", "content": f"Hermes message number {i}"} for i in (1, 2, 3)]
    results = processor.process_batch(msgs)
    assert all("error" not in r for r in results)

    # 3 conversation nodes + 1 shared entity node, each indexed exactly once, JSON map on disk.
    index, ids = load_index(paths)
    assert sorted(ids) == ["ent_TECH_STACK_Hermes", "msg_1", "msg_2", "msg_3"]
    assert index.ntotal == 4
    assert audit(paths)["not_indexed"] == 0
    np.testing.assert_allclose(
        index.reconstruct(ids.index("msg_2")), fake_embed(["Hermes message number 2"])[0], rtol=1e-6
    )


def test_brand_terms_come_from_env_not_code(monkeypatch):
    import re

    from continual_brain.core.evidence import brand_pattern

    monkeypatch.delenv("REFLEX_BRAND_TERMS", raising=False)
    assert brand_pattern() == []
    monkeypatch.setenv("REFLEX_BRAND_TERMS", "Acme Corp, Foo.Bar")
    (pattern,) = brand_pattern()
    assert re.search(pattern, "we met acme  corp today", re.IGNORECASE)
    assert re.search(pattern, "Foo.Bar launch")
    assert not re.search(pattern, "FooXBar")
