"""Graph filling: Hermes skills -> graph nodes/edges, vector index sync, audit and daemon indexing."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import continual_brain.core  # noqa: F401  (import order: avoids the query<->core import cycle)
from continual_brain.graph.fill import (
    ORIGIN,
    BrainPaths,
    audit,
    edge_file,
    ingest_skills,
    load_index,
    parse_frontmatter,
    read_disabled,
    scan_skills,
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


def _skill(root: Path, rel: str, frontmatter: str, body: str = "") -> Path:
    folder = root / rel
    folder.mkdir(parents=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\n{frontmatter}\n---\n{body}", encoding="utf-8")
    return path


@pytest.fixture
def skills_dir(tmp_path):
    root = tmp_path / "skills"
    _skill(
        root,
        "dev/git-helper",
        "name: git-helper\ndescription: Commit and branch hygiene\n"
        "tags: [git, vcs]\nrelated_skills: [code-review]",
        "# Usage\nRun `code-review` after committing.\n",
    )
    _skill(
        root,
        "dev/code-review",
        "name: code-review\ndescription: Review diffs\nmetadata:\n  hermes:\n    tags: [Review]",
        "# Steps\nCheck the diff.\n",
    )
    _skill(
        root,
        "finance/dian-invoice",
        "name: dian-invoice\ndescription: Factura electronica DIAN\ndate: 2026-01-02",
        "Mentions 'git-helper' only in passing.\n",
    )
    _skill(root, "standalone", "name: standalone\ndescription: No category")
    _skill(root, ".hidden/secret", "name: secret\ndescription: must be skipped")
    return root


def _paths(tmp_path) -> BrainPaths:
    paths = BrainPaths(tmp_path / "data" / "brain")
    paths.ensure()
    return paths


def _node(paths: BrainPaths, node_id: str):
    return json.loads(node_path(paths.nodes, node_id).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- parsing
def test_parse_frontmatter_yaml_and_fallback():
    fm, body = parse_frontmatter("---\nname: x\ntags: [a, b]\n---\nbody")
    assert fm == {"name": "x", "tags": ["a", "b"]} and body == "body"
    fm, _ = parse_frontmatter("---\nname: y\ndescription: has: colon: [unbalanced\n---\n")
    assert fm["name"] == "y"
    assert parse_frontmatter("no frontmatter") == ({}, "no frontmatter")


def test_scan_skills_skips_hidden_and_disabled(skills_dir):
    assert sorted(scan_skills(skills_dir)) == [
        "code-review",
        "dian-invoice",
        "git-helper",
        "standalone",
    ]
    assert "dian-invoice" not in scan_skills(skills_dir, disabled=["DIAN-invoice"])


def test_read_disabled(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("skills:\n  disabled: [b, a]\n", encoding="utf-8")
    assert read_disabled(cfg) == ["a", "b"]
    assert read_disabled(tmp_path / "missing.yaml") == []
    assert read_disabled(None) == []


# ------------------------------------------------------------------------------- ingest
def test_ingest_creates_skill_category_tag_nodes_and_edges(tmp_path, skills_dir):
    paths = _paths(tmp_path)
    report = ingest_skills(paths, skills_dir)
    assert report["skills"] == 4 and report["nodes_removed"] == 0

    git = _node(paths, "skill_git-helper")
    assert git["type"] == "skill" and git["label"] == "git-helper" and git["origin"] == ORIGIN
    assert "Commit and branch hygiene" in git["content"]
    assert git["properties"]["category"] == "dev" and git["properties"]["tags"] == ["git", "vcs"]
    assert _node(paths, "skillcat_dev")["type"] == "skill_category"
    assert (
        _node(paths, "skilltag_review")["type"] == "skill_tag"
    )  # tags lower-cased, hermes metadata read

    def edge(s, r, t):
        return json.loads(edge_file(paths.edges, s, r, t).read_text(encoding="utf-8"))

    assert edge("skill_git-helper", "IN_CATEGORY", "skillcat_dev")["origin"] == ORIGIN
    assert edge("skill_git-helper", "HAS_TAG", "skilltag_git")
    # declared related skill: full weight, not duplicated by the body mention
    assert edge("skill_git-helper", "RELATED_SKILL", "skill_code-review")["weight"] == 1.0
    # body mention only: weaker edge
    assert edge("skill_dian-invoice", "RELATED_SKILL", "skill_git-helper")["weight"] == 0.5
    assert not node_path(paths.nodes, "skill_secret").exists()
    assert not node_path(paths.nodes, "skillcat_").exists()


def test_ingest_is_idempotent_and_prunes_only_its_own_files(tmp_path, skills_dir):
    paths = _paths(tmp_path)
    # Pre-existing daemon/curated content must survive pruning.
    foreign_node = node_path(paths.nodes, "skill_curated_by_hand")
    foreign_node.write_text(
        json.dumps({"id": "skill_curated_by_hand", "type": "concept"}), encoding="utf-8"
    )
    foreign_edge = paths.edges / "msg_1_MENTIONS_ent_X.json"
    foreign_edge.write_text(
        json.dumps({"source": "msg_1", "target": "ent_X", "relation": "MENTIONS"}), encoding="utf-8"
    )

    first = ingest_skills(paths, skills_dir)
    second = ingest_skills(paths, skills_dir)
    assert second["nodes_written"] == second["edges_written"] == 0
    assert second["unchanged"] == first["nodes_written"] + first["edges_written"]

    (skills_dir / "dev" / "code-review" / "SKILL.md").unlink()
    third = ingest_skills(paths, skills_dir)
    assert not node_path(paths.nodes, "skill_code-review").exists()
    assert not node_path(paths.nodes, "skilltag_review").exists()
    assert not edge_file(
        paths.edges, "skill_git-helper", "RELATED_SKILL", "skill_code-review"
    ).exists()
    assert third["nodes_removed"] == 2 and third["edges_removed"] >= 2
    assert foreign_node.exists() and foreign_edge.exists()


def test_disabled_skills_are_pruned(tmp_path, skills_dir):
    paths = _paths(tmp_path)
    ingest_skills(paths, skills_dir)
    ingest_skills(paths, skills_dir, disabled=["standalone"])
    assert not node_path(paths.nodes, "skill_standalone").exists()


# --------------------------------------------------------------------------- vector index
def test_sync_index_adds_missing_and_drops_stale(tmp_path, skills_dir):
    paths = _paths(tmp_path)
    ingest_skills(paths, skills_dir)
    n_nodes = len(list(paths.nodes.glob("*.json")))

    report = sync_index(paths, embed=fake_embed, batch_size=3)
    assert report["added"] == n_nodes and report["removed"] == 0
    index, ids = load_index(paths)
    assert index.ntotal == len(ids) == n_nodes and len(set(ids)) == n_nodes

    # nothing to do -> files untouched
    mtime = paths.index.stat().st_mtime_ns
    assert sync_index(paths, embed=fake_embed)["added"] == 0
    assert paths.index.stat().st_mtime_ns == mtime

    kept_vector = index.reconstruct(ids.index("skill_git-helper"))
    node_path(paths.nodes, "skill_standalone").unlink()
    node_path(paths.nodes, "msg_7").write_text(
        json.dumps({"id": "msg_7", "type": "conversation_node", "properties": {"content": "hola"}}),
        encoding="utf-8",
    )
    report = sync_index(paths, embed=fake_embed)
    assert report["removed"] == 1 and report["added"] == 1
    index, ids = load_index(paths)
    assert "skill_standalone" not in ids and ids[-1] == "msg_7" and index.ntotal == len(ids)
    np.testing.assert_allclose(
        index.reconstruct(ids.index("skill_git-helper")), kept_vector
    )  # not re-embedded
    np.testing.assert_allclose(
        index.reconstruct(ids.index("msg_7")), fake_embed(["hola"])[0], rtol=1e-6
    )


def test_sync_index_dry_run_and_bad_map(tmp_path, skills_dir):
    paths = _paths(tmp_path)
    ingest_skills(paths, skills_dir)
    assert sync_index(paths, embed=fake_embed, dry_run=True)["added"] > 0
    assert not paths.index.exists()
    sync_index(paths, embed=fake_embed)
    paths.map.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        sync_index(paths, embed=fake_embed)


def test_filled_graph_is_queryable_by_brain_querier(tmp_path, skills_dir, monkeypatch):
    paths = _paths(tmp_path)
    ingest_skills(paths, skills_dir)
    sync_index(paths, embed=fake_embed)

    class Embedder:
        def encode(self, text):
            return fake_embed([text])[0]

    import continual_brain.query.brain_querier as bq

    monkeypatch.setattr(bq, "get_embedder", lambda: Embedder())
    git = _node(paths, "skill_git-helper")
    querier = BrainQuerier(FAISSManager(str(paths.index), str(paths.map)), paths.nodes, paths.edges)
    out = querier.query(git["content"], top_k=1, expand_depth=1)
    assert "git-helper (skill)" in out
    assert "dev (skill_category) [IN_CATEGORY]" in out


# ------------------------------------------------------------------------------- audit
def test_audit_reports_gaps(tmp_path, skills_dir):
    paths = _paths(tmp_path)
    before = audit(paths, skills_dir)
    assert before["skills_missing"] == 4 and before["nodes"] == 0

    ingest_skills(paths, skills_dir)
    node_path(paths.nodes, "lonely").write_text(
        json.dumps({"id": "lonely", "type": "concept"}), encoding="utf-8"
    )
    (paths.edges / "broken.json").write_text(
        json.dumps({"source": "skill_git-helper", "target": "gone", "relation": "RELATES_TO"}),
        encoding="utf-8",
    )
    report = audit(paths, skills_dir)
    assert report["skills_missing"] == 0
    assert report["dangling_edges"] == 1 and report["dangling_edges_sample"] == ["broken.json"]
    assert "lonely" in report["isolated_nodes_sample"]
    assert report["indexed"] == 0 and report["not_indexed"] == report["nodes"]

    sync_index(paths, embed=fake_embed)
    report = audit(paths)
    assert report["not_indexed"] == 0 and report["stale_index_entries"] == 0
    assert "skills_missing" not in report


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
