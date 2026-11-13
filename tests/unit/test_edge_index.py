"""Edge adjacency index: results must match the legacy full-directory scan exactly."""
import json
import os
import random
import time
from pathlib import Path

import pytest

import continual_brain.core  # noqa: F401  (import order: avoids the query<->core import cycle)
from continual_brain.query.brain_querier import BrainQuerier, node_path
from continual_brain.query.edge_index import EdgeIndex


class _NoFaiss:
    index = None


def _write(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _graph(root: Path, seed=7, n_nodes=25, n_edges=90):
    rng = random.Random(seed)
    nodes, edges = root / "nodes", root / "edges"
    nodes.mkdir()
    edges.mkdir()
    ids = [f"n{i}" for i in range(n_nodes)] + ["weird id/ü", "entity:Día"]
    for node_id in ids:
        if rng.random() < 0.9:  # some neighbors have no node file -> skipped by both versions
            _write(node_path(nodes, node_id), {"id": node_id, "label": f"L-{node_id}", "type": rng.choice(["concept", "entity_org", "conversation_node"])})
    for i in range(n_edges):
        s, t = rng.choice(ids), rng.choice(ids)
        edge = {"source": s, "target": t}
        if rng.random() < 0.8:
            edge["relation"] = rng.choice(["MENTIONS", "RELATES_TO", "CO_OCCURS"])
        _write(edges / f"e{i:04d}_{rng.randrange(10**6)}.json", edge)
    # Pathological files the legacy scan tolerates.
    _write(edges / "bad.json", "{not json")
    _write(edges / "empty.json", "{}")
    _write(edges / "self.json", {"source": "n1", "target": "n1", "relation": "SELF"})
    _write(edges / "blank.json", {"source": "n2", "target": "", "relation": "X"})
    _write(edges / "ignored.txt", {"source": "n3", "target": "n4"})
    return ids, nodes, edges


def _querier(nodes, edges):
    return BrainQuerier(_NoFaiss(), nodes, edges)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_index_matches_legacy_scan(tmp_path, depth):
    ids, nodes, edges = _graph(tmp_path)
    q = _querier(nodes, edges)
    for node_id in ids + ["missing-node"]:
        assert q._get_neighbors(node_id, depth) == q._get_neighbors_scan(node_id, depth), node_id


def test_index_detects_added_replaced_and_deleted_edges(tmp_path):
    ids, nodes, edges = _graph(tmp_path, n_edges=50)
    q = _querier(nodes, edges)
    before = q._get_neighbors("n5", 1)
    time.sleep(0.05)
    _write(edges / "zz_new.json", {"source": "n5", "target": "n6", "relation": "NEW"})
    after = q._get_neighbors("n5", 1)
    assert after == q._get_neighbors_scan("n5", 1)
    assert ("n6", "NEW") in [(n[0], n[3]) for n in after] or not node_path(nodes, "n6").exists()
    time.sleep(0.05)
    _write(edges / "zz_new.json", {"source": "n5", "target": "n7", "relation": "CHANGED"})
    assert q._get_neighbors("n5", 1) == q._get_neighbors_scan("n5", 1)
    time.sleep(0.05)
    (edges / "zz_new.json").unlink()
    assert q._get_neighbors("n5", 1) == q._get_neighbors_scan("n5", 1) == before


def test_index_persists_and_reloads_without_reparsing(tmp_path):
    ids, nodes, edges = _graph(tmp_path, n_edges=80)
    first = EdgeIndex(edges)
    expected = {i: first.neighbors(i) for i in ids}
    assert first.index_path.exists() and first.stats["parsed_files"] > 0
    second = EdgeIndex(edges)
    assert {i: second.neighbors(i) for i in ids} == expected
    assert second.stats == {"loaded_from_disk": True, "parsed_files": 0, "rebuilds": 0}
    # A stale sidecar is refreshed incrementally: only the new file is parsed.
    time.sleep(0.05)
    _write(edges / "zz_more.json", {"source": "n1", "target": "n2"})
    third = EdgeIndex(edges)
    third.ensure_fresh()
    assert third.stats["parsed_files"] == 1


def test_corrupt_sidecar_is_ignored(tmp_path):
    ids, nodes, edges = _graph(tmp_path, n_edges=30)
    index = EdgeIndex(edges)
    index.ensure_fresh()
    index.index_path.write_text("garbage", encoding="utf-8")
    q = _querier(nodes, edges)
    for node_id in ids:
        assert q._get_neighbors(node_id, 2) == q._get_neighbors_scan(node_id, 2)


def test_read_only_index_location_still_works(tmp_path, monkeypatch):
    ids, nodes, edges = _graph(tmp_path, n_edges=30)
    monkeypatch.setenv("REFLEX_BRAIN_EDGE_INDEX_PERSIST", "0")
    q = _querier(nodes, edges)
    assert q._get_neighbors("n1", 1) == q._get_neighbors_scan("n1", 1)
    assert not (tmp_path / "edge_index.json").exists()


def test_non_object_edge_files_are_skipped(tmp_path):
    # The legacy scan raised AttributeError on a JSON list; the index skips such files.
    ids, nodes, edges = _graph(tmp_path, n_edges=20)
    q = _querier(nodes, edges)
    expected = q._get_neighbors_scan("n1", 1)
    _write(edges / "list.json", "[1, 2]")
    assert q._get_neighbors("n1", 1) == expected


def test_copied_data_dir_reuses_sidecar_without_reparsing(tmp_path):
    import shutil
    ids, nodes, edges = _graph(tmp_path / "a" if (tmp_path / "a").mkdir() is None else None, n_edges=40)
    original = EdgeIndex(edges)
    expected = {i: original.neighbors(i) for i in ids}
    target = tmp_path / "b"
    shutil.copytree(tmp_path / "a", target)  # copy2 keeps file mtimes, like robocopy
    moved = EdgeIndex(target / "edges")
    assert {i: moved.neighbors(i) for i in ids} == expected
    assert moved.stats["parsed_files"] == 0 and moved.stats["loaded_from_disk"]
