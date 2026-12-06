"""Embedding model switch: model identity, normalisation, index sidecar, rebuild and status.

No network and no model downloads: SentenceTransformer is replaced by fakes and the model change
is simulated with REFLEX_EMBED_MODEL plus two different deterministic fake embedders.
"""

import hashlib
import json

import numpy as np
import pytest

import continual_brain.core  # noqa: F401  (import order: avoids the query<->core import cycle)
import continual_brain.query.brain_querier as bq
from continual_brain.graph.fill import (
    BrainPaths,
    audit,
    index_model,
    index_model_problem,
    load_index,
    merge_and_save,
    meta_path,
    sync_index,
)
from continual_brain.query.brain_querier import EMBED_DIM, node_path

OLD_MODEL = "/models/all-MiniLM-L6-v2"
NEW_MODEL = "/models/paraphrase-multilingual-MiniLM-L12-v2/"


def _make_embed(salt: str):
    """Deterministic, L2-normalised fake model; a different salt behaves like a different model."""

    def embed(texts):
        out = []
        for text in texts:
            seed = int(hashlib.sha256((salt + text).encode("utf-8")).hexdigest()[:8], 16)
            vec = np.random.default_rng(seed).standard_normal(EMBED_DIM).astype(np.float32)
            out.append(vec / np.linalg.norm(vec))
        return np.stack(out)

    return embed


embed_old = _make_embed("old")
embed_new = _make_embed("new")


class FakeModel:
    def __init__(self, embed):
        self._embed = embed

    def encode(self, texts, **_):
        single = isinstance(texts, str)
        vecs = self._embed([texts] if single else list(texts))
        return vecs[0] if single else vecs


@pytest.fixture(autouse=True)
def _reset_embedder(monkeypatch):
    monkeypatch.setattr(bq, "_embedder", None)
    yield
    bq._embedder = None


def _paths(tmp_path) -> BrainPaths:
    paths = BrainPaths(tmp_path / "data" / "brain")
    paths.ensure()
    return paths


def _seed(paths: BrainPaths, n: int = 5) -> list[str]:
    ids = []
    for i in range(n):
        nid = f"concept_{i}"
        node_path(paths.nodes, nid).write_text(
            json.dumps({"id": nid, "type": "concept", "content": f"node text number {i}"}),
            encoding="utf-8",
        )
        ids.append(nid)
    return ids


def _text(i: int) -> str:
    return f"node text number {i}"


def _build_with_old_model(paths, monkeypatch):
    monkeypatch.setenv("REFLEX_EMBED_MODEL", OLD_MODEL)
    _seed(paths)
    sync_index(paths, embed=embed_old)
    assert index_model(paths.index) == "all-minilm-l6-v2"


# ------------------------------------------------------------------------------ model identity
def test_default_model_and_env_override(monkeypatch):
    monkeypatch.delenv("REFLEX_EMBED_MODEL", raising=False)
    assert bq.DEFAULT_EMBED_MODEL == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert bq.embed_model_name() == bq.DEFAULT_EMBED_MODEL
    assert bq.embed_model_id() == "paraphrase-multilingual-minilm-l12-v2"
    monkeypatch.setenv("REFLEX_EMBED_MODEL", "")  # empty -> default, not ""
    assert bq.embed_model_name() == bq.DEFAULT_EMBED_MODEL
    monkeypatch.setenv("REFLEX_EMBED_MODEL", "all-MiniLM-L6-v2")
    assert bq.embed_model_name() == "all-MiniLM-L6-v2"
    assert bq.embed_model_id() == "all-minilm-l6-v2"


@pytest.mark.parametrize(
    "name",
    [
        "paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "/opt/models/paraphrase-multilingual-MiniLM-L12-v2",
        "/opt/models/paraphrase-multilingual-MiniLM-L12-v2/",
        "/opt/models/paraphrase-multilingual-MiniLM-L12-v2//",
        r"C:\models\paraphrase-multilingual-MiniLM-L12-v2",
        "C:\\models\\paraphrase-multilingual-MiniLM-L12-v2\\",
        "C:/models/Paraphrase-Multilingual-MiniLM-L12-v2/",
    ],
)
def test_embed_model_id_is_last_component_lowercase(name):
    assert bq.embed_model_id(name) == "paraphrase-multilingual-minilm-l12-v2"


# ------------------------------------------------------------------------------ get_embedder
def _fake_st(monkeypatch, with_normalize: bool):
    import sentence_transformers
    from sentence_transformers.models import Normalize

    created = []

    class FakeST:
        def __init__(self, name, *_, **__):
            self.name = name
            self.modules = ["transformer", "pooling"] + ([Normalize()] if with_normalize else [])
            created.append(self)

        def __iter__(self):
            return iter(self.modules)

        def append(self, module):
            self.modules.append(module)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    return created, Normalize


def test_get_embedder_appends_normalize_when_missing(monkeypatch):
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    created, Normalize = _fake_st(monkeypatch, with_normalize=False)
    model = bq.get_embedder()
    assert model.name == NEW_MODEL
    assert sum(isinstance(m, Normalize) for m in model.modules) == 1
    assert isinstance(model.modules[-1], Normalize)
    assert bq.get_embedder() is model and len(created) == 1  # loaded once


def test_get_embedder_keeps_existing_normalize(monkeypatch):
    monkeypatch.delenv("REFLEX_EMBED_MODEL", raising=False)
    created, Normalize = _fake_st(monkeypatch, with_normalize=True)
    model = bq.get_embedder()
    assert model.name == bq.DEFAULT_EMBED_MODEL
    assert sum(isinstance(m, Normalize) for m in model.modules) == 1
    assert len(model.modules) == 3


# ------------------------------------------------------------------------------ sidecar
def test_sync_index_writes_sidecar_with_current_model(tmp_path, monkeypatch):
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    paths = _paths(tmp_path)
    _seed(paths)
    report = sync_index(paths, embed=embed_new)
    assert report["model"] == "paraphrase-multilingual-minilm-l12-v2"
    assert report["model_problem"] is None
    meta = json.loads(meta_path(paths.index).read_text(encoding="utf-8"))
    assert meta == {"embed_model": "paraphrase-multilingual-minilm-l12-v2", "dim": EMBED_DIM}
    assert meta_path(paths.index) == paths.root / "brain_index.meta.json"
    assert index_model_problem(paths.index, 5) is None
    # same model, added nodes -> fine, sidecar unchanged
    node_path(paths.nodes, "extra").write_text(json.dumps({"id": "extra", "content": "x"}), encoding="utf-8")
    assert sync_index(paths, embed=embed_new)["added"] == 1
    assert index_model(paths.index) == "paraphrase-multilingual-minilm-l12-v2"


def test_empty_index_has_no_model_problem(tmp_path, monkeypatch):
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    paths = _paths(tmp_path)
    assert index_model_problem(paths.index, 0) is None
    assert sync_index(paths, embed=embed_new)["added"] == 0  # no nodes, nothing raised


def test_mismatch_refuses_to_add(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    node_path(paths.nodes, "new_node").write_text(json.dumps({"id": "new_node", "content": "nuevo"}), encoding="utf-8")
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    before = paths.index.read_bytes()
    with pytest.raises(ValueError, match="--rebuild") as exc:
        sync_index(paths, embed=embed_new)
    assert "all-minilm-l6-v2" in str(exc.value) and "paraphrase-multilingual-minilm-l12-v2" in str(exc.value)
    assert paths.index.read_bytes() == before  # untouched
    assert index_model(paths.index) == "all-minilm-l6-v2"


def test_legacy_index_without_sidecar_refuses(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    meta_path(paths.index).unlink()  # index + map built before model tracking
    assert index_model(paths.index) is None
    monkeypatch.setenv("REFLEX_EMBED_MODEL", OLD_MODEL)  # even with the "same" model: unknown provenance
    with pytest.raises(ValueError, match="--rebuild") as exc:
        sync_index(paths, embed=embed_old)
    assert "unrecorded" in str(exc.value)
    assert not meta_path(paths.index).exists()


def test_dry_run_reports_problem_without_raising(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    report = sync_index(paths, embed=embed_new, dry_run=True)
    assert report["dry_run"] is True
    assert report["model_problem"] and "--rebuild" in report["model_problem"]
    assert index_model(paths.index) == "all-minilm-l6-v2"


def test_rebuild_reembeds_all_nodes_and_fixes_sidecar(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    node_path(paths.nodes, "concept_4").unlink()  # stale entry must disappear too
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)

    report = sync_index(paths, embed=embed_new, rebuild=True, batch_size=2)
    assert report["rebuild"] is True and report["indexed_before"] == 5
    assert report["added"] == 4 and report["indexed_after"] == 4 and report["removed"] == 0
    index, ids = load_index(paths)
    assert sorted(ids) == [f"concept_{i}" for i in range(4)] and index.ntotal == 4
    for i in range(4):
        vec = index.reconstruct(ids.index(f"concept_{i}"))
        np.testing.assert_allclose(vec, embed_new([_text(i)])[0], rtol=1e-6)
        assert not np.allclose(vec, embed_old([_text(i)])[0])
        assert abs(np.linalg.norm(vec) - 1) < 1e-5
    assert index_model(paths.index) == "paraphrase-multilingual-minilm-l12-v2"
    report = sync_index(paths, embed=embed_new)  # now accepted
    assert report["model_problem"] is None and report["added"] == 0


def test_rebuild_fixes_legacy_index(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    meta_path(paths.index).unlink()
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    sync_index(paths, embed=embed_new, rebuild=True)
    assert audit(paths)["model_problem"] is None


def test_rebuild_dry_run_changes_nothing(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    before = paths.index.read_bytes()
    report = sync_index(paths, embed=embed_new, rebuild=True, dry_run=True)
    assert report["added"] == 5 and report["dry_run"]
    assert paths.index.read_bytes() == before and index_model(paths.index) == "all-minilm-l6-v2"


def test_audit_shows_index_model_and_problem(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    report = audit(paths)
    assert report["index_model"] == "all-minilm-l6-v2" and report["model_problem"] is None
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    report = audit(paths)
    assert report["index_model"] == "all-minilm-l6-v2"
    assert "--rebuild" in report["model_problem"]
    meta_path(paths.index).unlink()
    report = audit(paths)
    assert report["index_model"] is None and "unrecorded" in report["model_problem"]


# ------------------------------------------------------------------------------ daemon
def test_daemon_faiss_manager_refuses_mismatched_index(tmp_path, monkeypatch):
    import continual_brain.daemon.processor as proc

    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    assert proc.FAISSManager(paths.index, paths.map).index.ntotal == 5  # same model loads
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    with pytest.raises(ValueError, match="--rebuild"):
        proc.FAISSManager(paths.index, paths.map)
    meta_path(paths.index).unlink()
    monkeypatch.setenv("REFLEX_EMBED_MODEL", OLD_MODEL)
    with pytest.raises(ValueError, match="unrecorded"):
        proc.FAISSManager(paths.index, paths.map)


def test_merge_and_save_two_holders_keep_all_vectors(tmp_path, monkeypatch):
    import continual_brain.daemon.processor as proc

    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    paths = _paths(tmp_path)
    a = proc.FAISSManager(paths.index, paths.map)
    b = proc.FAISSManager(paths.index, paths.map)  # both loaded the same (empty) state
    for nid in ("a1", "a2"):
        a.add(nid, embed_new([nid])[0])
    for nid in ("b1", "b2", "b3"):
        b.add(nid, embed_new([nid])[0])
    a.save()
    b.save()  # must merge a1/a2 from disk instead of overwriting them
    index, ids = load_index(paths)
    assert sorted(ids) == ["a1", "a2", "b1", "b2", "b3"] and index.ntotal == 5
    for nid in ids:
        np.testing.assert_allclose(index.reconstruct(ids.index(nid)), embed_new([nid])[0], rtol=1e-6)
    assert sorted(b.id_map) == sorted(ids)  # holder updated in place
    a.add("a3", embed_new(["a3"])[0])
    a.save()
    _, ids = load_index(paths)
    assert sorted(ids) == ["a1", "a2", "a3", "b1", "b2", "b3"]
    assert index_model(paths.index) == "paraphrase-multilingual-minilm-l12-v2"


def test_merge_and_save_generic_holder(tmp_path, monkeypatch):
    import faiss

    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    paths = _paths(tmp_path)
    _seed(paths, 3)
    sync_index(paths, embed=embed_new)

    class Holder:
        index = faiss.IndexFlatIP(EMBED_DIM)
        id_map: list = []

    holder = Holder()
    holder.index.add(embed_new(["only mine"]))
    holder.id_map = ["mine"]
    merge_and_save(holder, paths)
    _, ids = load_index(paths)
    assert sorted(ids) == ["concept_0", "concept_1", "concept_2", "mine"]


def test_daemon_batch_uses_shared_embedder(tmp_path, monkeypatch):
    import continual_brain.daemon.processor as proc

    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    paths = _paths(tmp_path)
    monkeypatch.setattr(proc, "NODES_DIR", paths.nodes)
    monkeypatch.setattr(proc, "EDGES_DIR", paths.edges)
    calls = []

    def shared():
        calls.append(1)
        return FakeModel(embed_new)

    monkeypatch.setattr(bq, "get_embedder", shared)

    class Extractor:
        def extract(self, text):
            return []

    processor = proc.MessageProcessor(
        Extractor(), proc.NodeWriter(), proc.EdgeWriter(),
        proc.FAISSManager(paths.index, paths.map), proc.BatchEmbedder(batch_size=10),
    )
    results = processor.process_batch(
        [{"id": i, "role": "user", "content": f"mensaje {i}"} for i in (1, 2, 3)]
    )
    assert all("error" not in r for r in results)
    assert calls  # went through the shared get_embedder
    index, ids = load_index(paths)
    assert sorted(ids) == ["msg_1", "msg_2", "msg_3"]
    assert index_model(paths.index) == "paraphrase-multilingual-minilm-l12-v2"


# ------------------------------------------------------------------------------ continual querier
async def test_continual_generation_includes_model(tmp_path, monkeypatch):
    from continual_brain.core.models import Memory
    from continual_brain.core.store import SQLiteStore
    from continual_brain.query.continual_querier import ContinualFAISSManager, ContinualQuerier

    monkeypatch.setattr("continual_brain.query.continual_querier.get_embedder", lambda: FakeModel(embed_new))
    store = SQLiteStore(str(tmp_path / "t.db"))
    await store.initialize()
    try:
        await store.upsert_memory(Memory(id="m1", content="hola mundo"))
        q = ContinualQuerier(store, ContinualFAISSManager(tmp_path / "v.faiss"))
        monkeypatch.delenv("REFLEX_EMBED_MODEL", raising=False)
        await q._ensure_index()
        assert q.faiss.generation[2] == bq.DEFAULT_EMBED_MODEL
        first = q.faiss.index
        await q._ensure_index()
        assert q.faiss.index is first  # unchanged generation -> no rebuild
        monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
        await q._ensure_index()
        assert q.faiss.generation[2] == NEW_MODEL and q.faiss.index is not first
    finally:
        await store.close()


# ------------------------------------------------------------------------------ CLI
def test_cli_sync_index_mismatch_exits_2_and_rebuild_succeeds(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from continual_brain.cli.main import app

    paths = _paths(tmp_path)
    _build_with_old_model(paths, monkeypatch)
    data_dir = str(paths.root.parent)
    monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
    monkeypatch.setattr(bq, "get_embedder", lambda: FakeModel(embed_new))
    monkeypatch.setenv("COLUMNS", "200")
    runner = CliRunner()

    result = runner.invoke(app, ["graph", "sync-index", "--data-dir", data_dir])
    assert result.exit_code == 2, result.output
    assert "--rebuild" in result.output and "Traceback" not in result.output
    assert index_model(paths.index) == "all-minilm-l6-v2"

    result = runner.invoke(app, ["graph", "audit", "--data-dir", data_dir])
    assert result.exit_code == 0 and "model_problem" in result.output and "--rebuild" in result.output

    result = runner.invoke(app, ["graph", "sync-index", "--data-dir", data_dir, "--rebuild"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["rebuild"] is True and report["added"] == 5
    assert index_model(paths.index) == "paraphrase-multilingual-minilm-l12-v2"
    index, ids = load_index(paths)
    np.testing.assert_allclose(index.reconstruct(ids.index("concept_0")), embed_new([_text(0)])[0], rtol=1e-6)

    result = runner.invoke(app, ["graph", "sync-index", "--data-dir", data_dir])
    assert result.exit_code == 0 and json.loads(result.output)["model_problem"] is None


# ------------------------------------------------------------------------------ MCP status
async def test_reflex_status_embedding_block(tmp_path, monkeypatch):
    from continual_brain.core.store import SQLiteStore
    from continual_brain.mcp import server as m

    store = SQLiteStore(str(tmp_path / "s.db"))
    await store.initialize()
    monkeypatch.setattr(m, "_store", store)
    monkeypatch.setattr(m, "_initialized", True)
    monkeypatch.setattr(m, "_querier", None)
    monkeypatch.setattr(m, "_scheduler", None)
    monkeypatch.setenv("REFLEX_DATA_DIR", str(tmp_path))
    for var in ("REFLEX_FAISS_PATH", "REFLEX_BRAIN_FAISS"):
        monkeypatch.delenv(var, raising=False)

    async def status():
        result = await m.call_tool("reflex_status", {})
        assert result.isError is False, result.content
        return json.loads(result.content[0].text)["embedding"]

    try:
        monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
        emb = await status()  # no graph index yet
        assert emb == {"model": NEW_MODEL, "model_id": "paraphrase-multilingual-minilm-l12-v2",
                       "graph_index_model": None, "problem": None}

        paths = BrainPaths(tmp_path / "brain")
        paths.ensure()
        monkeypatch.setenv("REFLEX_EMBED_MODEL", OLD_MODEL)
        _seed(paths)
        sync_index(paths, embed=embed_old)
        monkeypatch.setenv("REFLEX_EMBED_MODEL", NEW_MODEL)
        emb = await status()
        assert emb["graph_index_model"] == "all-minilm-l6-v2" and "--rebuild" in emb["problem"]

        sync_index(paths, embed=embed_new, rebuild=True)
        emb = await status()
        assert emb["graph_index_model"] == "paraphrase-multilingual-minilm-l12-v2" and emb["problem"] is None
        assert bq._embedder is None  # status never loads a model
    finally:
        await store.close()
