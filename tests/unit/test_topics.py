"""Topic clusters: builder, runtime index, reflex_topic/reflex_topics and cluster-on-write."""
import json
from pathlib import Path

import numpy as np
import pytest

from continual_brain.core.models import Lesson, LessonStatus, Memory
from continual_brain.core.store import SQLiteStore
from continual_brain.topics import build, service
from continual_brain.topics.index import TopicIndex

DIM = 384


def unit(axis, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros(DIM, dtype=np.float32)
    v[axis] = 1.0
    v += rng.normal(0, noise, DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def make_inputs():
    """Three curated topics (axes 0/1/2), transcripts, entities, junk preferences and lessons."""
    ids, vecs, nodes, edges = [], [], {}, []

    def add(node_id, ntype, label, text, axis, noise=0.02, tier=None, legacy=None, community=None):
        ids.append(node_id)
        vecs.append(unit(axis, noise, seed=len(ids)))
        nodes[node_id] = {"type": ntype, "label": label, "legacy_id": legacy or node_id, "text": text,
                          "community": community,
                          "tier": tier or build.classify_tier(node_id, {"type": ntype, "properties": {}})}

    for i in range(8):
        add(f"proyecto_{i}", "concept", f"Personaje regla {i}", f"Personaje Vex proyecto mundo Mundox regla {i}", 0,
            community="Cluster_0")
    for i in range(8):
        add(f"pago_{i}", "concept", f"Pagos cobro {i}", f"Pagos Wallet cobros Pais pago {i}", 1)
    for i in range(6):
        add(f"err_{i}", "error_lesson", f"Error {i}", f"error leccion fallo causa {i}", 2)
    for i in range(5):
        add(f"msg_nov_{i}", "message", f"msg {i}", f"hablamos de Personaje y el proyecto, parte {i} " * 3, 0, noise=0.02)
    add("msg_tool", "message", "tool", 'Traceback (most recent call last): {"exit_code": 1}', 0)
    add("ent_personaje", "entity_person", "Personaje", "Personaje", 5)
    add("pref_basura_1", "preference", "x", "x", 4, tier="noise")
    for i in range(5):
        edges.append((f"msg_nov_{i}", "ent_personaje", "MENTIONS"))
    edges.append(("proyecto_0", "proyecto_1", "es_amigo_de"))
    edges.append(("err_0", "proyecto_2", "afecta"))
    lessons = [{"id": "lesson_n0", "title": "Narrativa", "content": "Personaje regla 0", "status": "ACCEPTED",
                "evidence": json.dumps([{"source": "graphrag_node:proyecto_0"}]), "cluster_id": "Cluster_0"},
               {"id": "lesson_free", "title": "Cobro", "content": "Pagos", "status": "ACCEPTED",
                "evidence": "[]", "cluster_id": None}]
    return {"ids": ids, "vectors": np.stack(vecs), "nodes": nodes, "edges": edges, "lessons": lessons,
            "memories": [], "old_labels": {"Cluster_0": "Narrativa/Proyecto"}}


def fake_embed(texts):
    out = []
    for t in texts:
        low = t.lower()
        out.append(unit(0) if ("personaje" in low or "proyecto" in low) else unit(1) if "pagos" in low else unit(2))
    return np.stack(out)


@pytest.fixture(scope="module")
def sidecar():
    sc = build.build_clusters(make_inputs(), params={"seeds": 2, "single_child_max": 10},
                              embed=fake_embed, log=lambda *a: None)
    # Labels normally come from Gemini/keywords; pin the novel's parent label for resolution tests.
    parent = sc["clusters"][sc["nodes"]["proyecto_0"][0]]["parent"]
    sc["clusters"][parent].update(label="Proyecto", aliases=["mundox", "personaje"])
    build.relabel_paths(sc)
    return sc


def test_builder_tiers_and_assignments(sidecar):
    nodes = sidecar["nodes"]
    assert nodes["pref_basura_1"][0] == build.NOISE_ID           # junk preference -> ruido
    assert nodes["msg_tool"][0] == build.NOISE_ID                 # tool output -> ruido
    proyecto_cluster = nodes["proyecto_0"][0]
    assert all(nodes[f"proyecto_{i}"][0] in sidecar["clusters"] for i in range(8))
    assert nodes["msg_nov_0"][1] == "t" and nodes["msg_nov_0"][0] == proyecto_cluster
    assert nodes["ent_personaje"][0] == proyecto_cluster                 # propagated over MENTIONS
    assert sidecar["lessons"]["lesson_n0"] == proyecto_cluster       # inherits its source node
    assert sidecar["lessons"]["lesson_free"] == nodes["pago_0"][0]  # nearest centroid
    assert sidecar["lesson_nodes"]["lesson_n0"] == "proyecto_0"
    q = sidecar["quality"]
    assert q["parents"] >= 2 and q["children"] >= q["parents"] and "modularity_parent" in q
    assert sidecar["member_vectors"]["ids"]
    leaf = sidecar["clusters"][proyecto_cluster]
    assert leaf["kind"] == "topic" and leaf["parent"] in sidecar["clusters"] and len(leaf["centroid"]) == DIM


def write(tmp_path, sc):
    path = tmp_path / "brain" / "clusters.json"
    build.write_sidecar(sc, path)
    return path


def test_index_resolution(tmp_path, sidecar):
    index = TopicIndex(write(tmp_path, sidecar))
    proyecto = sidecar["nodes"]["proyecto_0"][0]
    res = index.resolve("el proyecto")
    assert proyecto in res["clusters"] and res["matches"][0]["how"] in ("label", "exact")
    assert "err_0" in {m[0] for m in index.graph_members(res)}       # cluster member or one-hop edge
    assert index.resolve(proyecto)["clusters"] == [proyecto]            # cluster id
    errs = index.resolve("errores guardados")
    assert errs["facets"] == ["f_errores"] and not errs["clusters"]
    members = index.graph_members(errs)
    assert {m[0] for m in members} == {f"err_{i}" for i in range(6)}
    by_vec = index.resolve("algo sin etiqueta xyz", query_vec=unit(1))
    assert sidecar["nodes"]["pago_0"][0] in by_vec["clusters"]
    assert index.nearest(unit(1))[0] == sidecar["nodes"]["pago_0"][0]
    assert index.resolve("zzzz qqqq")["clusters"] == []
    listing = index.topics()
    assert any(t["id"] == "f_errores" for t in listing) and any(t["id"] == "ruido" for t in listing)


def test_missing_sidecar_is_graceful(tmp_path):
    index = TopicIndex(tmp_path / "nope.json")
    assert not index.available and index.topics() == [] and index.nearest(unit(0)) == (None, 0.0)
    assert service.topics_payload(index)["available"] is False


@pytest.fixture
async def store(tmp_path):
    s = SQLiteStore(str(tmp_path / "continual.db"))
    await s.initialize()
    yield s
    await s.close()


def write_nodes(tmp_path, inputs):
    from continual_brain.query.brain_querier import node_path
    nodes_dir = tmp_path / "brain" / "nodes"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    for node_id, n in inputs["nodes"].items():
        node_path(nodes_dir, node_id).write_text(json.dumps(
            {"id": node_id, "type": n["type"], "label": n["label"], "content": n["text"], "properties": {}}),
            encoding="utf-8")


async def test_topic_payload_pagination_dedup_and_caps(tmp_path, sidecar, store, monkeypatch):
    monkeypatch.setattr(service, "_embed_one", lambda text: fake_embed([text])[0])
    write_nodes(tmp_path, make_inputs())
    index = TopicIndex(write(tmp_path, sidecar))
    await store.upsert_lesson(Lesson(id="lesson_n0", title="Narrativa", content="Personaje regla 0",
                                     evidence=[{"source": "graphrag_node:proyecto_0"}], status=LessonStatus.ACCEPTED))
    await store.upsert_lesson(Lesson(id="lesson_dup", title="Personaje regla 3", content="Personaje Vex proyecto mundo Mundox regla 3",
                                     evidence=[], status=LessonStatus.ACCEPTED, cluster_id=sidecar["nodes"]["proyecto_3"][0]))
    await store.upsert_memory(Memory(content="Recordar: Personaje nunca usa magia de fuego", importance=0.9))
    monkeypatch.delenv("REFLEX_MAX_RESPONSE_CHARS", raising=False)
    first = await service.topic_payload({"topic": "proyecto", "page_size": 5, "detail": "full"}, index, store)
    assert first["available"]["graph"] == 9 and first["available"]["conversations"] == 5  # 8 + err_0 via edge
    assert first["total"] == 9 + 1                                   # 9 nodes + memory; lessons merged/deduped
    assert first["items"][0]["source"] == "memory"
    assert first["next_page"] == 2 and first["pages"] == 2
    second = await service.topic_payload({"topic": "proyecto", "page": 2, "page_size": 5, "detail": "full"}, index, store)
    assert second["next_page"] is None
    ids = [i["id"] for i in first["items"] + second["items"]]
    assert len(ids) == len(set(ids)) == 10
    node0 = next(i for i in first["items"] + second["items"] if i["id"] == "proyecto_0")
    assert "lesson_n0" in node0["also_stored_as"]
    assert first["duplicates_removed"] == 1 and first["not_included"]["conversations"] == 5
    with_conv = await service.topic_payload({"topic": "proyecto", "include": ["conversations"], "page_size": 200},
                                            index, store)
    assert with_conv["total"] == 5 and all(i["source"] == "conversation" for i in with_conv["items"])
    monkeypatch.setenv("REFLEX_MAX_RESPONSE_CHARS", "1500")
    capped = await service.topic_payload({"topic": "proyecto", "page_size": 50}, index, store)
    assert len(json.dumps(capped, ensure_ascii=False)) <= 1500
    if capped.get("truncated"):
        rest = await service.topic_payload({"topic": "proyecto", "page_size": 50, "offset": capped["next_offset"]},
                                           index, store)
        assert rest["items"][0]["id"] not in {i["id"] for i in capped["items"]}


async def test_not_built_raises_clear_error(tmp_path, store):
    with pytest.raises(ValueError, match="topics build"):
        await service.topic_payload({"topic": "x"}, TopicIndex(tmp_path / "missing.json"), store)


async def test_mcp_tools_and_cluster_on_write(tmp_path, sidecar, monkeypatch):
    from continual_brain.mcp import server
    monkeypatch.setenv("REFLEX_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_embed_one", lambda text: fake_embed([text])[0])
    write_nodes(tmp_path, make_inputs())
    write(tmp_path, sidecar)
    monkeypatch.setattr(server, "_store", None)
    monkeypatch.setattr(server, "_initialized", False)
    names = {t.name: t for t in await server.list_tools()}
    assert {"reflex_topic", "reflex_topics"} <= set(names)
    assert names["reflex_topic"].inputSchema["properties"]["page_size"]["maximum"] == 200
    bad = await server.call_tool("reflex_topic", {"topic": "x", "page_size": 500})
    assert bad.isError
    remembered = json.loads((await server.call_tool("reflex_remember", {"content": "Pagos cobra 2%"})).content[0].text)
    assert remembered["memory"]["cluster_id"] == sidecar["nodes"]["pago_0"][0]
    listed = json.loads((await server.call_tool("reflex_topics", {})).content[0].text)
    assert listed["available"] and listed["topics"]
    got = json.loads((await server.call_tool("reflex_topic", {"topic": "Pagos cobros", "detail": "full"})).content[0].text)
    assert any(i["source"] == "memory" for i in got["items"])
    status = json.loads((await server.call_tool("reflex_status", {})).content[0].text)
    assert status["topics"]["available"] is True
    await server._get_store().close()
    monkeypatch.setattr(server, "_store", None)


def test_apply_db_assignments(tmp_path, sidecar):
    import sqlite3
    db = tmp_path / "c.db"
    con = sqlite3.connect(db)
    con.execute("create table lessons (id text primary key, cluster_id text)")
    con.execute("create table memories (id text primary key, cluster_id text)")
    con.execute("insert into lessons values ('lesson_n0', 'Cluster_0')")
    con.commit()
    con.close()
    assert build.apply_db_assignments(db, sidecar)["lessons_updated"] == 1
    con = sqlite3.connect(db)
    assert con.execute("select cluster_id from lessons").fetchone()[0] == sidecar["lessons"]["lesson_n0"]
    con.close()
