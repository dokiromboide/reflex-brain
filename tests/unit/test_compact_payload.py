import json

from continual_brain.mcp.server import compact_query_payload
from continual_brain.query.hybrid_querier import HybridQuerier, HybridQueryResult


def _results(n=4, size=5000, related=30):
    return [HybridQueryResult("knowledge", "concept", "x" * size, f"t{i}", 1.0 - i / 10, .5,
                              {"node_id": f"n{i}", "related_nodes": [(f"r{j}", "c", "l", "rel") for j in range(related)]})
            for i in range(n)]


def _fmt(results):
    return HybridQuerier.format_results(None, results)


def _clear(monkeypatch):
    for key in ("REFLEX_MAX_RESULT_CHARS", "REFLEX_MAX_RESPONSE_CHARS", "REFLEX_COMPACT_RESULTS"):
        monkeypatch.delenv(key, raising=False)


def test_defaults_are_unchanged(monkeypatch):
    _clear(monkeypatch)
    payload = compact_query_payload(_results(), _fmt)
    assert set(payload) == {"results", "context"}
    assert len(payload["results"]) == 4
    assert all(len(r["content"]) == 5000 and len(r["metadata"]["related_nodes"]) == 30 for r in payload["results"])


def test_per_result_cap_and_related_nodes(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("REFLEX_MAX_RESULT_CHARS", "300")
    payload = compact_query_payload(_results(), _fmt)
    for row in payload["results"]:
        assert len(row["content"]) == 300 and row["content"].endswith("…")
        assert len(row["metadata"]["related_nodes"]) == 10 and row["metadata"]["related_nodes_total"] == 30


def test_compact_drops_duplicated_content(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("REFLEX_COMPACT_RESULTS", "1")
    payload = compact_query_payload(_results(size=50), _fmt)
    assert all("content" not in row for row in payload["results"])
    assert "x" * 50 in payload["context"]


def test_total_cap_drops_lowest_ranked_then_clips(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("REFLEX_MAX_RESPONSE_CHARS", "4000")
    payload = compact_query_payload(_results(size=1000, related=0), _fmt)
    assert payload["truncated"] is True
    assert len(json.dumps(payload, ensure_ascii=False)) <= 4000
    assert [r["title"] for r in payload["results"]] == ["t0"][:len(payload["results"])]
    monkeypatch.setenv("REFLEX_MAX_RESPONSE_CHARS", "1500")
    payload = compact_query_payload(_results(n=1, size=20000, related=0), _fmt)
    assert payload["truncated"] is True and payload["context"].endswith("…")
    assert len(json.dumps(payload, ensure_ascii=False)) <= 1500


def test_full_detail_bypasses_all_caps(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("REFLEX_MAX_RESULT_CHARS", "300")
    monkeypatch.setenv("REFLEX_MAX_RESPONSE_CHARS", "1500")
    monkeypatch.setenv("REFLEX_COMPACT_RESULTS", "1")
    text = "".join(chr(0x41 + i % 26) for i in range(30000)) + " ñ fin"
    item = HybridQueryResult("memory", "memory", text, "m", 1.0, .5, {"related_nodes": list(range(30))})
    payload = compact_query_payload([item] * 3, _fmt, full=True)
    assert payload["detail"] == "full" and "truncated" not in payload
    assert [r["content"] for r in payload["results"]] == [text] * 3
    assert len(payload["results"][0]["metadata"]["related_nodes"]) == 30


async def test_query_schema_accepts_detail_and_large_top_k():
    import jsonschema
    from continual_brain.mcp import server as m
    schema = {t.name: t.inputSchema for t in await m.list_tools()}["reflex_query"]
    jsonschema.validate({"query": "x", "detail": "full", "top_k": 100}, schema)
    for bad in ({"query": "x", "detail": "huge"}, {"query": "x", "top_k": 101}):
        try:
            jsonschema.validate(bad, schema)
        except jsonschema.ValidationError:
            continue
        raise AssertionError(bad)
