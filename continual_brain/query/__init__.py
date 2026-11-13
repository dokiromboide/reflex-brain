"""
Query Package - Hybrid queriers for GraphRAG + Continual memory.

Exports resolve lazily (PEP 562): importing a submodule such as
``continual_brain.query.edge_index`` no longer pulls in the whole package, which also
breaks the old ``query -> core -> refinement -> query`` import cycle.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "BrainQuerier": "continual_brain.query.brain_querier",
    "FAISSManager": "continual_brain.query.brain_querier",
    "combined_node_score": "continual_brain.query.brain_querier",
    "content_quality_score": "continual_brain.query.brain_querier",
    "ContinualFAISSManager": "continual_brain.query.continual_querier",
    "ContinualQuerier": "continual_brain.query.continual_querier",
    "HybridQuerier": "continual_brain.query.hybrid_querier",
    "HybridQueryResult": "continual_brain.query.hybrid_querier",
    "EdgeIndex": "continual_brain.query.edge_index",
}

__all__ = [
    "BrainQuerier", "FAISSManager", "content_quality_score", "combined_node_score",
    "ContinualQuerier", "ContinualFAISSManager",
    "HybridQuerier", "HybridQueryResult", "EdgeIndex",
]


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
