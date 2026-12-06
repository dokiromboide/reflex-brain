# Reflex Brain

**Continual learning brain for AI agents** — lessons, skills, and memories with evidence-based refinement, rollback, and GraphRAG retrieval.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)]()

## Overview

Reflex Brain is an **agent-agnostic, continual learning memory system** that gives AI agents the ability to:

- **Learn continuously** from interactions — extract lessons, skills, and memories with evidence
- **Refine knowledge** through evidence-based updates (`/refine` equivalent) with full audit trail
- **Rollback safely** — snapshot-based versioning with one-click revert
- **Retrieve intelligently** — GraphRAG + continual memory hybrid queries with quality filtering
- **Run anywhere** — MCP server for Hermes/Claude Code/Codex, or as standalone library

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      AGENT LAYER                            │
│  Hermes │ Claude Code │ Codex │ OpenInterpreter │ Custom   │
└────────────────────────────┬────────────────────────────────┘
                             │ MCP / Python API
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    REFLEX BRAIN CORE                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │  Lessons    │  │  Skills     │  │  Memories   │          │
│  │  (versioned)│  │  (executable)│  │  (episodic) │          │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘          │
│         │                │                │                  │
│         └────────────────┼────────────────┘                  │
│                          ▼                                   │
│              ┌──────────────────────┐                        │
│              │  Refinement Engine   │  ← Evidence-based      │
│              │  (propose/validate/  │     updates + rollback │
│              │   apply/rollback)    │                        │
│              └──────────┬───────────┘                        │
│                         │                                    │
│              ┌──────────▼───────────┐                        │
│              │  Snapshot Store      │                        │
│              │  (full checkpoints)  │                        │
│              └──────────────────────┘                        │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Lessons** | Versioned knowledge units with evidence, confidence scores, and semantic clusters |
| **Skills** | Executable capabilities (Python/JS) with interfaces, tests, and versioning |
| **Memories** | Episodic memories with importance decay and temporal context |
| **Refinement Engine** | Proposes, validates, and applies updates based on evidence weight |
| **Snapshots** | Full state checkpoints for safe rollback |
| **Hybrid Querier** | Combines GraphRAG (conversations) + Continual (lessons/skills/memories) |
| **Quality Filtering** | Penalizes tool outputs, boosts substantial content, prioritizes high-value types |
| **MCP Server** | Thin wrapper exposing `reflex_*` tools over stdio |
| **Daemon** | Background processor for passive capture + continuous embedding |

## Installation

```bash
# From PyPI (when published)
pip install reflex-brain

# From source
git clone https://github.com/dokiromboide/reflex-brain.git
cd reflex-brain
pip install -e ".[dev]"
```

## Quickstart

### As MCP Server (Hermes, Claude Code, Codex)

```yaml
# config.yaml
mcp_servers:
  reflex-brain:
    command: "python"
    args: ["-m", "continual_brain.mcp.server"]
    env:
      HF_HUB_OFFLINE: "1"
      REFLEX_DB_PATH: "~/reflex-brain/continual.db"
      REFLEX_FAISS_PATH: "~/reflex-brain/"
```

Restart your agent — tools available: `reflex_query`, `reflex_propose_lesson`, `reflex_apply_refinement`, `reflex_rollback`, `reflex_snapshot`.

### As Python Library

```python
from continual_brain import ReflexBrain

brain = ReflexBrain(db_path="continual.db")

# Query (GraphRAG + Continual hybrid)
results = brain.query("DIAN facturación electrónica", top_k=5)

# Propose a lesson from recent session
proposal = brain.propose_lesson("DIAN compliance", session_id="sess_123")

# Apply with evidence threshold
brain.apply_refinement(proposal, auto_apply=True)

# Rollback if needed
brain.rollback(refinement_id="ref_abc")
```

### Run Daemon (Background Processing)

```bash
# Foreground
reflex-brain daemon --poll-interval 3 --batch-size 50

# Background service
reflex-brain daemon --daemonize
```

## Keeping the Graph Index Complete

The daemon adds conversation messages and their entities to the GraphRAG graph
(`<data-dir>/brain`). Two commands keep its vector index in step with the node files:

```bash
# Embed nodes missing from brain_index.faiss, drop entries whose node file is gone
reflex-brain graph sync-index            # add --dry-run to only count

# Read-only report: dangling edges, isolated nodes, index gaps
reflex-brain graph audit
```

Existing vectors are kept, never re-embedded. `--data-dir` defaults to `REFLEX_DATA_DIR`,
the same folder the MCP server reads. Back up `brain/` before the first run. Hermes skills are
not added to the graph: hermes-skill-search and the skill router already index them.

A fresh clone starts with an empty graph: nodes, edges and indexes are local data, never part
of the repository.

### Embedding model

The default model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (50+ languages,
384 dimensions). Vectors are always L2-normalised. `brain/brain_index.meta.json` records which
model built the graph index; `sync-index`, the daemon and `reflex_status` refuse or warn when it
differs from the model in use, because vectors of two models must never share an index.

Upgrading an existing installation (index built with the previous default, `all-MiniLM-L6-v2`):

```bash
# 1. stop the daemon and the MCP server; back up <data-dir>/brain
# 2. re-embed every graph node with the new model
reflex-brain graph sync-index --rebuild
# 3. rebuild topic clusters (their centroids come from the old vectors)
reflex-brain topics build
# 4. restart; the lessons/memories index rebuilds itself on the next query
```

Set the same `REFLEX_EMBED_MODEL` (name or local path) for the MCP server, daemon and CLI. To
keep the previous model instead, set `REFLEX_EMBED_MODEL=all-MiniLM-L6-v2` everywhere.

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `REFLEX_DB_PATH` | `./continual.db` | SQLite database path |
| `REFLEX_FAISS_PATH` | `./` | FAISS index directory |
| `HF_HUB_OFFLINE` | `0` | Set `1` to disable HF Hub requests |
| `REFLEX_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Sentence transformer model (name or local path); same value in every process |
| `REFLEX_BRAND_TERMS` | (empty) | Comma-separated brand names tagged as `BRAND` entities (kept out of the code) |

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check .

# Type check
mypy continual_brain

# Pre-commit
pre-commit install
```

## Project Structure

```
reflex-brain/
├── continual_brain/
│   ├── core/           # Models, Store, RefinementEngine, Evidence
│   ├── query/          # BrainQuerier, ContinualQuerier, HybridQuerier
│   ├── daemon/         # Processor, Extractor, Embedder
│   ├── mcp/            # Thin MCP server wrapper
│   └── cli/            # CLI entry points
├── tests/
│   ├── unit/           # Unit tests
│   └── integration/    # Integration tests
└── pyproject.toml
```

## License

MIT

## Related

- [Hermes Agent](https://github.com/NousResearch/hermes-agent) — AI agent with Brain MCP
- [Prime Intellect Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) — Inspiration for Continual Harness
- [Open Interpreter](https://github.com/openinterpreter/openinterpreter) — Agent harness for open models