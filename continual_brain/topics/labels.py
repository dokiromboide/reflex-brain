"""Cluster labelling: TF-IDF keywords (offline) and optional short Spanish labels from Gemini.

Only keywords and scrubbed member *titles* are sent to Gemini (never node bodies), and only when
an API key is configured explicitly. Every failure falls back to keyword labels.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from continual_brain.topics.text import scrub, tokens

logger = logging.getLogger(__name__)


def keywords(docs_by_cluster: dict[str, list[str]], top: int = 12) -> dict[str, list[str]]:
    """Distinctive tokens per cluster: tf (in cluster) x idf (across clusters)."""
    tf = {cid: Counter(tok for doc in docs for tok in set(tokens(doc))) for cid, docs in docs_by_cluster.items()}
    df = Counter(tok for counts in tf.values() for tok in counts)
    n = max(len(tf), 1)
    out = {}
    for cid, counts in tf.items():
        size = max(len(docs_by_cluster[cid]), 1)
        scored = sorted(((c / size) * math.log(1 + n / df[tok]), tok) for tok, c in counts.items() if c >= 1)
        out[cid] = [tok for _, tok in sorted(scored, reverse=True)[:top]]
    return out


def keyword_label(words: list[str], fallback: str) -> str:
    return " / ".join(w.capitalize() for w in words[:3]) or fallback


def read_env_key(name: str = "GEMINI_API_KEY", env_file: str | None = None) -> str | None:
    if os.getenv(name):
        return os.getenv(name)
    for path in filter(None, [env_file, os.getenv("REFLEX_GEMINI_ENV_FILE")]):
        try:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                match = re.match(rf"\s*{name}\s*=\s*['\"]?([^'\"\s#]+)", line)
                if match:
                    return match.group(1)
        except OSError:
            continue
    return None


class GeminiLabeler:
    """Minimal Gemini generateContent client (httpx), JSON-mode responses."""

    def __init__(self, api_key: str, model: str = "gemini-flash-lite-latest", timeout: float = 90.0,
                 fallbacks: tuple[str, ...] = ("gemini-3.8-flash", "gemini-flash-latest")):
        self.api_key, self.timeout = api_key, timeout
        self.models = [model, *[m for m in fallbacks if m != model]]

    def _call(self, prompt: str) -> dict:
        import httpx

        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}}
        last = None
        for attempt in range(6):
            model = self.models[attempt % len(self.models)]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                resp = httpx.post(url, params={"key": self.api_key}, json=body, timeout=self.timeout)
                if resp.status_code in (404, 429, 500, 503):
                    last = RuntimeError(f"HTTP {resp.status_code} ({model})")
                    time.sleep(3 * (attempt + 1))
                    continue
                resp.raise_for_status()
                parts = resp.json()["candidates"][0]["content"]["parts"]
                text = "".join(part.get("text", "") for part in parts)
                return json.loads(text)
            except Exception as exc:  # network, JSON, schema: retry then give up
                last = exc
                time.sleep(2 * (attempt + 1))
        # Never include the request (it carries the key) in errors.
        detail = str(last)[:80] if type(last) is RuntimeError else ""  # httpx errors embed the URL (key)
        raise RuntimeError(f"Gemini labelling failed: {type(last).__name__} {detail}")

    def label_children(self, parent_hint: str, clusters: list[dict]) -> dict:
        lines = []
        for c in clusters:
            titles = "; ".join(scrub(t)[:70] for t in c["titles"][:14])
            old = f" | etiqueta previa: {c['old_label']}" if c.get("old_label") else ""
            lines.append(f"- {c['id']}: palabras clave: {', '.join(c['keywords'][:10])} | ejemplos: {titles}{old}")
        prompt = (
            "Eres bibliotecario de una memoria personal (proyectos de un usuario). "
            f"Estos sub-temas pertenecen a un mismo tema general (pista: {parent_hint}). "
            "Para cada id devuelve una etiqueta corta en español (1 a 3 palabras, sin barra '/', sin comillas) "
            "y 3 a 6 alias de búsqueda (sinónimos en español o inglés, nombres propios clave, en minúsculas); "
            "el PRIMER alias debe ser el proyecto o área general al que pertenece el sub-tema, tal como lo nombraría "
            "el usuario (p. ej. 'proyecto-a', 'herramienta-x', 'sitio-web', 'videojuego', 'finanzas', 'css'). "
            "Si la 'etiqueta previa' describe bien el sub-tema, consérvala (solo la parte tras la barra). "
            "Además propone 'parent': etiqueta corta (1 a 3 palabras) del tema general y 'parent_aliases' (3 a 8). "
            'Responde SOLO JSON: {"parent": str, "parent_aliases": [str], "children": {"<id>": {"label": str, "aliases": [str]}}}\n'
            + "\n".join(lines))
        return self._call(prompt)

    def label_flat(self, clusters: list[dict]) -> dict:
        lines = [f"- {c['id']}: palabras clave: {', '.join(c['keywords'][:10])}" for c in clusters]
        prompt = (
            "Etiqueta estos grupos de conversaciones con una etiqueta corta en español (1 a 3 palabras, sin '/') "
            "y 3 a 5 alias en minúsculas. Responde SOLO JSON: {\"<id>\": {\"label\": str, \"aliases\": [str]}}\n"
            + "\n".join(lines))
        return self._call(prompt)
