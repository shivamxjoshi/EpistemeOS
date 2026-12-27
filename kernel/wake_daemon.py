"""Wake-cycle ingestion and atomic claim extraction."""

from __future__ import annotations

import re
from collections.abc import Iterable

import requests

try:
    import trafilatura
except ImportError:
    trafilatura = None

from .epistemic_graph import EpistemicGraph

SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def fetch_clean_text(url: str, timeout: int = 15) -> str:
    response = requests.get(url, timeout=timeout, headers={
        "User-Agent": "EpistemeOS/0.1 (research ingestion)"
    })
    response.raise_for_status()
    if trafilatura is not None:
        extracted = trafilatura.extract(response.text)
        if extracted:
            return extracted
    text = re.sub(r"<script[\s\S]*?</script>", " ", response.text, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_claims(text: str, max_claims: int = 12) -> list[str]:
    if max_claims < 1:
        return []
    candidates: list[str] = []
    for sentence in SENTENCE_PATTERN.split(text):
        sentence = re.sub(r"\s+", " ", sentence).strip()
        words = sentence.split()
        if 5 <= len(words) <= 45 and re.search(r"\b(is|are|was|were|has|have|can|cannot|will|must)\b", sentence, re.IGNORECASE):
            candidates.append(sentence)
        if len(candidates) >= max_claims:
            break
    return candidates


def ingest_urls(urls: Iterable[str], graph: EpistemicGraph,
                max_claims_per_source: int = 12) -> list[object]:
    ingested: list[object] = []
    for url in urls:
        try:
            text = fetch_clean_text(url)
            for statement in extract_claims(text, max_claims_per_source):
                ingested.append(graph.add_claim(statement, url, 0.5))
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            ingested.append({"source_url": url, "error": str(exc)})
    return ingested
