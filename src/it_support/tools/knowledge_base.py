"""Knowledge base search tool: weighted keyword scoring over a local JSON file."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .base import ToolValidationError, safe_tool

STOPWORDS = frozenset(
    "a an and are be can could do does for from have how i if in is it me my of on or please the to "
    "what when where why with you your we our this that there not working get got any help need".split()
)
FIELD_WEIGHTS = {"title": 3.0, "tags": 2.5, "summary": 1.0, "steps": 0.5}


def _tokens(text: str) -> list[str]:
    """Break text into meaningful words for searching."""
    words = re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())
    return [_stem(word) for word in words if word not in STOPWORDS and len(word) > 1]


def _stem(word: str) -> str:
    """Cut common endings off a word ('passwords' -> 'password', 'connecting' -> 'connect')."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


class KnowledgeBase:
    """The IT help-article library, read from knowledge_base.json."""
    def __init__(self, json_path: Path) -> None:
        """Remember where the help-article file is."""
        self._json_path = json_path

    def _load(self) -> list[dict[str, Any]]:
        """Read all help articles from the file."""
        with self._json_path.open(encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _score(query_tokens: list[str], article: dict[str, Any]) -> float:
        """Give an article a relevance score for a question."""
        field_tokens = {
            "title": set(_tokens(article["title"])),
            "tags": set(_tokens(" ".join(article.get("tags", [])))),
            "summary": set(_tokens(article.get("summary", ""))),
            "steps": set(_tokens(" ".join(article.get("steps", [])))),
        }
        score = 0.0
        for token in set(query_tokens):
            score += sum(weight for name, weight in FIELD_WEIGHTS.items() if token in field_tokens[name])
        return score

    @safe_tool("knowledge_search")
    def search(self, query: str, top_k: int = 2, min_score: float = 1.0) -> list[dict[str, Any]]:
        """Find the help articles that best match a question, best match first."""
        query_tokens = _tokens(query or "")
        if not query_tokens:
            raise ToolValidationError("The search query is empty. Please describe what you need help with.")
        scored = [(self._score(query_tokens, article), article) for article in self._load()]
        relevant = [
            {**article, "relevance_score": round(score, 2)}
            for score, article in sorted(scored, key=lambda pair: pair[0], reverse=True)
            if score >= min_score
        ]
        return relevant[:top_k]
