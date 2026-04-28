"""Tavily web search wrapper."""

from __future__ import annotations

import logging
from urllib.parse import urlparse, urlunparse

import requests
from langchain_core.tools import StructuredTool

from app.core.config import Settings, get_settings
from app.schemas.inputs import TavilySearchInput
from app.schemas.outputs import SearchResult

logger = logging.getLogger(__name__)


class TavilySearchTool:
    """Small production wrapper around the Tavily search API."""

    endpoint = "https://api.tavily.com/search"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.api_key = self.settings.require_tavily_key()

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        search_depth: str = "advanced",
    ) -> list[SearchResult]:
        limit = max_results or self.settings.max_search_results
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": search_depth,
            "max_results": limit,
            "include_answer": False,
            "include_raw_content": False,
        }

        logger.info("Running Tavily search for query=%r max_results=%s", query, limit)
        try:
            response = requests.post(
                self.endpoint,
                json=payload,
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.exception("Tavily search failed for query=%r", query)
            raise RuntimeError(f"Tavily search failed: {exc}") from exc

        data = response.json()
        results = [
            SearchResult(
                url=item.get("url", ""),
                title=item.get("title") or item.get("url", ""),
                snippet=item.get("content") or item.get("snippet") or "",
                score=float(item.get("score") or 0.0),
                query=query,
                published_date=item.get("published_date"),
                source=domain_from_url(item.get("url", "")),
                metadata={
                    key: value
                    for key, value in item.items()
                    if key not in {"url", "title", "content", "snippet", "score"}
                },
            )
            for item in data.get("results", [])
        ]
        return rank_and_filter_results(results, query=query, limit=limit)

    def as_langchain_tool(self) -> StructuredTool:
        """Expose Tavily search as a LangChain Core tool."""

        def _run(query: str, max_results: int = 6, search_depth: str = "advanced") -> list[dict]:
            return [
                result.model_dump()
                for result in self.search(
                    query,
                    max_results=max_results,
                    search_depth=search_depth,
                )
            ]

        return StructuredTool.from_function(
            func=_run,
            name="tavily_search",
            description="Search the web with Tavily and return ranked structured results.",
            args_schema=TavilySearchInput,
        )


def rank_and_filter_results(
    results: list[SearchResult],
    *,
    query: str,
    limit: int,
) -> list[SearchResult]:
    """Filter noisy URLs, deduplicate, and sort by score plus lexical overlap."""

    seen: set[str] = set()
    filtered: list[SearchResult] = []
    query_terms = tokenize(query)

    for result in results:
        if not result.url or not result.title:
            continue
        normalized_url = normalize_url(result.url)
        if not normalized_url or normalized_url in seen:
            continue
        if is_probably_binary(normalized_url):
            continue

        seen.add(normalized_url)
        haystack = f"{result.title} {result.snippet}".lower()
        overlap = len(query_terms.intersection(tokenize(haystack)))
        result.url = normalized_url
        result.score = min(1.0, max(result.score, 0.0) + min(overlap * 0.03, 0.25))
        filtered.append(result)

    return sorted(filtered, key=lambda item: item.score, reverse=True)[:limit]


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    cleaned = parsed._replace(fragment="")
    return urlunparse(cleaned)


def domain_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    return parsed.netloc.lower() or None


def tokenize(text: str) -> set[str]:
    return {token for token in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if len(token) > 2}


def is_probably_binary(url: str) -> bool:
    lower = url.lower().split("?", 1)[0]
    blocked_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".webp",
        ".zip",
        ".tar",
        ".gz",
        ".mp4",
        ".mp3",
        ".ppt",
        ".pptx",
        ".xls",
        ".xlsx",
    )
    return lower.endswith(blocked_extensions)
