"""Search agent using Tavily and LCEL filtering."""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableLambda

from app.core.config import Settings, get_settings
from app.schemas.outputs import SearchResult
from app.tools.tavily_tool import TavilySearchTool, rank_and_filter_results

logger = logging.getLogger(__name__)


class SearchAgent:
    """Runs web search and returns ranked, deduplicated results."""

    def __init__(
        self,
        settings: Settings | None = None,
        tavily_tool: TavilySearchTool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tavily_tool = tavily_tool or TavilySearchTool(settings=self.settings)
        self.filter_pipeline = RunnableLambda(self._filter_payload)

    def search(
        self,
        queries: list[str],
        *,
        max_results: int,
        search_depth: str = "advanced",
    ) -> list[SearchResult]:
        all_results: list[SearchResult] = []
        per_query_limit = max(max_results, 3)

        for query in queries:
            try:
                all_results.extend(
                    self.tavily_tool.search(
                        query,
                        max_results=per_query_limit,
                        search_depth=search_depth,
                    )
                )
            except RuntimeError as exc:
                logger.warning("Search failed for query=%r: %s", query, exc)

        return self.filter_pipeline.invoke(
            {
                "results": all_results,
                "query": " ".join(queries),
                "limit": max_results,
            }
        )

    @staticmethod
    def _filter_payload(payload: dict) -> list[SearchResult]:
        return rank_and_filter_results(
            payload["results"],
            query=payload["query"],
            limit=payload["limit"],
        )
