"""Scraper and extraction agent."""

from __future__ import annotations

import logging

from app.core.config import Settings, get_settings
from app.pipelines.extraction_pipeline import ExtractionPipeline
from app.schemas.outputs import ScrapedDocument, SearchResult

logger = logging.getLogger(__name__)


class ScraperAgent:
    """Fetches and cleans pages selected from search results."""

    def __init__(
        self,
        settings: Settings | None = None,
        extraction_pipeline: ExtractionPipeline | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.extraction_pipeline = extraction_pipeline or ExtractionPipeline()

    def scrape(
        self,
        search_results: list[SearchResult],
        *,
        max_pages: int,
    ) -> list[ScrapedDocument]:
        urls = [result.url for result in search_results[:max_pages]]
        if not urls:
            return []

        documents = self.extraction_pipeline.batch(urls)
        usable = [doc for doc in documents if doc.status == "success"]
        skipped = [doc for doc in documents if doc.status != "success"]
        logger.info("Scraper produced %s usable documents and %s skipped/failed.", len(usable), len(skipped))
        return [*usable, *skipped]
