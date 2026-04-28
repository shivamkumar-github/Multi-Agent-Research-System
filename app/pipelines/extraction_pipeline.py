"""LCEL pipelines for webpage extraction and cleanup."""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from app.schemas.outputs import ScrapedDocument
from app.tools.scraper import WebScraper, clean_text

logger = logging.getLogger(__name__)


class ExtractionPipeline:
    """Runnable pipeline that fetches a URL and post-processes the document."""

    def __init__(self, scraper: WebScraper | None = None) -> None:
        self.scraper = scraper or WebScraper()
        self.runnable = (
            RunnableParallel(
                source_url=RunnablePassthrough(),
                scraped=RunnableLambda(self._scrape_url),
            )
            | RunnableLambda(self._finalize_document)
        )

    def extract(self, url: str) -> ScrapedDocument:
        return self.runnable.invoke(url)

    def batch(self, urls: list[str]) -> list[ScrapedDocument]:
        if not urls:
            return []
        return self.runnable.batch(urls)

    def _scrape_url(self, url: str) -> ScrapedDocument:
        return self.scraper.scrape(url)

    @staticmethod
    def _finalize_document(payload: dict) -> ScrapedDocument:
        document: ScrapedDocument = payload["scraped"]
        document.text = clean_text(document.text)
        document.excerpt = clean_text(document.excerpt or document.text[:500])
        document.word_count = len(document.text.split())
        document.metadata.setdefault("requested_url", payload["source_url"])
        return document
