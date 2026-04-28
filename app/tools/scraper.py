"""Webpage fetching and BeautifulSoup content extraction."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, Tag

from app.core.config import Settings, get_settings
from app.core.constants import MAX_DOCUMENT_CHARS, MIN_USEFUL_DOCUMENT_CHARS
from app.schemas.outputs import ScrapedDocument

logger = logging.getLogger(__name__)

BOILERPLATE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "iframe",
    "svg",
    "canvas",
    "form",
    "input",
    "button",
    "nav",
    "header",
    "footer",
    "aside",
    "[aria-hidden='true']",
    ".advertisement",
    ".ads",
    ".ad",
    ".cookie",
    ".cookie-banner",
    ".newsletter",
    ".subscribe",
    ".social",
    ".share",
]

CONTENT_SELECTORS = [
    "article",
    "main",
    "[role='main']",
    ".article",
    ".post",
    ".entry-content",
    ".content",
    "#content",
]


class WebScraper:
    """Fetch webpages and extract useful text with defensive heuristics."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.settings.user_agent})

    def scrape(self, url: str) -> ScrapedDocument:
        logger.info("Scraping URL: %s", url)
        try:
            response = self.session.get(
                url,
                timeout=self.settings.scraper_timeout_seconds,
                allow_redirects=True,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Scrape failed for %s: %s", url, exc)
            return ScrapedDocument(
                url=url,
                status="failed",
                error=str(exc),
            )

        content_type = response.headers.get("content-type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            return ScrapedDocument(
                url=response.url,
                status="skipped",
                error=f"Unsupported content type: {content_type or 'unknown'}",
            )

        try:
            soup = BeautifulSoup(response.text, "lxml")
            remove_boilerplate(soup)
            title = extract_title(soup)
            body = choose_content_node(soup)
            text = extract_readable_text(body)
            text = clean_text(text)[:MAX_DOCUMENT_CHARS]
        except Exception as exc:
            logger.exception("Failed parsing HTML for %s", url)
            return ScrapedDocument(url=response.url, status="failed", error=str(exc))

        if len(text) < MIN_USEFUL_DOCUMENT_CHARS:
            return ScrapedDocument(
                url=response.url,
                title=title,
                text=text,
                excerpt=text[:400],
                status="skipped",
                error="Extracted content was too short to be useful.",
                word_count=len(text.split()),
                metadata={"domain": urlparse(response.url).netloc},
            )

        return ScrapedDocument(
            url=response.url,
            title=title,
            text=text,
            excerpt=text[:500],
            status="success",
            word_count=len(text.split()),
            metadata={"domain": urlparse(response.url).netloc},
        )


def remove_boilerplate(soup: BeautifulSoup) -> None:
    for selector in BOILERPLATE_SELECTORS:
        for tag in soup.select(selector):
            tag.decompose()


def extract_title(soup: BeautifulSoup) -> str:
    candidates = [
        soup.find("meta", property="og:title"),
        soup.find("meta", attrs={"name": "twitter:title"}),
    ]
    for candidate in candidates:
        if candidate and candidate.get("content"):
            return clean_text(candidate["content"])

    if soup.title and soup.title.string:
        return clean_text(soup.title.string)

    h1 = soup.find("h1")
    return clean_text(h1.get_text(" ", strip=True)) if h1 else ""


def choose_content_node(soup: BeautifulSoup) -> Tag:
    candidates: list[Tag] = []
    for selector in CONTENT_SELECTORS:
        candidates.extend(tag for tag in soup.select(selector) if isinstance(tag, Tag))

    body = soup.body if soup.body else soup
    if not candidates:
        return body

    return max(candidates, key=content_score, default=body)


def content_score(tag: Tag) -> float:
    text = tag.get_text(" ", strip=True)
    link_text = " ".join(a.get_text(" ", strip=True) for a in tag.find_all("a"))
    paragraph_count = len(tag.find_all("p"))
    heading_count = len(tag.find_all(re.compile("^h[1-3]$")))
    link_penalty = len(link_text) / max(len(text), 1)
    return len(text) + paragraph_count * 120 + heading_count * 80 - link_penalty * 500


def extract_readable_text(root: Tag | BeautifulSoup) -> str:
    blocks: list[str] = []
    seen: set[str] = set()
    tags: Iterable[Tag] = root.find_all(["h1", "h2", "h3", "p", "li"])

    for tag in tags:
        text = clean_text(tag.get_text(" ", strip=True))
        if not text:
            continue
        if tag.name == "li" and len(text) < 80:
            continue
        if len(text) < 35 and tag.name not in {"h1", "h2", "h3"}:
            continue
        normalized = text.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        blocks.append(text)

    if not blocks:
        blocks.append(clean_text(root.get_text(" ", strip=True)))

    return "\n\n".join(blocks)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "")
    text = re.sub(r"(\n\s*){3,}", "\n\n", text)
    return text.strip()
