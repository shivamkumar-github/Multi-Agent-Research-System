"""Request and tool input schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """User-facing request for a research run."""

    query: str = Field(..., min_length=3, max_length=2_000)
    max_results: int = Field(default=6, ge=1, le=20)
    max_pages: int = Field(default=5, ge=1, le=20)
    include_raw_documents: bool = False
    max_iterations: int | None = Field(default=None, ge=3, le=20)
    search_depth: Literal["basic", "advanced"] = "advanced"


class TavilySearchInput(BaseModel):
    """Input for the Tavily search tool."""

    query: str = Field(..., min_length=3, max_length=1_000)
    max_results: int = Field(default=6, ge=1, le=20)
    search_depth: Literal["basic", "advanced"] = "advanced"


class ScrapeInput(BaseModel):
    """Input for the webpage scraper tool."""

    url: str = Field(..., min_length=8, max_length=4_000)
