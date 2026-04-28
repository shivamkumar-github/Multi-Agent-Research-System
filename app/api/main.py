"""FastAPI application for the research assistant."""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from starlette.concurrency import run_in_threadpool

from app import __version__
from app.core.config import MissingConfigurationError, get_settings
from app.core.logging_config import configure_logging
from app.pipelines.research_pipeline import ResearchPipeline
from app.schemas.inputs import ResearchRequest
from app.schemas.outputs import ResearchResponse

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multi-Agent Research System",
    version=__version__,
    description="A production-style multi-agent AI research assistant using NVIDIA NIM, Tavily, BeautifulSoup, and LCEL.",
)


@lru_cache(maxsize=1)
def get_pipeline() -> ResearchPipeline:
    return ResearchPipeline(settings=settings)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest) -> ResearchResponse:
    try:
        return await run_in_threadpool(get_pipeline().run, request)
    except MissingConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Research request failed.")
        raise HTTPException(status_code=500, detail=f"Research request failed: {exc}") from exc
