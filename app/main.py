"""CLI entrypoint for the research assistant."""

from __future__ import annotations

import argparse
import json
import logging

from app.core.config import MissingConfigurationError, get_settings
from app.core.logging_config import configure_logging
from app.pipelines.research_pipeline import ResearchPipeline
from app.schemas.inputs import ResearchRequest

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the multi-agent research assistant.")
    parser.add_argument("query", help="Research query to investigate.")
    parser.add_argument("--max-results", type=int, default=6, help="Maximum Tavily results to keep.")
    parser.add_argument("--max-pages", type=int, default=5, help="Maximum pages to scrape.")
    parser.add_argument("--include-raw-documents", action="store_true", help="Include scraped text in JSON output.")
    return parser


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    args = build_parser().parse_args()

    request = ResearchRequest(
        query=args.query,
        max_results=args.max_results,
        max_pages=args.max_pages,
        include_raw_documents=args.include_raw_documents,
    )
    try:
        response = ResearchPipeline(settings=settings).run(request)
    except MissingConfigurationError as exc:
        logger.error(str(exc))
        return 2

    print(json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
