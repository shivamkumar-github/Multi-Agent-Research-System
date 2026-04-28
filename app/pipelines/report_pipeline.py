"""LCEL pipelines for evidence scoring and report finalization."""

from __future__ import annotations

from urllib.parse import urlparse

from langchain_core.runnables import RunnableLambda

from app.schemas.outputs import (
    DocumentSummary,
    ResearchReport,
    ScrapedDocument,
    SearchResult,
    SourceCitation,
)


class EvidenceScoringPipeline:
    """Heuristic evidence scoring implemented as an LCEL Runnable."""

    def __init__(self) -> None:
        self.runnable = RunnableLambda(self._score_summary)

    def score(self, query: str, summary: DocumentSummary) -> DocumentSummary:
        return self.runnable.invoke({"query": query, "summary": summary})

    def score_many(self, query: str, summaries: list[DocumentSummary]) -> list[DocumentSummary]:
        return [self.score(query, summary) for summary in summaries]

    @staticmethod
    def _score_summary(payload: dict) -> DocumentSummary:
        query = payload["query"]
        summary: DocumentSummary = payload["summary"]
        query_terms = tokenize(query)
        text_terms = tokenize(
            " ".join([summary.title, summary.summary, *summary.key_points, *summary.supporting_details])
        )
        overlap = len(query_terms.intersection(text_terms))
        density = min(len(summary.key_points) / 5, 1.0)
        summary.relevance_score = min(1.0, max(summary.relevance_score, overlap * 0.08 + density * 0.25))
        return summary


class ReportFormattingPipeline:
    """Normalize the final report and ensure source citations are present."""

    def __init__(self) -> None:
        self.runnable = RunnableLambda(self._finalize)

    def finalize(
        self,
        report: ResearchReport,
        *,
        search_results: list[SearchResult],
        documents: list[ScrapedDocument],
    ) -> ResearchReport:
        return self.runnable.invoke(
            {
                "report": report,
                "search_results": search_results,
                "documents": documents,
            }
        )

    @staticmethod
    def _finalize(payload: dict) -> ResearchReport:
        report: ResearchReport = payload["report"]
        search_results: list[SearchResult] = payload["search_results"]
        documents: list[ScrapedDocument] = payload["documents"]

        known_sources = build_source_citations(search_results, documents)
        if not report.sources:
            report.sources = known_sources
        else:
            report.sources = merge_sources(report.sources, known_sources)

        if not report.limitations:
            report.limitations = [
                "The report is limited to sources retrieved during this run.",
                "Claims should be rechecked if the topic changes quickly.",
            ]

        report.follow_up_questions = report.follow_up_questions[:5]
        return report


def build_source_citations(
    search_results: list[SearchResult],
    documents: list[ScrapedDocument],
) -> list[SourceCitation]:
    doc_by_url = {document.url: document for document in documents}
    citations: list[SourceCitation] = []
    seen: set[str] = set()

    for result in search_results:
        if result.url in seen:
            continue
        seen.add(result.url)
        doc = doc_by_url.get(result.url)
        citations.append(
            SourceCitation(
                id=len(citations) + 1,
                title=(doc.title if doc and doc.title else result.title) or domain(result.url),
                url=result.url,
                snippet=result.snippet[:300],
                relevance_score=min(1.0, max(result.score, 0.0)),
            )
        )

    for document in documents:
        if document.url in seen or document.status != "success":
            continue
        seen.add(document.url)
        citations.append(
            SourceCitation(
                id=len(citations) + 1,
                title=document.title or domain(document.url),
                url=document.url,
                snippet=document.excerpt[:300],
                relevance_score=0.6,
            )
        )

    return citations


def merge_sources(
    primary: list[SourceCitation],
    fallback: list[SourceCitation],
) -> list[SourceCitation]:
    merged: list[SourceCitation] = []
    seen: set[str] = set()
    for source in [*primary, *fallback]:
        if source.url in seen:
            continue
        seen.add(source.url)
        source.id = len(merged) + 1
        merged.append(source)
    return merged


def tokenize(text: str) -> set[str]:
    return {token for token in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if len(token) > 2}


def domain(url: str) -> str:
    return urlparse(url).netloc or url
