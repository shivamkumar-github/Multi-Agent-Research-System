"""Analysis agent for summarization, synthesis, and refinement."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.pipelines.report_pipeline import EvidenceScoringPipeline
from app.prompts.prompt_templates import (
    ANALYSIS_SYSTEM_PROMPT,
    ANALYSIS_USER_TEMPLATE,
    DOCUMENT_SUMMARY_SYSTEM_PROMPT,
    DOCUMENT_SUMMARY_USER_TEMPLATE,
    REFINEMENT_SYSTEM_PROMPT,
    REFINEMENT_USER_TEMPLATE,
)
from app.schemas.outputs import AnalysisResult, DocumentSummary, EvidenceNote, ScrapedDocument
from app.schemas.state import ResearchState
from app.tools.llm_client import LLMClient, compact_json

logger = logging.getLogger(__name__)


class DocumentSummaryPayload(DocumentSummary):
    """Model-facing summary schema without requiring source fields from the LLM."""

    source_url: str = ""
    title: str = ""


class AnalysisAgent:
    """Summarizes source documents and synthesizes grounded research notes."""

    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(settings=self.settings)
        self.summary_pipeline = RunnableLambda(self._summarize_document)
        self.evidence_scoring = EvidenceScoringPipeline()

    def analyze(self, state: ResearchState) -> AnalysisResult:
        usable_docs = [doc for doc in state.scraped_documents if doc.status == "success"]
        summaries = [
            self.summary_pipeline.invoke({"query": state.normalized_query, "document": doc})
            for doc in usable_docs
        ]
        summaries = self.evidence_scoring.score_many(state.normalized_query, summaries)
        state.document_summaries = summaries
        return self._synthesize(state, summaries)

    def refine(self, state: ResearchState) -> AnalysisResult:
        if not state.verification_feedback:
            return self._synthesize(state, state.document_summaries)

        prompt = REFINEMENT_USER_TEMPLATE.format(
            query=state.normalized_query,
            draft_answer=state.draft_answer,
            feedback_json=compact_json(state.verification_feedback),
            evidence_json=compact_json(state.evidence_notes),
            summaries_json=compact_json(state.document_summaries),
        )
        try:
            result = self.llm.complete_json(
                self.llm.messages(REFINEMENT_SYSTEM_PROMPT, prompt),
                schema=AnalysisResult,
                temperature=0.1,
            )
            assert isinstance(result, AnalysisResult)
            return result
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Refinement failed; returning current analysis: %s", exc)
            return state.analysis or self._fallback_analysis(state.document_summaries, state.normalized_query)

    def _summarize_document(self, payload: dict[str, Any]) -> DocumentSummary:
        query: str = payload["query"]
        document: ScrapedDocument = payload["document"]
        prompt = DOCUMENT_SUMMARY_USER_TEMPLATE.format(
            query=query,
            title=document.title,
            url=document.url,
            text=document.text[:12_000],
        )
        try:
            summary = self.llm.complete_json(
                self.llm.messages(DOCUMENT_SUMMARY_SYSTEM_PROMPT, prompt),
                schema=DocumentSummaryPayload,
                temperature=0.1,
                max_tokens=1_200,
            )
            assert isinstance(summary, DocumentSummaryPayload)
            return DocumentSummary(
                source_url=document.url,
                title=document.title or summary.title,
                summary=summary.summary,
                key_points=summary.key_points,
                supporting_details=summary.supporting_details,
                limitations=summary.limitations,
                relevance_score=summary.relevance_score,
            )
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Document summary failed for %s: %s", document.url, exc)
            return self._fallback_summary(document)

    def _synthesize(self, state: ResearchState, summaries: list[DocumentSummary]) -> AnalysisResult:
        if not summaries:
            return AnalysisResult(
                evidence_notes=[],
                draft_answer="No usable source documents were retrieved, so a grounded answer cannot be produced.",
                key_claims=[],
                contradictions=[],
            )

        prompt = ANALYSIS_USER_TEMPLATE.format(
            query=state.normalized_query,
            sub_questions=compact_json(state.sub_questions),
            summaries_json=compact_json(summaries),
        )
        try:
            result = self.llm.complete_json(
                self.llm.messages(ANALYSIS_SYSTEM_PROMPT, prompt),
                schema=AnalysisResult,
                temperature=0.2,
                max_tokens=2_500,
            )
            assert isinstance(result, AnalysisResult)
            return result
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Synthesis failed; using fallback analysis: %s", exc)
            return self._fallback_analysis(summaries, state.normalized_query)

    @staticmethod
    def _fallback_summary(document: ScrapedDocument) -> DocumentSummary:
        paragraphs = [part.strip() for part in document.text.split("\n\n") if part.strip()]
        key_points = paragraphs[:4]
        return DocumentSummary(
            source_url=document.url,
            title=document.title or document.url,
            summary=" ".join(paragraphs[:2])[:1_000] or document.excerpt,
            key_points=key_points,
            supporting_details=key_points[:2],
            limitations=["This fallback summary was generated heuristically because the LLM summary failed."],
            relevance_score=0.4,
        )

    @staticmethod
    def _fallback_analysis(summaries: list[DocumentSummary], query: str) -> AnalysisResult:
        notes = [
            EvidenceNote(
                claim=summary.key_points[0] if summary.key_points else summary.summary[:180],
                support_summary=summary.summary,
                source_urls=[summary.source_url],
                confidence=max(summary.relevance_score, 0.55),
                contradictions=[],
            )
            for summary in summaries[:6]
        ]
        draft = (
            f"The retrieved sources provide partial evidence for the query: {query}. "
            "The strongest points are captured in the evidence notes, but the answer should be treated as provisional."
        )
        return AnalysisResult(
            evidence_notes=notes,
            draft_answer=draft,
            key_claims=[note.claim for note in notes],
            contradictions=[],
        )
