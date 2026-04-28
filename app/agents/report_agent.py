"""Final report generator agent."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.pipelines.report_pipeline import ReportFormattingPipeline, build_source_citations
from app.prompts.prompt_templates import REPORT_SYSTEM_PROMPT, REPORT_USER_TEMPLATE
from app.schemas.outputs import KeyFinding, ResearchReport
from app.schemas.state import ResearchState
from app.tools.llm_client import LLMClient, compact_json

logger = logging.getLogger(__name__)


class ReportGeneratorAgent:
    """Produces the final structured research report."""

    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(settings=self.settings)
        self.formatting_pipeline = ReportFormattingPipeline()

    def generate(self, state: ResearchState) -> ResearchReport:
        available_sources = build_source_citations(state.search_results, state.scraped_documents)
        prompt = REPORT_USER_TEMPLATE.format(
            query=state.normalized_query,
            draft_answer=state.draft_answer,
            evidence_json=compact_json(state.evidence_notes),
            feedback_json=compact_json(state.verification_feedback) if state.verification_feedback else "{}",
            sources_json=compact_json(available_sources),
        )
        try:
            report = self.llm.complete_json(
                self.llm.messages(REPORT_SYSTEM_PROMPT, prompt),
                schema=ResearchReport,
                temperature=0.2,
                max_tokens=3_000,
            )
            assert isinstance(report, ResearchReport)
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Report generation failed; using fallback report: %s", exc)
            report = self._fallback_report(state)

        return self.formatting_pipeline.finalize(
            report,
            search_results=state.search_results,
            documents=state.scraped_documents,
        )

    @staticmethod
    def _fallback_report(state: ResearchState) -> ResearchReport:
        findings = [
            KeyFinding(
                finding=note.claim,
                evidence_urls=note.source_urls,
                confidence=note.confidence,
            )
            for note in state.evidence_notes[:6]
        ]
        analysis = state.draft_answer or "No draft answer was available."
        return ResearchReport(
            title=f"Research Report: {state.normalized_query or state.original_query}",
            executive_summary=analysis[:700],
            key_findings=findings,
            evidence_backed_analysis=analysis,
            limitations=[
                "The report was assembled from available evidence notes because the model report step was unavailable.",
                "Use the listed sources to validate time-sensitive claims.",
            ],
            sources=[],
            follow_up_questions=[],
        )
