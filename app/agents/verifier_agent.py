"""Verifier and critic agent."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.prompts.prompt_templates import VERIFIER_SYSTEM_PROMPT, VERIFIER_USER_TEMPLATE
from app.schemas.outputs import VerificationFeedback
from app.schemas.state import ResearchState
from app.tools.llm_client import LLMClient, compact_json

logger = logging.getLogger(__name__)


class VerifierAgent:
    """Checks whether a draft answer is supported by evidence."""

    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(settings=self.settings)

    def verify(self, state: ResearchState) -> VerificationFeedback:
        prompt = VERIFIER_USER_TEMPLATE.format(
            query=state.normalized_query,
            draft_answer=state.draft_answer,
            evidence_json=compact_json(state.evidence_notes),
            summaries_json=compact_json(state.document_summaries),
        )
        try:
            feedback = self.llm.complete_json(
                self.llm.messages(VERIFIER_SYSTEM_PROMPT, prompt),
                schema=VerificationFeedback,
                temperature=0.0,
                max_tokens=1_200,
            )
            assert isinstance(feedback, VerificationFeedback)
            return feedback
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Verifier failed; using heuristic verification: %s", exc)
            return self._fallback_verify(state)

    @staticmethod
    def _fallback_verify(state: ResearchState) -> VerificationFeedback:
        if not state.evidence_notes or not state.draft_answer:
            return VerificationFeedback(
                supported=False,
                score=0.2,
                weak_claims=["No evidence notes or draft answer were available."],
                missing_evidence=["At least one usable source is required."],
                recommended_revisions=["Retrieve more sources and regenerate the analysis."],
            )

        avg_confidence = sum(note.confidence for note in state.evidence_notes) / len(state.evidence_notes)
        return VerificationFeedback(
            supported=avg_confidence >= 0.5,
            score=min(1.0, max(avg_confidence, 0.35)),
            weak_claims=[] if avg_confidence >= 0.5 else ["Evidence confidence is low."],
            missing_evidence=[] if avg_confidence >= 0.5 else ["More independent source support would improve confidence."],
            recommended_revisions=[] if avg_confidence >= 0.5 else ["Qualify claims and surface uncertainty in the final report."],
        )
