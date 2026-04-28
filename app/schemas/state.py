"""State model shared by the coordinator and agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.outputs import (
    AnalysisResult,
    DocumentSummary,
    EvidenceNote,
    ResearchReport,
    ScrapedDocument,
    SearchResult,
    VerificationFeedback,
)


class AgentTraceStep(BaseModel):
    """Inspectable ReAct-style action trace."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    actor: str
    action: str
    rationale: str = ""
    tool_input: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchState(BaseModel):
    """Mutable research state passed through the system."""

    original_query: str
    normalized_query: str = ""
    sub_questions: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    search_required: bool = True

    search_results: list[SearchResult] = Field(default_factory=list)
    scraped_documents: list[ScrapedDocument] = Field(default_factory=list)
    document_summaries: list[DocumentSummary] = Field(default_factory=list)
    evidence_notes: list[EvidenceNote] = Field(default_factory=list)

    analysis: AnalysisResult | None = None
    draft_answer: str = ""
    verification_feedback: VerificationFeedback | None = None
    final_answer: ResearchReport | None = None

    refinements: int = 0
    trace: list[AgentTraceStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def add_trace(
        self,
        *,
        actor: str,
        action: str,
        observation: str,
        rationale: str = "",
        tool_input: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.trace.append(
            AgentTraceStep(
                actor=actor,
                action=action,
                rationale=rationale,
                tool_input=tool_input or {},
                observation=observation,
                metadata=metadata or {},
            )
        )
