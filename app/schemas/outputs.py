"""Structured output schemas used across agents."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """A normalized web search result."""

    url: str
    title: str
    snippet: str = ""
    score: float = 0.0
    query: str | None = None
    published_date: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScrapedDocument(BaseModel):
    """Content extracted from a webpage."""

    url: str
    title: str = ""
    text: str = ""
    excerpt: str = ""
    status: Literal["success", "failed", "skipped"] = "success"
    error: str | None = None
    word_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    """LLM-generated source summary."""

    source_url: str
    title: str
    summary: str
    key_points: list[str] = Field(default_factory=list)
    supporting_details: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class EvidenceNote(BaseModel):
    """Grounded research note tied to one or more sources."""

    claim: str
    support_summary: str
    source_urls: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    contradictions: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Output of the analysis agent."""

    evidence_notes: list[EvidenceNote] = Field(default_factory=list)
    draft_answer: str = ""
    key_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)


class VerificationFeedback(BaseModel):
    """Verifier assessment of the draft answer."""

    supported: bool = False
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    weak_claims: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    recommended_revisions: list[str] = Field(default_factory=list)


class SourceCitation(BaseModel):
    """Source entry exposed in the final report."""

    id: int
    title: str
    url: str
    snippet: str = ""
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)


class KeyFinding(BaseModel):
    """A concise report finding with source support."""

    finding: str
    evidence_urls: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ResearchReport(BaseModel):
    """Final answer returned to the user."""

    title: str
    executive_summary: str
    key_findings: list[KeyFinding] = Field(default_factory=list)
    evidence_backed_analysis: str
    limitations: list[str] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    """API and CLI response shape."""

    query: str
    report: ResearchReport
    verification: VerificationFeedback | None = None
    evidence_notes: list[EvidenceNote] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    raw_documents: list[ScrapedDocument] | None = None
