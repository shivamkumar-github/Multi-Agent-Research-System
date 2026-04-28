"""End-to-end research orchestration pipeline."""

from __future__ import annotations

import logging
import re
from typing import Literal

from langchain_core.runnables import RunnableLambda

from app.agents.analysis_agent import AnalysisAgent
from app.agents.planner import CoordinatorDecision, PlannerAgent
from app.agents.report_agent import ReportGeneratorAgent
from app.agents.scraper_agent import ScraperAgent
from app.agents.search_agent import SearchAgent
from app.agents.verifier_agent import VerifierAgent
from app.core.config import Settings, get_settings
from app.schemas.inputs import ResearchRequest
from app.schemas.outputs import ResearchResponse
from app.schemas.state import ResearchState

logger = logging.getLogger(__name__)


class QueryNormalizationPipeline:
    """LCEL pipeline for deterministic query cleanup."""

    def __init__(self) -> None:
        self.runnable = RunnableLambda(self._strip) | RunnableLambda(self._normalize_spacing)

    def invoke(self, query: str) -> str:
        return self.runnable.invoke(query)

    @staticmethod
    def _strip(query: str) -> str:
        return query.strip()

    @staticmethod
    def _normalize_spacing(query: str) -> str:
        query = re.sub(r"\s+", " ", query)
        return query.rstrip(" ?") + "?"


class ResearchPipeline:
    """Production-style multi-agent research workflow."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        planner: PlannerAgent | None = None,
        search_agent: SearchAgent | None = None,
        scraper_agent: ScraperAgent | None = None,
        analysis_agent: AnalysisAgent | None = None,
        verifier_agent: VerifierAgent | None = None,
        report_agent: ReportGeneratorAgent | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.query_normalizer = QueryNormalizationPipeline()
        self.planner = planner or PlannerAgent(settings=self.settings)
        self.search_agent = search_agent or SearchAgent(settings=self.settings)
        self.scraper_agent = scraper_agent or ScraperAgent(settings=self.settings)
        self.analysis_agent = analysis_agent or AnalysisAgent(settings=self.settings)
        self.verifier_agent = verifier_agent or VerifierAgent(settings=self.settings)
        self.report_agent = report_agent or ReportGeneratorAgent(settings=self.settings)

    def run(self, request: ResearchRequest) -> ResearchResponse:
        state = ResearchState(original_query=request.query)
        state.normalized_query = self.query_normalizer.invoke(request.query)
        state.add_trace(
            actor="query_normalizer",
            action="normalize",
            observation=f"Normalized query to: {state.normalized_query}",
        )

        plan = self.planner.create_plan(state)
        state.normalized_query = plan.normalized_query or state.normalized_query
        state.sub_questions = plan.sub_questions
        state.search_queries = plan.search_queries or [state.normalized_query]
        state.search_required = plan.search_required
        state.metadata["planner_rationale"] = plan.rationale
        state.add_trace(
            actor="planner",
            action="plan",
            rationale=plan.rationale,
            tool_input={"query": request.query},
            observation=f"Created {len(state.sub_questions)} sub-questions and {len(state.search_queries)} search queries.",
        )

        max_iterations = request.max_iterations or self.settings.max_agent_iterations
        for iteration in range(1, max_iterations + 1):
            decision = self.planner.next_action(state)
            decision = self.planner.constrain_decision(state, decision)
            observation = self._execute(decision.action, state, request)
            state.add_trace(
                actor="coordinator",
                action=decision.action,
                rationale=decision.rationale,
                tool_input=decision.tool_input,
                observation=observation,
                metadata={"iteration": iteration},
            )
            logger.info("Coordinator iteration %s action=%s observation=%s", iteration, decision.action, observation)
            if decision.action == "finish":
                break

        if state.final_answer is None:
            logger.warning("Workflow reached max iterations without final report; forcing report generation.")
            state.final_answer = self.report_agent.generate(state)
            state.add_trace(
                actor="report_agent",
                action="forced_report",
                observation="Generated report after iteration limit.",
            )

        return ResearchResponse(
            query=state.original_query,
            report=state.final_answer,
            verification=state.verification_feedback,
            evidence_notes=state.evidence_notes,
            trace=[step.model_dump(mode="json") for step in state.trace],
            raw_documents=state.scraped_documents if request.include_raw_documents else None,
        )

    def _execute(
        self,
        action: Literal["search", "scrape", "analyze", "verify", "refine", "report", "finish"],
        state: ResearchState,
        request: ResearchRequest,
    ) -> str:
        if action == "search":
            state.search_results = self.search_agent.search(
                state.search_queries,
                max_results=request.max_results,
                search_depth=request.search_depth,
            )
            return f"Collected {len(state.search_results)} ranked search results."

        if action == "scrape":
            state.scraped_documents = self.scraper_agent.scrape(
                state.search_results,
                max_pages=request.max_pages,
            )
            success_count = sum(1 for doc in state.scraped_documents if doc.status == "success")
            return f"Scraped {len(state.scraped_documents)} pages; {success_count} usable documents."

        if action == "analyze":
            analysis = self.analysis_agent.analyze(state)
            state.analysis = analysis
            state.evidence_notes = analysis.evidence_notes
            state.draft_answer = analysis.draft_answer
            return f"Produced {len(state.evidence_notes)} evidence notes and a draft answer."

        if action == "verify":
            state.verification_feedback = self.verifier_agent.verify(state)
            return f"Verification score={state.verification_feedback.score:.2f}, supported={state.verification_feedback.supported}."

        if action == "refine":
            analysis = self.analysis_agent.refine(state)
            state.analysis = analysis
            state.evidence_notes = analysis.evidence_notes
            state.draft_answer = analysis.draft_answer
            state.refinements += 1
            state.verification_feedback = None
            return "Refined the draft answer using verifier feedback."

        if action == "report":
            state.final_answer = self.report_agent.generate(state)
            return "Generated final structured report."

        return "Workflow complete."
