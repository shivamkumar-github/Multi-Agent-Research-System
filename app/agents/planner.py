"""Planner and ReAct-style coordinator agent."""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings, get_settings
from app.prompts.prompt_templates import (
    COORDINATOR_SYSTEM_PROMPT,
    COORDINATOR_USER_TEMPLATE,
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_TEMPLATE,
)
from app.schemas.state import ResearchState
from app.tools.llm_client import LLMClient

logger = logging.getLogger(__name__)

ActionName = Literal["search", "scrape", "analyze", "verify", "refine", "report", "finish"]


class PlannerOutput(BaseModel):
    search_required: bool = True
    normalized_query: str = ""
    sub_questions: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    rationale: str = ""


class CoordinatorDecision(BaseModel):
    action: ActionName
    rationale: str = ""
    tool_input: dict[str, Any] = Field(default_factory=dict)


class PlannerAgent:
    """Plans the task and chooses ReAct-style next actions."""

    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(settings=self.settings)

    def create_plan(self, state: ResearchState) -> PlannerOutput:
        prompt = PLANNER_USER_TEMPLATE.format(query=state.normalized_query or state.original_query)
        try:
            plan = self.llm.complete_json(
                self.llm.messages(PLANNER_SYSTEM_PROMPT, prompt),
                schema=PlannerOutput,
                temperature=0.1,
            )
            assert isinstance(plan, PlannerOutput)
            return self._sanitize_plan(plan, state)
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Planner LLM failed; using fallback plan: %s", exc)
            return self._fallback_plan(state)

    def next_action(self, state: ResearchState) -> CoordinatorDecision:
        allowed = self.allowed_actions(state)
        fallback = self._deterministic_next_action(state, allowed)
        if not self.settings.use_llm_coordinator:
            return fallback

        prompt = COORDINATOR_USER_TEMPLATE.format(
            state_summary=self._state_summary(state),
            allowed_actions=", ".join(allowed),
        )
        try:
            decision = self.llm.complete_json(
                self.llm.messages(COORDINATOR_SYSTEM_PROMPT, prompt),
                schema=CoordinatorDecision,
                temperature=0.0,
                max_tokens=600,
            )
            assert isinstance(decision, CoordinatorDecision)
            if decision.action in allowed:
                return decision
            logger.info("Coordinator chose disallowed action=%s; using fallback.", decision.action)
            return fallback
        except (RuntimeError, ValueError, ValidationError, AssertionError) as exc:
            logger.warning("Coordinator LLM failed; using fallback action: %s", exc)
            return fallback

    def constrain_decision(
        self,
        state: ResearchState,
        decision: CoordinatorDecision,
    ) -> CoordinatorDecision:
        allowed = self.allowed_actions(state)
        if decision.action in allowed:
            return decision
        return self._deterministic_next_action(state, allowed)

    def allowed_actions(self, state: ResearchState) -> list[ActionName]:
        if state.final_answer is not None:
            return ["finish"]
        if state.search_required and not state.search_results:
            return ["search"]
        if state.search_results and not state.scraped_documents:
            return ["scrape"]
        if state.search_required and state.scraped_documents and not state.draft_answer:
            return ["analyze"]
        if not state.search_required and not state.draft_answer:
            return ["analyze"]
        if state.draft_answer and state.verification_feedback is None:
            return ["verify"]
        if (
            state.verification_feedback
            and not state.verification_feedback.supported
            and state.verification_feedback.score < 0.75
            and state.refinements < 1
        ):
            return ["refine", "report"]
        if state.draft_answer and state.final_answer is None:
            return ["report"]
        return ["finish"]

    def _deterministic_next_action(
        self,
        state: ResearchState,
        allowed: list[ActionName],
    ) -> CoordinatorDecision:
        action = allowed[0]
        rationale = {
            "search": "Search is needed before evidence can be collected.",
            "scrape": "Search results are available and page content is needed.",
            "analyze": "Usable evidence is available for synthesis.",
            "verify": "A draft answer exists and needs support checking.",
            "refine": "Verifier found weak support and one refinement pass remains.",
            "report": "The system has enough material to generate the final report.",
            "finish": "The final report is complete.",
        }[action]
        return CoordinatorDecision(action=action, rationale=rationale)

    def _fallback_plan(self, state: ResearchState) -> PlannerOutput:
        query = state.normalized_query or state.original_query
        return PlannerOutput(
            search_required=True,
            normalized_query=query,
            sub_questions=[
                f"What are the most important facts about {query}",
                f"What evidence supports or challenges common claims about {query}",
                f"What limitations or uncertainties should be noted for {query}",
            ],
            search_queries=[query],
            rationale="Fallback plan generated because planner output was unavailable.",
        )

    def _sanitize_plan(self, plan: PlannerOutput, state: ResearchState) -> PlannerOutput:
        query = state.normalized_query or state.original_query
        plan.normalized_query = (plan.normalized_query or query).strip()
        plan.sub_questions = [item.strip() for item in plan.sub_questions if item.strip()][:6]
        plan.search_queries = [item.strip() for item in plan.search_queries if item.strip()][:6]
        if not plan.sub_questions:
            plan.sub_questions = self._fallback_plan(state).sub_questions
        if plan.search_required and not plan.search_queries:
            plan.search_queries = [plan.normalized_query]
        return plan

    @staticmethod
    def _state_summary(state: ResearchState) -> dict[str, Any]:
        return {
            "query": state.normalized_query or state.original_query,
            "sub_questions": state.sub_questions,
            "search_required": state.search_required,
            "search_result_count": len(state.search_results),
            "scraped_document_count": len(state.scraped_documents),
            "usable_document_count": sum(1 for doc in state.scraped_documents if doc.status == "success"),
            "evidence_note_count": len(state.evidence_notes),
            "has_draft_answer": bool(state.draft_answer),
            "verification": state.verification_feedback.model_dump()
            if state.verification_feedback
            else None,
            "has_final_answer": state.final_answer is not None,
            "refinements": state.refinements,
        }
