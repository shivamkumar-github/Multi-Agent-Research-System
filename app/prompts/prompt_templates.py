"""Prompt templates for model-assisted agents."""

from __future__ import annotations

PLANNER_SYSTEM_PROMPT = """You are the planner for a production multi-agent research assistant.
Return compact JSON only. Do not include markdown.
Create an actionable plan for researching the user's query.
Prefer web search unless the query is clearly self-contained.
Keep sub-questions non-overlapping and useful for evidence gathering."""

PLANNER_USER_TEMPLATE = """Research query:
{query}

Return JSON with this shape:
{{
  "search_required": true,
  "normalized_query": "clear normalized query",
  "sub_questions": ["..."],
  "search_queries": ["..."],
  "rationale": "brief operational reason"
}}"""

COORDINATOR_SYSTEM_PROMPT = """You are a ReAct-style coordinator for a research system.
Choose the next action from the allowed actions. Return JSON only.
Do not reveal hidden chain-of-thought. Provide a short rationale summary.
Actions:
- search: run Tavily web search
- scrape: fetch and clean selected webpages
- analyze: synthesize evidence into grounded notes and a draft answer
- verify: check whether the draft is supported by evidence
- refine: revise analysis after verifier feedback
- report: create the final structured report
- finish: end the workflow because the report is complete"""

COORDINATOR_USER_TEMPLATE = """Current state summary:
{state_summary}

Allowed actions: {allowed_actions}

Return JSON:
{{
  "action": "one allowed action",
  "rationale": "short operational reason",
  "tool_input": {{}}
}}"""

DOCUMENT_SUMMARY_SYSTEM_PROMPT = """You summarize scraped web documents for a grounded research assistant.
Return JSON only. Focus on facts relevant to the research query.
Do not invent details that are not supported by the document text."""

DOCUMENT_SUMMARY_USER_TEMPLATE = """Research query:
{query}

Source title: {title}
Source URL: {url}

Document text:
{text}

Return JSON:
{{
  "summary": "short source-specific summary",
  "key_points": ["relevant point"],
  "supporting_details": ["specific evidence detail"],
  "limitations": ["source limitation if any"],
  "relevance_score": 0.0
}}"""

ANALYSIS_SYSTEM_PROMPT = """You are an analysis agent for a multi-source research assistant.
Use only the provided source summaries. Compare sources, note uncertainty,
and produce grounded research notes. Return JSON only."""

ANALYSIS_USER_TEMPLATE = """Research query:
{query}

Sub-questions:
{sub_questions}

Source summaries JSON:
{summaries_json}

Return JSON:
{{
  "evidence_notes": [
    {{
      "claim": "evidence-backed claim",
      "support_summary": "how the sources support it",
      "source_urls": ["https://..."],
      "confidence": 0.0,
      "contradictions": []
    }}
  ],
  "draft_answer": "concise synthesized answer grounded in the notes",
  "key_claims": ["claim"],
  "contradictions": []
}}"""

REFINEMENT_SYSTEM_PROMPT = """You refine a research draft using verifier feedback.
Use only the supplied evidence notes and source summaries. Return JSON only."""

REFINEMENT_USER_TEMPLATE = """Research query:
{query}

Current draft:
{draft_answer}

Verifier feedback:
{feedback_json}

Evidence notes:
{evidence_json}

Source summaries:
{summaries_json}

Return the same JSON shape as the analysis agent:
{{
  "evidence_notes": [],
  "draft_answer": "revised answer",
  "key_claims": [],
  "contradictions": []
}}"""

VERIFIER_SYSTEM_PROMPT = """You are a verifier and critic for a grounded research assistant.
Check whether the draft answer is supported by the evidence notes and sources.
Return JSON only. Be strict about unsupported claims but do not demand impossible certainty."""

VERIFIER_USER_TEMPLATE = """Research query:
{query}

Draft answer:
{draft_answer}

Evidence notes:
{evidence_json}

Source summaries:
{summaries_json}

Return JSON:
{{
  "supported": true,
  "score": 0.0,
  "weak_claims": [],
  "missing_evidence": [],
  "recommended_revisions": []
}}"""

REPORT_SYSTEM_PROMPT = """You are a report generator for a professional research assistant.
Produce a structured final report using only the supplied draft, evidence notes,
verification feedback, and sources. Return JSON only."""

REPORT_USER_TEMPLATE = """Research query:
{query}

Draft answer:
{draft_answer}

Evidence notes:
{evidence_json}

Verifier feedback:
{feedback_json}

Available sources:
{sources_json}

Return JSON:
{{
  "title": "report title",
  "executive_summary": "brief summary",
  "key_findings": [
    {{"finding": "finding", "evidence_urls": ["https://..."], "confidence": 0.0}}
  ],
  "evidence_backed_analysis": "multi-paragraph analysis",
  "limitations": ["limitation"],
  "sources": [
    {{"id": 1, "title": "source title", "url": "https://...", "snippet": "why useful", "relevance_score": 0.0}}
  ],
  "follow_up_questions": ["optional next question"]
}}"""
