"""Dedicated Streamlit UI for the multi-agent research assistant."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import streamlit as st

from app.core.config import MissingConfigurationError, get_settings
from app.core.logging_config import configure_logging
from app.pipelines.research_pipeline import ResearchPipeline
from app.schemas.inputs import ResearchRequest
from app.schemas.outputs import ResearchResponse


st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

settings = get_settings()
configure_logging(settings.log_level)


def main() -> None:
    initialize_state()
    render_styles()
    render_sidebar()

    st.title("Multi-Agent Research System")

    with st.form("research_form", border=False):
        query = st.text_area(
            "Research query",
            value=st.session_state.get(
                "last_query",
                "What are the main tradeoffs of using NVIDIA NIM for enterprise LLM deployment?",
            ),
            height=110,
            max_chars=2_000,
        )
        submitted = st.form_submit_button("Run research", type="primary", width="stretch")

    if submitted:
        run_research(query)

    response: ResearchResponse | None = st.session_state.get("response")
    if response:
        render_response(response)
    else:
        render_empty_state()


def initialize_state() -> None:
    st.session_state.setdefault("response", None)
    st.session_state.setdefault("last_query", "")
    st.session_state.setdefault("run_history", [])


@st.cache_resource(show_spinner=False)
def get_pipeline() -> ResearchPipeline:
    return ResearchPipeline(settings=settings)


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Run settings")
        st.session_state["max_results"] = st.slider("Search results", min_value=1, max_value=20, value=6)
        st.session_state["max_pages"] = st.slider("Pages to scrape", min_value=1, max_value=20, value=5)
        st.session_state["max_iterations"] = st.slider("Agent iterations", min_value=3, max_value=20, value=8)
        st.session_state["search_depth"] = st.selectbox("Search depth", options=["advanced", "basic"], index=0)
        st.session_state["include_raw_documents"] = st.toggle("Include raw documents", value=False)

        st.divider()
        st.header("Environment")
        env_rows = [
            {"name": "TAVILY_API_KEY", "status": "configured" if settings.tavily_api_key else "missing"},
            {"name": "NVIDIA_API_KEY", "status": "configured" if settings.nvidia_api_key else "missing"},
            {"name": "model", "status": settings.nvidia_model},
        ]
        st.dataframe(env_rows, hide_index=True, width="stretch")

        if st.session_state["run_history"]:
            st.divider()
            st.header("Recent runs")
            for item in reversed(st.session_state["run_history"][-5:]):
                st.caption(f"{item['time']} | {item['query'][:80]}")


def run_research(query: str) -> None:
    cleaned_query = query.strip()
    if not cleaned_query:
        st.warning("Enter a research query.")
        return

    request = ResearchRequest(
        query=cleaned_query,
        max_results=st.session_state["max_results"],
        max_pages=st.session_state["max_pages"],
        include_raw_documents=st.session_state["include_raw_documents"],
        max_iterations=st.session_state["max_iterations"],
        search_depth=st.session_state["search_depth"],
    )

    with st.status("Running research workflow", expanded=True) as status:
        st.write("Planning, searching, scraping, analyzing, verifying, and reporting.")
        try:
            response = get_pipeline().run(request)
        except MissingConfigurationError as exc:
            status.update(label="Configuration error", state="error", expanded=True)
            st.error(str(exc))
            return
        except Exception as exc:
            status.update(label="Research failed", state="error", expanded=True)
            st.exception(exc)
            return

        st.session_state["response"] = response
        st.session_state["last_query"] = cleaned_query
        st.session_state["run_history"].append(
            {
                "time": datetime.now().strftime("%H:%M"),
                "query": cleaned_query,
            }
        )
        status.update(label="Research complete", state="complete", expanded=False)


def render_response(response: ResearchResponse) -> None:
    report = response.report

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.metric("Sources", len(report.sources))
    with col_b:
        st.metric("Findings", len(report.key_findings))
    with col_c:
        st.metric("Evidence notes", len(response.evidence_notes))
    with col_d:
        score = response.verification.score if response.verification else 0.0
        st.metric("Verification", f"{score:.0%}")

    tabs = st.tabs(["Report", "Evidence", "Sources", "Trace", "Raw documents", "JSON"])
    with tabs[0]:
        render_report(response)
    with tabs[1]:
        render_evidence(response)
    with tabs[2]:
        render_sources(response)
    with tabs[3]:
        render_trace(response)
    with tabs[4]:
        render_raw_documents(response)
    with tabs[5]:
        render_json(response)


def render_report(response: ResearchResponse) -> None:
    report = response.report
    st.subheader(report.title)
    st.markdown(report.executive_summary)

    st.markdown("#### Key findings")
    if report.key_findings:
        for finding in report.key_findings:
            with st.container(border=True):
                st.markdown(f"**{finding.finding}**")
                st.caption(f"Confidence: {finding.confidence:.0%}")
                if finding.evidence_urls:
                    st.markdown(format_url_list(finding.evidence_urls))
    else:
        st.info("No key findings were generated.")

    st.markdown("#### Analysis")
    st.markdown(report.evidence_backed_analysis)

    if report.limitations:
        st.markdown("#### Limitations")
        for limitation in report.limitations:
            st.markdown(f"- {limitation}")

    if response.verification:
        st.markdown("#### Verification")
        verification = response.verification
        st.write(
            {
                "supported": verification.supported,
                "score": round(verification.score, 3),
                "weak_claims": verification.weak_claims,
                "missing_evidence": verification.missing_evidence,
                "recommended_revisions": verification.recommended_revisions,
            }
        )

    if report.follow_up_questions:
        st.markdown("#### Follow-up questions")
        for question in report.follow_up_questions:
            st.markdown(f"- {question}")


def render_evidence(response: ResearchResponse) -> None:
    if not response.evidence_notes:
        st.info("No evidence notes were returned.")
        return

    for index, note in enumerate(response.evidence_notes, start=1):
        with st.expander(f"{index}. {note.claim}", expanded=index == 1):
            st.markdown(note.support_summary)
            st.caption(f"Confidence: {note.confidence:.0%}")
            if note.source_urls:
                st.markdown(format_url_list(note.source_urls))
            if note.contradictions:
                st.markdown("Contradictions")
                for contradiction in note.contradictions:
                    st.markdown(f"- {contradiction}")


def render_sources(response: ResearchResponse) -> None:
    if not response.report.sources:
        st.info("No sources were returned.")
        return

    source_rows = [
        {
            "id": source.id,
            "title": source.title,
            "url": source.url,
            "relevance": round(source.relevance_score, 3),
            "snippet": source.snippet,
        }
        for source in response.report.sources
    ]
    st.dataframe(source_rows, hide_index=True, width="stretch")


def render_trace(response: ResearchResponse) -> None:
    if not response.trace:
        st.info("No trace metadata was returned.")
        return

    for step in response.trace:
        label = f"{step.get('actor', 'agent')} | {step.get('action', 'action')}"
        with st.expander(label):
            st.write(
                {
                    "timestamp": step.get("timestamp"),
                    "rationale": step.get("rationale"),
                    "observation": step.get("observation"),
                    "tool_input": step.get("tool_input"),
                    "metadata": step.get("metadata"),
                }
            )


def render_raw_documents(response: ResearchResponse) -> None:
    if not response.raw_documents:
        st.info("Enable raw documents in the sidebar before running research.")
        return

    for document in response.raw_documents:
        with st.expander(f"{document.status.upper()} | {document.title or document.url}"):
            st.caption(document.url)
            if document.error:
                st.warning(document.error)
            st.text_area(
                "Extracted text",
                value=document.text,
                height=260,
                key=f"raw_doc_{document.url}",
                disabled=True,
            )


def render_json(response: ResearchResponse) -> None:
    payload = response.model_dump(mode="json")
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    st.download_button(
        "Download JSON",
        data=text,
        file_name="research_report.json",
        mime="application/json",
        width="stretch",
    )
    st.json(payload)


def render_empty_state() -> None:
    st.info("Enter a query and run the research workflow.")


def render_styles() -> None:
    st.markdown(
        """
        <style>
          .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
          }
          div[data-testid="stMetric"] {
            border: 1px solid rgba(49, 51, 63, 0.12);
            border-radius: 8px;
            padding: 0.75rem 1rem;
          }
          .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_url_list(urls: list[str]) -> str:
    lines = []
    for url in urls:
        safe_url = sanitize_markdown_url(url)
        lines.append(f"- [{safe_url}]({safe_url})")
    return "\n".join(lines)


def sanitize_markdown_url(url: str) -> str:
    return url.replace(")", "%29").replace("(", "%28")


if __name__ == "__main__":
    main()
