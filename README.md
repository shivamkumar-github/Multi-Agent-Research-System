# Multi-Agent AI Research System

A production-style Python research assistant that uses a ReAct-style coordinator, Tavily web search, BeautifulSoup scraping, NVIDIA NIM through the OpenAI-compatible SDK, LCEL Runnables for deterministic subflows, FastAPI for service access, and Streamlit for an interactive research UI.

## Project Structure

```text
multi_agent_research_system/
|-- app/
|   |-- agents/
|   |   |-- planner.py
|   |   |-- search_agent.py
|   |   |-- scraper_agent.py
|   |   |-- analysis_agent.py
|   |   |-- verifier_agent.py
|   |   `-- report_agent.py
|   |-- api/
|   |   `-- main.py
|   |-- core/
|   |   |-- config.py
|   |   |-- constants.py
|   |   `-- logging_config.py
|   |-- pipelines/
|   |   |-- extraction_pipeline.py
|   |   |-- report_pipeline.py
|   |   `-- research_pipeline.py
|   |-- prompts/
|   |   `-- prompt_templates.py
|   |-- schemas/
|   |   |-- inputs.py
|   |   |-- outputs.py
|   |   `-- state.py
|   |-- tools/
|   |   |-- llm_client.py
|   |   |-- scraper.py
|   |   `-- tavily_tool.py
|   |-- ui/
|   |   `-- streamlit_app.py
|   `-- main.py
|-- tests/
|-- .env.example
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## What It Does

The system takes a research query and runs an end-to-end workflow:

1. Normalizes the query with LCEL Runnables.
2. Uses a planner agent to create sub-questions and search queries.
3. Runs a bounded ReAct-style coordinator loop with inspectable trace events.
4. Searches the web using Tavily.
5. Scrapes selected pages with `requests` and BeautifulSoup.
6. Summarizes documents, scores evidence, and synthesizes grounded notes.
7. Verifies the draft answer against retrieved evidence.
8. Refines the answer once if the verifier flags weak support.
9. Generates a structured final report with sources and limitations.
10. Renders the result through FastAPI, CLI, or Streamlit.

The code intentionally avoids legacy LangChain Chain classes. LCEL Runnables are used for deterministic subflows, while the LLM is called through NVIDIA NIM's OpenAI-compatible API.

## Requirements

- Python 3.10+
- Tavily API key
- NVIDIA API key for NIM

The configured model is:

```text
qwen/qwen3-coder-480b-a35b-instruct
```

The configured NVIDIA base URL is:

```text
https://integrate.api.nvidia.com/v1
```

## Setup

```bash
cd multi_agent_research_system
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env`:

```env
TAVILY_API_KEY=your_tavily_api_key_here
NVIDIA_API_KEY=your_nvidia_api_key_here
```

Optional rate-limit tuning:

```env
LLM_MAX_RETRIES=2
LLM_MIN_INTERVAL_SECONDS=1.5
LLM_RETRY_BASE_SECONDS=3
LLM_RETRY_MAX_SECONDS=45
LLM_USE_RESPONSE_FORMAT=false
USE_LLM_COORDINATOR=false
```

`USE_LLM_COORDINATOR=false` keeps the ReAct loop deterministic after planning, which reduces unnecessary LLM calls. Set it to `true` if you want the coordinator action choice itself to be model-driven.

## Run the Streamlit UI

```bash
streamlit run app/ui/streamlit_app.py --server.port 8501
```

Open:

```text
http://localhost:8501
```

The Streamlit interface includes query input, run controls, API key status, final report rendering, evidence notes, source tables, trace inspection, raw document viewing, and JSON export.

## Run the FastAPI Server

```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Research request:

```bash
curl -X POST http://localhost:8000/research ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"What are the main tradeoffs of using NVIDIA NIM for enterprise LLM deployment?\",\"max_results\":5,\"max_pages\":4}"
```

On macOS/Linux:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query":"What are the main tradeoffs of using NVIDIA NIM for enterprise LLM deployment?","max_results":5,"max_pages":4}'
```

## Run from CLI

```bash
python -m app.main "What are the main tradeoffs of using NVIDIA NIM for enterprise LLM deployment?" --max-results 5 --max-pages 4
```

## Sample Output Shape

```json
{
  "query": "What are the main tradeoffs of using NVIDIA NIM for enterprise LLM deployment?",
  "report": {
    "title": "Research Report: NVIDIA NIM Enterprise LLM Deployment",
    "executive_summary": "Short executive summary...",
    "key_findings": [
      {
        "finding": "NIM can simplify deployment by packaging optimized inference runtimes behind standard APIs.",
        "evidence_urls": ["https://example.com/source"],
        "confidence": 0.82
      }
    ],
    "evidence_backed_analysis": "Detailed grounded analysis...",
    "limitations": ["The report is limited to sources retrieved during this run."],
    "sources": [
      {
        "id": 1,
        "title": "Source title",
        "url": "https://example.com/source",
        "snippet": "Why this source was useful",
        "relevance_score": 0.9
      }
    ],
    "follow_up_questions": ["What deployment constraints matter most for your environment?"]
  },
  "verification": {
    "supported": true,
    "score": 0.84,
    "weak_claims": [],
    "missing_evidence": [],
    "recommended_revisions": []
  },
  "evidence_notes": [
    {
      "claim": "Evidence-backed claim",
      "support_summary": "How the sources support the claim",
      "source_urls": ["https://example.com/source"],
      "confidence": 0.82,
      "contradictions": []
    }
  ],
  "trace": [
    {
      "actor": "coordinator",
      "action": "search",
      "rationale": "Search is needed before evidence can be collected.",
      "observation": "Collected 5 ranked search results."
    }
  ],
  "raw_documents": null
}
```

## Tests

```bash
pytest
```

The included tests cover deterministic LCEL utilities and scraper cleanup behavior without requiring API keys.

## Architecture Notes

- `PlannerAgent` creates the research plan and controls the ReAct-style action loop.
- The ReAct coordinator defaults to deterministic routing to avoid extra rate-limit pressure, while still logging each action/rationale/observation.
- `SearchAgent` wraps Tavily and exposes a LangChain Core structured tool.
- `ScraperAgent` uses an LCEL extraction pipeline around BeautifulSoup parsing.
- `AnalysisAgent` summarizes documents and synthesizes evidence notes.
- `VerifierAgent` critiques support quality and triggers one refinement pass when needed.
- `ReportGeneratorAgent` creates the final structured report.
- `ResearchState` stores query, sub-questions, retrieved sources, evidence, verification feedback, final answer, and trace metadata.
- `app/ui/streamlit_app.py` gives the project a dedicated interactive UI without duplicating orchestration logic.

This makes the project easy to inspect in interviews: the agent loop is explicit, deterministic pieces are Runnables, side effects are isolated behind tool wrappers, and the same core system powers API, CLI, and Streamlit.
