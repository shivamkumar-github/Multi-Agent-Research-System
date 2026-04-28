from app.pipelines.research_pipeline import QueryNormalizationPipeline
from app.tools.tavily_tool import rank_and_filter_results
from app.schemas.outputs import SearchResult


def test_query_normalization_adds_question_mark():
    pipeline = QueryNormalizationPipeline()

    assert pipeline.invoke("  latest NIM model routing  ") == "latest NIM model routing?"


def test_search_filtering_deduplicates_and_ranks():
    results = [
        SearchResult(url="https://example.com/a#section", title="NVIDIA NIM research", score=0.4),
        SearchResult(url="https://example.com/a", title="Duplicate", score=0.9),
        SearchResult(url="https://example.com/image.png", title="Binary asset", score=1.0),
        SearchResult(url="https://example.com/b", title="Qwen Coder NIM", snippet="research model", score=0.5),
    ]

    filtered = rank_and_filter_results(results, query="NVIDIA NIM Qwen research", limit=3)

    assert [item.url for item in filtered] == ["https://example.com/b", "https://example.com/a"]
