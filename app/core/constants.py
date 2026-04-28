"""Project-wide constants."""

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "qwen/qwen3-coder-480b-a35b-instruct"

DEFAULT_MAX_SEARCH_RESULTS = 6
DEFAULT_MAX_PAGES_TO_SCRAPE = 5
DEFAULT_MAX_AGENT_ITERATIONS = 8
DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_LLM_MAX_TOKENS = 2500

MAX_DOCUMENT_CHARS = 18_000
MIN_USEFUL_DOCUMENT_CHARS = 350
HTTP_USER_AGENT = (
    "Mozilla/5.0 (compatible; MultiAgentResearchBot/0.1; "
    "+https://github.com/example/multi-agent-research-system)"
)

SUPPORTED_ACTIONS = {
    "search",
    "scrape",
    "analyze",
    "verify",
    "refine",
    "report",
    "finish",
}
