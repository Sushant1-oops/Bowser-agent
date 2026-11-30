import os
import sys

try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(_env_path):
        load_dotenv(_env_path)
    else:
        load_dotenv()
except ImportError:
    pass


def _bool(name, default):
    return os.getenv(name, str(default)).lower() in ("1", "true", "yes")


LLM_API_KEY = os.getenv("LLM_API_KEY", "")


def _parse_fallbacks(raw):
    """LLM_FALLBACKS entries: model@base_url[@KEY_ENV_VAR], comma separated."""
    out = []
    for entry in raw.split(","):
        parts = [p.strip() for p in entry.split("@")]
        if len(parts) in (2, 3) and parts[0] and parts[1]:
            out.append(tuple(parts))
    return out


LLM_FALLBACKS = _parse_fallbacks(os.getenv("LLM_FALLBACKS", ""))
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
MAX_ACTIONS = int(os.getenv("MAX_ACTIONS", 30))
# MAX_RETRIES: consecutive failures before giving up — raised from 2 to 4 so the agent
# has room to recover from transient browser hiccups without aborting the whole task.
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 4))
# 420s: heavy sites (multiple 10-20s snapshots) plus LLM retry backoffs need headroom;
# 300s killed tasks that were one or two actions from the answer
TASK_TIMEOUT = int(os.getenv("TASK_TIMEOUT", 420))
MAX_SNAPSHOT_CHARS = int(os.getenv("MAX_SNAPSHOT_CHARS", 12000))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", 45))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", 2))
TOOL_ALLOWLIST = [t.strip() for t in os.getenv(
    "TOOL_ALLOWLIST",
    "browser_navigate,browser_navigate_back,browser_snapshot,browser_click,browser_type,browser_fill_form,"
    "browser_press_key,browser_select_option,browser_find,browser_wait_for,browser_tabs,browser_hover"
).split(",") if t.strip()]
HEADLESS = _bool("HEADLESS", False)
ALLOW_PRIVATE_HOSTS = _bool("ALLOW_PRIVATE_HOSTS", False)
DB_PATH = os.getenv("DB_PATH", "webpilot.db")
MCP_COMMAND = os.getenv("MCP_COMMAND", "npx.cmd" if sys.platform == "win32" else "npx")
MCP_PACKAGE = os.getenv("MCP_PACKAGE", "@playwright/mcp@latest")
MCP_BROWSER = os.getenv("MCP_BROWSER", "chromium")
MCP_ACTION_TIMEOUT = int(os.getenv("MCP_ACTION_TIMEOUT", 15000))
# planner: one LLM call up front turns the task into minimal steps and constrains the
# executor; set PLANNER=false to run the old planless loop
PLANNER = _bool("PLANNER", True)
