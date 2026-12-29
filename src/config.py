"""
Config for the SmileyFaceSupport multi-agent system.
"""
# -------------------------------------------------------------
#  Default configs, settings, models and common tools throughout the project
# -------------------------------------------------------------

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI
import logging
from dotenv import load_dotenv
import sys
import os

# -------------------------------------------------------------
#  Load .env
# -------------------------------------------------------------
load_dotenv()

LANGSMITH_PROJECT = "smileyface_support"

# -------------------------------------------------------------
#  Logger
# -------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    """Create a module-level logger with a readable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger

logger = get_logger(__name__)

# -------------------------------------------------------------
#  LangSmith setup
# -------------------------------------------------------------
def enable_langsmith(project: str = LANGSMITH_PROJECT) -> bool:
    """Send LangChain and LangGraph runs to this app's LangSmith project."""
    api_key = os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY", "")
    if not api_key:
        logger.warning("LangSmith tracing is off. Add LANGSMITH_API_KEY to .env.")
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    logger.info("LangSmith tracing enabled (project: %s)", project)
    return True


enable_langsmith()

# ── Validate API key ────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("sk-your"):
    logger.error("OPENAI_API_KEY is missing. Copy .env.example → .env and add your key.")
    sys.exit(1)

NOTION_TOKEN = os.environ.get("NOTION_TOKEN", "").strip()
NOTION_DATABASE_ID = os.environ.get("NOTION_DATABASE_ID", "").strip()
NOTION_DATA_SOURCE_ID = os.environ.get("NOTION_DATA_SOURCE_ID", "").strip()
NOTION_DATABASE_NAME = os.environ.get("NOTION_DATABASE_NAME", "").strip()
if not NOTION_TOKEN:
    logger.warning(
        "NOTION_TOKEN is missing. HR and IT questions can still be answered, "
        "but ticket lookup and ticket creation will fail until the token is added to .env."
    )
elif not (NOTION_DATABASE_ID and NOTION_DATA_SOURCE_ID and NOTION_DATABASE_NAME):
    logger.warning(
        "Notion database settings are missing. Add NOTION_DATABASE_ID, "
        "NOTION_DATA_SOURCE_ID, and NOTION_DATABASE_NAME to .env."
    )

# ── Clients ──────────────────────────────────────────────────
openai_client = OpenAI(api_key=OPENAI_API_KEY)
llm = ChatOpenAI(model="gpt-4o", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

logger.info("OpenAI clients initialised  (model: gpt-4o, embeddings: text-embedding-3-small)")
