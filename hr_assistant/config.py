
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def get_secret(key, default=None):
    """Read secrets from Streamlit Cloud or local .env file."""
    try:
        value = st.secrets.get(key)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(key, default)



GROQ_API_KEY = get_secret("GROQ_API_KEY")
JINA_API_KEY = get_secret("JINA_API_KEY")

# LangSmith configuration
LANGSMITH_TRACING = get_secret("LANGSMITH_TRACING", "false")
LANGSMITH_ENDPOINT = get_secret(
    "LANGSMITH_ENDPOINT",
    "https://api.smith.langchain.com"
)
LANGSMITH_API_KEY = get_secret("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = get_secret(
    "LANGSMITH_PROJECT",
    "HR-RAG-Assistant"
)
LANGSMITH_AGENT_ID = get_secret("LANGSMITH_AGENT_ID")

#GUARD MODEL
GUARD_MODEL_NAME="openai/gpt-oss-safeguard-20b"
DATA_FILE_PATH = os.path.join("data", "hr_policy.txt")

#CLOUD VECTOR DB
QDRANT_URL=get_secret("QDRANT_URL")
QDRANT_API_KEY=get_secret("QDRANT_API_KEY")
QDRANT_COLLECTION_NAME=get_secret("QDRANT_COLLECTION_NAME","hr_policy")

LLM_MODEL_NAME = "openai/gpt-oss-120b"

EMBEDDING_MODEL_NAME = "jina-embeddings-v5-text-small"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 50

TOP_K_RESULTS = 3

SYSTEM_PROMPT = (
    "You are a friendly HR assistant. Always use the search_hr_policy tool to look up "
    "facts before answering. If the answer isn't in the search results, say you don't know "
    "instead of guessing."
)


def check_api_keys() -> None:
    """Stop early with a clear message if a required API key is missing."""

    if not GROQ_API_KEY:
        raise ValueError(
            "Missing GROQ_API_KEY. Please add it to Streamlit Secrets."
        )

    if not JINA_API_KEY:
        raise ValueError(
            "Missing JINA_API_KEY. Please add it to Streamlit Secrets."
        )
