
"""
Connects to the Groq LLM.
"""

from langchain_groq import ChatGroq
from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def get_llm():
    """Return a Groq chat model."""

    logger.info("Initializing Groq LLM: %s", config.LLM_MODEL_NAME)

    try:
        llm = ChatGroq(
            model=config.LLM_MODEL_NAME,
            temperature=0
        )

        logger.info("Groq LLM initialized successfully")

        return llm

    except Exception:
        logger.exception("Failed to initialize Groq LLM")
        raise
