
"""
Load documents from the configured data file.
"""

from langchain_community.document_loaders import TextLoader
from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def load_document(file_path: str = config.DATA_FILE_PATH):
    """Load and return documents from the given file."""

    logger.info("Loading document: %s", file_path)

    try:
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()

        logger.info("Successfully loaded %d document(s)", len(documents))

        return documents

    except Exception:
        logger.exception("Failed to load document: %s", file_path)
        raise
