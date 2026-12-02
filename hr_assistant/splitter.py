
"""
Split documents into smaller overlapping chunks.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def split_into_chunks(documents):
    """
    Split documents into small, overlapping chunks.
    """

    logger.info(
        "Splitting documents into chunks (chunk_size=%d, chunk_overlap=%d)",
        config.CHUNK_SIZE,
        config.CHUNK_OVERLAP
    )

    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )

        chunks = text_splitter.split_documents(documents)

        logger.info("Successfully split documents into %d chunks", len(chunks))

        return chunks

    except Exception:
        logger.exception("Failed to split documents into chunks")
        raise
