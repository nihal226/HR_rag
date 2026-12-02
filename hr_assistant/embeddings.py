
"""
Initialize and return the Jina embeddings model.
"""

from langchain_community.embeddings import JinaEmbeddings
from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def get_embeddings_model():
    """
    Return a Jina embeddings model.
    Reads JINA_API_KEY from the environment.
    """

    logger.info("Initializing embedding model: %s", config.EMBEDDING_MODEL_NAME)

    try:
        embeddings = JinaEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME
        )

        logger.info("Embedding model initialized successfully")

        return embeddings

    except Exception:
        logger.exception("Failed to initialize embedding model")
        raise
