
"""
Store chunk embeddings in FAISS so we can search them later.
"""

import os

from langchain_community.vectorstores import FAISS
from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


# Build vector store using FAISS
def build_vector_store(chunks):
    """
    Embed every chunk and build a searchable FAISS index in memory.
    """

    logger.info("Building FAISS vector store with %d chunks", len(chunks))

    try:
        embeddings_model = get_embeddings_model()

        vector_store = FAISS.from_documents(
            chunks,
            embeddings_model
        )

        logger.info("FAISS vector store built successfully")

        return vector_store

    except Exception:
        logger.exception("Failed to build FAISS vector store")
        raise


# Save vector store locally
def save_vector_store(
    vector_store,
    path: str = config.VECTOR_STORE_PATH
) -> None:
    """
    Save the FAISS index locally so we don't have to rebuild it every time.
    """

    logger.info("Saving FAISS vector store to: %s", path)

    try:
        vector_store.save_local(path)

        logger.info("FAISS vector store saved successfully")

    except Exception:
        logger.exception("Failed to save FAISS vector store")
        raise


# Load previously saved vector store
def load_vector_store(path: str = config.VECTOR_STORE_PATH):
    """
    Load a previously saved FAISS index from local storage.
    """

    logger.info("Loading FAISS vector store from: %s", path)

    try:
        embeddings_model = get_embeddings_model()

        vector_store = FAISS.load_local(
            path,
            embeddings_model,
            allow_dangerous_deserialization=True
        )

        logger.info("FAISS vector store loaded successfully")

        return vector_store

    except Exception:
        logger.exception("Failed to load FAISS vector store")
        raise


# Check whether vector store exists
def vector_store_exists(
    path: str = config.VECTOR_STORE_PATH
) -> bool:
    """
    Check if a saved FAISS index already exists locally.
    """

    exists = os.path.exists(os.path.join(path, "index.faiss"))

    logger.info("FAISS vector store exists: %s", exists)

    return exists


# Convert vector store into a retriever
def get_retriever(
    vector_store,
    k: int = config.TOP_K_RESULTS
):
    """
    Convert a vector store into a retriever that returns
    the top-K matching document chunks.
    """

    logger.info("Creating retriever with top_k=%d", k)

    try:
        retriever = vector_store.as_retriever(
            search_kwargs={"k": k}
        )

        logger.info("Retriever created successfully")

        return retriever

    except Exception:
        logger.exception("Failed to create retriever")
        raise
