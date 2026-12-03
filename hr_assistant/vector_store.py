
"""
Store chunk embeddings in FAISS so we can search them later.
"""

import os

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger

logger = get_logger(__name__)



def build_vector_store(chunks):
    """
    Embed every chunk and store vectors in Qdrant Cloud.
    """

    logger.info(
        "Building Qdrant Cloud vector store with %d chunks",
        len(chunks)
    )

    try:
        embeddings_model = get_embeddings_model()

        vector_store = QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings_model,
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY,
            collection_name=config.QDRANT_COLLECTION_NAME,
        )

        logger.info("Qdrant Cloud vector store built successfully")

        return vector_store

    except Exception:
        logger.exception("Failed to build Qdrant Cloud vector store")
        raise




# Load previously saved vector store

def load_vector_store():
    """
    Connect to an existing Qdrant Cloud collection.
    """

    logger.info(
        "Loading Qdrant Cloud vector store: %s",
        config.QDRANT_COLLECTION_NAME
    )

    try:
        embeddings_model = get_embeddings_model()

        vector_store = QdrantVectorStore.from_existing_collection(
            embedding=embeddings_model,
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY,
            collection_name=config.QDRANT_COLLECTION_NAME
        )

        logger.info("Qdrant Cloud vector store loaded successfully")

        return vector_store

    except Exception:
        logger.exception("Failed to load Qdrant Cloud vector store")
        raise



# Check whether vector store exists

def vector_store_exists() -> bool:
    """
    Check if the Qdrant Cloud collection already exists.
    """

    try:
        client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )

        exists = client.collection_exists(
            collection_name=config.QDRANT_COLLECTION_NAME
        )

        logger.info("Qdrant vector store exists: %s", exists)

        return exists

    except Exception:
        logger.exception("Failed to check Qdrant collection existence")
        raise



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
