
"""
Create a search tool for retrieving information from HR policy documents.
"""

from langchain.tools import tool
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def create_search_tool(retriever):
    """
    Return a tool function that searches the HR policy document.
    """

    @tool
    def search_hr_policy(question: str) -> str:
        """
        Search the HR policy document for information about leave,
        work from home, attendance, and other HR policies.
        """

        logger.info("HR policy search called with query: %s", question)

        try:
            matching_chunks = retriever.invoke(question)

            logger.info(
                "Retrieved %d matching chunks for HR policy query",
                len(matching_chunks)
            )

            if not matching_chunks:
                logger.warning("No relevant HR policy information found")
                return "No relevant information found in the HR policy document."

            result = "\n\n".join(
                chunk.page_content for chunk in matching_chunks
            )

            logger.info("Successfully returned HR policy search results")

            return result

        except Exception:
            logger.exception("Failed to search HR policy document")
            raise

    return search_hr_policy
