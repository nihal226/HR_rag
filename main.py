
"""
Main entry point for the HR Policy Assistant.
Builds the agent and runs demo questions.
"""

from hr_assistant.pipeline import ask, build_hr_assistant
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def main():
    """Build the HR assistant and test it with demo questions."""

    logger.info("Starting HR Policy Assistant")

    print("\nBuilding the HR Policy Assistant...")

    try:
        agent = build_hr_assistant()

        logger.info("HR Policy Assistant is ready")

        print("Assistant ready!\n")

        demo_questions = [
            "How many paid annual leave days do I get?",
            "What is the notice period during probation?",
            "Can I work from home every day?",
        ]

        for question in demo_questions:

            print("=" * 60)
            print("QUESTION:", question)
            print("-" * 60)

            logger.info("Processing demo question: %s", question)

            try:
                answer = ask(agent, question)

                print("ANSWER:", answer)

                logger.info("Successfully answered the question")

            except Exception:
                logger.exception("Failed to answer question: %s", question)
                print("ERROR: Unable to generate an answer.")

            print("=" * 60)
            print()

        logger.info("HR Policy Assistant demo completed")

    except Exception:
        logger.exception("Failed to start HR Policy Assistant")
        print("ERROR: Failed to initialize the HR assistant.")


if __name__ == "__main__":
    main()
