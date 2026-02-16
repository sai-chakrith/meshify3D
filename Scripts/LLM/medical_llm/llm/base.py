from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    """

    @abstractmethod
    def ask(self, question: str, context: str) -> str:
        """
        Generates an answer to a question based on the provided context.

        Args:
            question: The user's question.
            context: The context retrieved from the knowledge base.

        Returns:
            The generated answer.
        """
        pass
