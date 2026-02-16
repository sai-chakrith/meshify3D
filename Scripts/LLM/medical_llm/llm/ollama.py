import ollama
from .base import LLMProvider
from config import settings


class OllamaProvider(LLMProvider):
    """
    LLM provider for Ollama.
    """

    def __init__(self):
        self.client = ollama.Client(host=settings.OLLAMA_HOST)
        self.model = settings.OLLAMA_MODEL

    def ask(self, question: str, context: str) -> str:
        """
        Generates an answer using Ollama.
        """
        prompt = f"""
        Context:
        {context}

        Question:
        {question}

        Based on the context, please provide a comprehensive answer to the question.
        """
        try:
            response = self.client.generate(model=self.model, prompt=prompt)
            return response["response"]
        except Exception as e:
            return f"An error occurred with Ollama: {e}"
