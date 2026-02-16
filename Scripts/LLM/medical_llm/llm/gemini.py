import google.generativeai as genai
from .base import LLMProvider
from config import settings


class GeminiProvider(LLMProvider):
    """
    LLM provider for Google Gemini.
    """

    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set in the environment.")
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel("gemini-pro")

    def ask(self, question: str, context: str) -> str:
        """
        Generates an answer using Gemini.
        """
        prompt = f"""
        Context:
        {context}

        Question:
        {question}

        Based on the context, please provide a comprehensive answer to the question.
        """
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"An error occurred with the Gemini API: {e}"
