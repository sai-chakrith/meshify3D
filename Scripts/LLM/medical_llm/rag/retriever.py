import json
from thefuzz import process
from config import settings


class Retriever:
    """
    Retrieves the best matching question-answer pair from the dataset.
    """

    def __init__(self):
        try:
            with open(settings.DATA_FILE_PATH, "r") as f:
                self.data = json.load(f)
            self.questions = [item["question"] for item in self.data]
        except FileNotFoundError:
            print(f"Error: Data file not found at {settings.DATA_FILE_PATH}")
            self.data = []
            self.questions = []
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from {settings.DATA_FILE_PATH}")
            self.data = []
            self.questions = []

    def find_best_match(self, user_question: str) -> dict | None:
        """
        Finds the best matching question in the dataset.

        Args:
            user_question: The user's question.

        Returns:
            The best matching Q&A pair, or None if no match is found.
        """
        if not self.questions:
            return None

        best_match = process.extractOne(user_question, self.questions)

        if not best_match or best_match[1] < 60:  # a similarity score threshold
            return None

        matched_question = best_match[0]
        for item in self.data:
            if item["question"] == matched_question:
                return item
        return None
