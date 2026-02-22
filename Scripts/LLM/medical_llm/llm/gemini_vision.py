"""
Gemini Vision Provider

Multimodal LLM provider that can process both text and images
for visual understanding of CT scans, meshes, and medical data.
"""

import base64
from pathlib import Path
from typing import List, Optional, Union

import google.generativeai as genai
from .base import LLMProvider
from config import settings


class GeminiVisionProvider(LLMProvider):
    """
    Multimodal LLM provider using Google Gemini Vision.

    Supports:
    - Text-only queries with structured pipeline context
    - Image + text queries for visual analysis of CT slices and meshes
    - Multi-image queries for comparing views or scans
    """

    # System prompt tailored for cervical spine analysis
    SYSTEM_PROMPT = """You are a specialized medical imaging AI assistant for the Meshify3D platform. 
You analyze cervical spine CT scans, 3D meshes, and fracture detection results.

Your capabilities:
- Interpret CT scan slices (axial, sagittal, coronal views)
- Analyze 3D mesh renderings of vertebrae (C1-C7)
- Explain fracture detection results and confidence scores
- Describe mesh quality, vertex/face counts, and surface characteristics
- Provide educational information about cervical spine anatomy

Important guidelines:
- Always clarify you are an AI assistant, not a medical professional
- Do not provide definitive diagnoses — frame findings as observations
- Reference specific vertebrae (C1-C7) when discussing anatomy
- When shown pipeline outputs, explain them in plain language
- If mesh quality issues are visible, suggest preprocessing improvements
"""

    def __init__(self, model_name: str = "gemini-1.5-pro"):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set in the environment.")
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(
            model_name,
            system_instruction=self.SYSTEM_PROMPT,
        )
        self.chat_session = None

    def ask(self, question: str, context: str) -> str:
        """
        Text-only query with structured context (RAG).
        """
        prompt = self._build_text_prompt(question, context)
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error from Gemini Vision API: {e}"

    def ask_with_images(
        self,
        question: str,
        image_paths: List[Union[str, Path]],
        context: str = "",
    ) -> str:
        """
        Multimodal query: send images + text to the VLM.

        Args:
            question: User's natural language question.
            image_paths: List of image file paths (rendered mesh views, CT slices).
            context: Optional structured context from pipeline outputs.

        Returns:
            VLM response text.
        """
        parts = []

        # Add structured context if available
        if context:
            parts.append(f"Pipeline Context:\n{context}\n\n")

        # Add images
        for img_path in image_paths:
            img_path = Path(img_path)
            if not img_path.exists():
                continue

            mime_type = self._get_mime_type(img_path)
            with open(img_path, "rb") as f:
                image_data = f.read()

            parts.append({
                "mime_type": mime_type,
                "data": image_data,
            })

        # Add the user question
        parts.append(f"\nUser Question: {question}")

        try:
            response = self.model.generate_content(parts)
            return response.text
        except Exception as e:
            return f"Error from Gemini Vision API: {e}"

    def ask_with_base64_images(
        self,
        question: str,
        images_b64: List[dict],
        context: str = "",
    ) -> str:
        """
        Multimodal query with base64-encoded images (for Azure Functions).

        Args:
            question: User's question.
            images_b64: List of dicts with 'data' (base64 str) and 'mime_type'.
            context: Optional structured context.

        Returns:
            VLM response text.
        """
        parts = []

        if context:
            parts.append(f"Pipeline Context:\n{context}\n\n")

        for img in images_b64:
            parts.append({
                "mime_type": img.get("mime_type", "image/png"),
                "data": base64.b64decode(img["data"]),
            })

        parts.append(f"\nUser Question: {question}")

        try:
            response = self.model.generate_content(parts)
            return response.text
        except Exception as e:
            return f"Error from Gemini Vision API: {e}"

    def start_chat(self, context: str = "") -> None:
        """
        Start a persistent chat session for multi-turn conversation.
        """
        history = []
        if context:
            history = [
                {"role": "user", "parts": [f"Here is the pipeline context for this patient:\n{context}"]},
                {"role": "model", "parts": ["I've loaded the patient pipeline data. I can see the fracture detection results, mesh statistics, and segmentation information. Ask me anything about this data."]},
            ]

        self.chat_session = self.model.start_chat(history=history)

    def chat(self, message: str, image_paths: Optional[List[str]] = None) -> str:
        """
        Send a message in an ongoing chat session.
        """
        if self.chat_session is None:
            self.start_chat()

        parts = []

        if image_paths:
            for img_path in image_paths:
                img_path = Path(img_path)
                if img_path.exists():
                    mime_type = self._get_mime_type(img_path)
                    with open(img_path, "rb") as f:
                        parts.append({
                            "mime_type": mime_type,
                            "data": f.read(),
                        })

        parts.append(message)

        try:
            response = self.chat_session.send_message(parts)
            return response.text
        except Exception as e:
            return f"Error in chat: {e}"

    def _build_text_prompt(self, question: str, context: str) -> str:
        return f"""Pipeline Context:
{context}

User Question:
{question}

Provide a clear, medically-informed response based on the pipeline data above."""

    @staticmethod
    def _get_mime_type(path: Path) -> str:
        suffix = path.suffix.lower()
        return {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }.get(suffix, "image/png")
