import base64
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json

import openai
from anthropic import Anthropic
import google.generativeai as genai
from PIL import Image
import requests


class AIVisionService(ABC):
    """Abstract base class for AI vision services."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self._reference_cache = {}  # Cache for reference images
        self._setup_client()

    @abstractmethod
    def _setup_client(self):
        """Initialize the AI service client."""
        pass

    @abstractmethod
    def compare_faces(self, reference_image: str, frame_image: str) -> Tuple[bool, float]:
        """Compare faces in reference image vs frame image.

        Returns:
            Tuple of (is_match, confidence_score)
        """
        pass

    def _encode_image_base64(self, image_path: str) -> str:
        """Encode image to base64 string."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def _encode_image_base64_cached(self, image_path: str) -> str:
        """Encode image to base64 string with caching."""
        if image_path not in self._reference_cache:
            self._reference_cache[image_path] = self._encode_image_base64(image_path)
        return self._reference_cache[image_path]

    def _get_image_mime_type(self, image_path: str) -> str:
        """Get MIME type of image."""
        ext = Path(image_path).suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp'
        }
        return mime_types.get(ext, 'image/jpeg')


class OpenAIVisionService(AIVisionService):
    """OpenAI GPT-4 Vision service for face comparison."""

    def _setup_client(self):
        api_key = self.api_key or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")

        self.client = openai.OpenAI(api_key=api_key)

    def compare_faces(self, reference_image: str, frame_image: str) -> Tuple[bool, float]:
        """Compare faces using OpenAI GPT-4 Vision."""
        try:
            ref_b64 = self._encode_image_base64_cached(reference_image)
            frame_b64 = self._encode_image_base64(frame_image)

            ref_mime = self._get_image_mime_type(reference_image)
            frame_mime = self._get_image_mime_type(frame_image)

            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": """Compare the faces in these two images. Determine if they show the same person.

                                Please respond with a JSON object containing:
                                - "is_match": boolean (true if same person, false otherwise)
                                - "confidence": float between 0.0 and 1.0 indicating confidence in the match
                                - "reasoning": brief explanation of your decision

                                Focus on facial features, bone structure, and distinguishing characteristics.
                                Account for different angles, lighting, and expressions."""
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{ref_mime};base64,{ref_b64}"
                                }
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{frame_mime};base64,{frame_b64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=300
            )

            result_text = response.choices[0].message.content.strip()

            # Try to parse JSON response
            try:
                result = json.loads(result_text)
                is_match = result.get('is_match', False)
                confidence = float(result.get('confidence', 0.0))
                return is_match, confidence
            except json.JSONDecodeError:
                # Fallback: parse text response
                is_match = 'true' in result_text.lower() or 'yes' in result_text.lower()
                confidence = 0.5  # Default confidence when parsing fails
                return is_match, confidence

        except Exception as e:
            print(f"OpenAI API error: {e}")
            return False, 0.0


class GoogleVisionService(AIVisionService):
    """Google Gemini Vision service for face comparison."""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)
        self._pil_cache = {}  # Cache for PIL Image objects

    def _setup_client(self):
        api_key = self.api_key or os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("Google API key required. Set GOOGLE_API_KEY environment variable or pass api_key parameter.")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')

    def _get_pil_image_cached(self, image_path: str):
        """Get PIL Image with caching."""
        if image_path not in self._pil_cache:
            self._pil_cache[image_path] = Image.open(image_path)
        return self._pil_cache[image_path]

    def compare_faces(self, reference_image: str, frame_image: str) -> Tuple[bool, float]:
        """Compare faces using Google Gemini Vision."""
        try:
            ref_image = self._get_pil_image_cached(reference_image)
            frame_image_obj = Image.open(frame_image)

            prompt = """Compare the faces in these two images. Determine if they show the same person.

            Please respond with a JSON object containing:
            - "is_match": boolean (true if same person, false otherwise)
            - "confidence": float between 0.0 and 1.0 indicating confidence in the match
            - "reasoning": brief explanation of your decision

            Focus on facial features, bone structure, and distinguishing characteristics.
            Account for different angles, lighting, and expressions."""

            response = self.model.generate_content([prompt, ref_image, frame_image_obj])
            result_text = response.text.strip()

            # Try to parse JSON response
            try:
                result = json.loads(result_text)
                is_match = result.get('is_match', False)
                confidence = float(result.get('confidence', 0.0))
                return is_match, confidence
            except json.JSONDecodeError:
                # Fallback: parse text response
                is_match = 'true' in result_text.lower() or 'yes' in result_text.lower()
                confidence = 0.5  # Default confidence when parsing fails
                return is_match, confidence

        except Exception as e:
            print(f"Google API error: {e}")
            return False, 0.0


class AnthropicVisionService(AIVisionService):
    """Anthropic Claude Vision service for face comparison."""

    def _setup_client(self):
        api_key = self.api_key or os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY environment variable or pass api_key parameter.")

        self.client = Anthropic(api_key=api_key)

    def compare_faces(self, reference_image: str, frame_image: str) -> Tuple[bool, float]:
        """Compare faces using Anthropic Claude Vision."""
        try:
            ref_b64 = self._encode_image_base64_cached(reference_image)
            frame_b64 = self._encode_image_base64(frame_image)

            ref_mime = self._get_image_mime_type(reference_image)
            frame_mime = self._get_image_mime_type(frame_image)

            message = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=300,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": """Compare the faces in these two images. Determine if they show the same person.

                                Please respond with a JSON object containing:
                                - "is_match": boolean (true if same person, false otherwise)
                                - "confidence": float between 0.0 and 1.0 indicating confidence in the match
                                - "reasoning": brief explanation of your decision

                                Focus on facial features, bone structure, and distinguishing characteristics.
                                Account for different angles, lighting, and expressions."""
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": ref_mime,
                                    "data": ref_b64
                                }
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": frame_mime,
                                    "data": frame_b64
                                }
                            }
                        ]
                    }
                ]
            )

            result_text = message.content[0].text.strip()

            # Try to parse JSON response
            try:
                result = json.loads(result_text)
                is_match = result.get('is_match', False)
                confidence = float(result.get('confidence', 0.0))
                return is_match, confidence
            except json.JSONDecodeError:
                # Fallback: parse text response
                is_match = 'true' in result_text.lower() or 'yes' in result_text.lower()
                confidence = 0.5  # Default confidence when parsing fails
                return is_match, confidence

        except Exception as e:
            print(f"Anthropic API error: {e}")
            return False, 0.0


def get_vision_service(provider: str, api_key: Optional[str] = None) -> AIVisionService:
    """Factory function to get the appropriate vision service."""
    services = {
        'openai': OpenAIVisionService,
        'google': GoogleVisionService,
        'anthropic': AnthropicVisionService
    }

    if provider not in services:
        raise ValueError(f"Unsupported provider: {provider}. Choose from: {list(services.keys())}")

    return services[provider](api_key=api_key)