"""Reusable Google Gemini service using the Interactions API."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

# Load environment variables from .env if present without overriding existing process env vars.
load_dotenv(override=False)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 30.0


class GeminiServiceError(Exception):
    """Base exception for Gemini service failures."""


class GeminiConfigurationError(GeminiServiceError):
    """Raised when required Gemini configuration is missing or invalid."""


class GeminiAPIError(GeminiServiceError):
    """Raised when the Gemini Interactions API call fails."""


class GeminiTimeoutError(GeminiAPIError):
    """Raised when the Gemini Interactions API request times out."""


class GeminiEmptyResponseError(GeminiServiceError):
    """Raised when Gemini returns an empty or missing output_text."""


class GeminiService:
    """Thin, reusable wrapper around the Google GenAI Interactions API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: Any | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GOOGLE_API_KEY")
        self._api_key = resolved_key.strip() if resolved_key else ""

        resolved_model = model if model is not None else os.getenv("GEMINI_MODEL")
        self.model = (
            resolved_model.strip()
            if resolved_model and resolved_model.strip()
            else DEFAULT_GEMINI_MODEL
        )

        if timeout <= 0:
            raise GeminiConfigurationError("Gemini request timeout must be positive.")
        self.timeout = float(timeout)

        if client is not None:
            self._client = client
        else:
            if not self._api_key:
                raise GeminiConfigurationError(
                    "GOOGLE_API_KEY is missing. Set GOOGLE_API_KEY in the environment."
                )
            self._client = genai.Client(api_key=self._api_key)

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Generate text from Gemini using client.interactions.create()."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        target_model = model.strip() if model and model.strip() else self.model
        target_timeout = self.timeout if timeout is None else float(timeout)
        if target_timeout <= 0:
            raise GeminiConfigurationError("Gemini request timeout must be positive.")

        try:
            response = self._client.interactions.create(
                model=target_model,
                input=prompt,
                timeout=target_timeout,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            logger.warning("Gemini Interactions API request timed out after %.1fs", target_timeout)
            raise GeminiTimeoutError("Gemini request timed out.") from exc
        except genai_errors.APIError as exc:
            logger.error("Gemini Interactions API returned an error: %s", type(exc).__name__)
            raise GeminiAPIError("Gemini API request failed.") from exc
        except Exception as exc:
            logger.error("Unexpected error calling Gemini Interactions API: %s", type(exc).__name__)
            raise GeminiAPIError("Gemini API request failed.") from exc

        output_text = getattr(response, "output_text", None) if response is not None else None
        if not isinstance(output_text, str) or not output_text.strip():
            logger.warning("Gemini Interactions API returned an empty response.")
            raise GeminiEmptyResponseError("Gemini returned an empty response.")

        return output_text.strip()
