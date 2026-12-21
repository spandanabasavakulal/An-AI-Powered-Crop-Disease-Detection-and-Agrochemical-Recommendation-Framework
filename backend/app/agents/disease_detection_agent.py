"""Disease Detection Agent wrapping the EfficientNet-B0 crop disease model."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Literal

from PIL import Image

from backend.app.routes import prediction as prediction_config
from backend.app.services.model_service import crop_disease_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiseaseDetectionResult:
    """Structured output returned by the Disease Detection Agent."""

    prediction_status: Literal["reliable_prediction", "uncertain_prediction"]
    predicted_disease: str | None
    confidence: float
    top_predictions: list[dict[str, Any]]
    warning_message: str
    error: str | None = None


def _is_valid_score(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and 0.0 <= numeric <= 100.0


def _validate_predictions(raw_predictions: Any) -> list[dict[str, Any]] | None:
    """Validate model output entries and return normalized predictions, or None if invalid."""
    if not isinstance(raw_predictions, list) or not raw_predictions:
        return None

    normalized: list[dict[str, Any]] = []
    for item in raw_predictions:
        if not isinstance(item, dict):
            return None
        class_name = item.get("class_name")
        score = item.get("confidence")
        if not isinstance(class_name, str) or not class_name.strip():
            return None
        if not _is_valid_score(score):
            return None
        normalized.append(
            {
                "class_name": class_name.strip(),
                "confidence": float(score),
            }
        )
    return normalized


class DiseaseDetectionAgent:
    """Runs EfficientNet-B0 inference via crop_disease_model and applies confidence gating."""

    def __init__(
        self,
        model: Any | None = None,
        confidence_threshold_percent: float | None = None,
    ) -> None:
        self._model = crop_disease_model if model is None else model
        self._confidence_threshold_override = confidence_threshold_percent

    def _get_confidence_threshold(self) -> float:
        if self._confidence_threshold_override is not None:
            return float(self._confidence_threshold_override)
        return float(prediction_config.CONFIDENCE_THRESHOLD_PERCENT)

    def detect(self, image: Image.Image, *, top_k: int = 3) -> DiseaseDetectionResult:
        """Classify a PIL Image using crop_disease_model and apply threshold validation."""
        if not isinstance(image, Image.Image):
            return DiseaseDetectionResult(
                prediction_status="uncertain_prediction",
                predicted_disease=None,
                confidence=0.0,
                top_predictions=[],
                warning_message=(
                    "Disease detection could not be completed because the input is not a valid image. "
                    "This is not a confirmed diagnosis."
                ),
                error="Invalid image input.",
            )

        try:
            raw_predictions = self._model.predict(image, top_k=top_k)
        except Exception as exc:
            logger.warning("Disease detection inference failed: %s", type(exc).__name__)
            return DiseaseDetectionResult(
                prediction_status="uncertain_prediction",
                predicted_disease=None,
                confidence=0.0,
                top_predictions=[],
                warning_message=(
                    "Disease detection could not be completed due to a model inference error. "
                    "This is not a confirmed diagnosis."
                ),
                error=f"Inference failed ({type(exc).__name__}).",
            )

        predictions = _validate_predictions(raw_predictions)
        if predictions is None:
            logger.warning("Disease detection model returned empty or invalid predictions")
            return DiseaseDetectionResult(
                prediction_status="uncertain_prediction",
                predicted_disease=None,
                confidence=0.0,
                top_predictions=[],
                warning_message=(
                    "Disease detection returned invalid or non-finite scores. "
                    "This is not a confirmed diagnosis."
                ),
                error="Invalid model prediction output.",
            )

        threshold = self._get_confidence_threshold()
        top_prediction = predictions[0]
        confidence = float(top_prediction["confidence"])
        is_reliable = confidence >= threshold

        if is_reliable:
            return DiseaseDetectionResult(
                prediction_status="reliable_prediction",
                predicted_disease=top_prediction["class_name"],
                confidence=confidence,
                top_predictions=predictions,
                warning_message="Model confidence is an uncalibrated score, not a calibrated probability.",
                error=None,
            )

        return DiseaseDetectionResult(
            prediction_status="uncertain_prediction",
            predicted_disease=None,
            confidence=confidence,
            top_predictions=predictions,
            warning_message=(
                f"The top model score is below the {threshold:g}% review threshold. "
                "This is not a confirmed diagnosis. Model confidence is not a calibrated probability."
            ),
            error=None,
        )
