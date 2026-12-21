"""Image Validation Agent for deterministic pre-inference image quality checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from backend.app.routes.prediction import MAX_IMAGE_PIXELS, MIN_IMAGE_SIDE_PIXELS

logger = logging.getLogger(__name__)

DEFAULT_BLUR_REJECT_THRESHOLD = 20.0
DEFAULT_BLUR_UNCERTAIN_THRESHOLD = 60.0
DEFAULT_MIN_BRIGHTNESS = 25.0
DEFAULT_LOW_BRIGHTNESS_UNCERTAIN = 45.0
DEFAULT_MAX_BRIGHTNESS = 240.0

LEAF_SUITABILITY_NOTE = (
    "Blur and brightness checks do not verify that the image contains a plant leaf; "
    "plant/leaf suitability detection is a future capability."
)


@dataclass(frozen=True)
class ImageValidationResult:
    """Structured output returned by the Image Validation Agent."""

    validation_status: Literal["accepted", "rejected", "uncertain"]
    is_valid: bool
    quality_metrics: dict[str, Any]
    warning_message: str | None
    rejection_reason: str | None


class ImageValidationAgent:
    """Performs deterministic image-quality checks on a decoded PIL RGB image."""

    def __init__(
        self,
        *,
        min_side_pixels: int = MIN_IMAGE_SIDE_PIXELS,
        max_image_pixels: int = MAX_IMAGE_PIXELS,
        blur_reject_threshold: float = DEFAULT_BLUR_REJECT_THRESHOLD,
        blur_uncertain_threshold: float = DEFAULT_BLUR_UNCERTAIN_THRESHOLD,
        min_brightness: float = DEFAULT_MIN_BRIGHTNESS,
        low_brightness_uncertain: float = DEFAULT_LOW_BRIGHTNESS_UNCERTAIN,
        max_brightness: float = DEFAULT_MAX_BRIGHTNESS,
    ) -> None:
        self.min_side_pixels = int(min_side_pixels)
        self.max_image_pixels = int(max_image_pixels)
        self.blur_reject_threshold = float(blur_reject_threshold)
        self.blur_uncertain_threshold = float(blur_uncertain_threshold)
        self.min_brightness = float(min_brightness)
        self.low_brightness_uncertain = float(low_brightness_uncertain)
        self.max_brightness = float(max_brightness)

    def validate(self, image: Image.Image) -> ImageValidationResult:
        """Validate a decoded PIL RGB image for dimensions, blur, and brightness."""
        if not isinstance(image, Image.Image):
            return ImageValidationResult(
                validation_status="rejected",
                is_valid=False,
                quality_metrics={"leaf_suitability_checked": False},
                warning_message=None,
                rejection_reason="Input is not a valid PIL Image.",
            )

        try:
            width, height = image.size
            if width <= 0 or height <= 0:
                return ImageValidationResult(
                    validation_status="rejected",
                    is_valid=False,
                    quality_metrics={
                        "width": width,
                        "height": height,
                        "leaf_suitability_checked": False,
                    },
                    warning_message=None,
                    rejection_reason="Image has invalid zero or negative dimensions.",
                )

            if width < self.min_side_pixels or height < self.min_side_pixels:
                return ImageValidationResult(
                    validation_status="rejected",
                    is_valid=False,
                    quality_metrics={
                        "width": width,
                        "height": height,
                        "leaf_suitability_checked": False,
                    },
                    warning_message=None,
                    rejection_reason=(
                        f"Image dimensions ({width}x{height}) are below the minimum "
                        f"{self.min_side_pixels}x{self.min_side_pixels} pixels."
                    ),
                )

            if width * height > self.max_image_pixels:
                return ImageValidationResult(
                    validation_status="rejected",
                    is_valid=False,
                    quality_metrics={
                        "width": width,
                        "height": height,
                        "leaf_suitability_checked": False,
                    },
                    warning_message=None,
                    rejection_reason=(
                        f"Image exceeds the {self.max_image_pixels:,}-pixel safety limit."
                    ),
                )

            rgb_image = image if image.mode == "RGB" else image.convert("RGB")
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
            gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)

            laplacian_variance = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 4)
            mean_brightness = round(float(np.mean(gray)), 4)
        except Exception as exc:
            logger.warning("Image quality validation failed: %s", type(exc).__name__)
            return ImageValidationResult(
                validation_status="rejected",
                is_valid=False,
                quality_metrics={"leaf_suitability_checked": False},
                warning_message=None,
                rejection_reason="Image could not be processed for quality validation.",
            )

        metrics: dict[str, Any] = {
            "width": width,
            "height": height,
            "laplacian_variance": laplacian_variance,
            "mean_brightness": mean_brightness,
            "leaf_suitability_checked": False,
        }

        if laplacian_variance < self.blur_reject_threshold:
            return ImageValidationResult(
                validation_status="rejected",
                is_valid=False,
                quality_metrics=metrics,
                warning_message=None,
                rejection_reason=(
                    f"Image is too blurry for reliable analysis "
                    f"(Laplacian variance {laplacian_variance:.2f} < {self.blur_reject_threshold:.2f})."
                ),
            )

        if mean_brightness < self.min_brightness:
            return ImageValidationResult(
                validation_status="rejected",
                is_valid=False,
                quality_metrics=metrics,
                warning_message=None,
                rejection_reason=(
                    f"Image is too dark for reliable analysis "
                    f"(mean brightness {mean_brightness:.2f} < {self.min_brightness:.2f})."
                ),
            )

        if mean_brightness > self.max_brightness:
            return ImageValidationResult(
                validation_status="rejected",
                is_valid=False,
                quality_metrics=metrics,
                warning_message=None,
                rejection_reason=(
                    f"Image is overly bright or washed out "
                    f"(mean brightness {mean_brightness:.2f} > {self.max_brightness:.2f})."
                ),
            )

        uncertain_reasons: list[str] = []
        if laplacian_variance < self.blur_uncertain_threshold:
            uncertain_reasons.append(
                f"moderate blur detected (Laplacian variance {laplacian_variance:.2f})"
            )
        if mean_brightness < self.low_brightness_uncertain:
            uncertain_reasons.append(
                f"low lighting detected (mean brightness {mean_brightness:.2f})"
            )

        if uncertain_reasons:
            return ImageValidationResult(
                validation_status="uncertain",
                is_valid=True,
                quality_metrics=metrics,
                warning_message=(
                    f"Image quality is borderline ({'; '.join(uncertain_reasons)}). "
                    f"Consider retaking a sharper, well-lit photo. {LEAF_SUITABILITY_NOTE}"
                ),
                rejection_reason=None,
            )

        return ImageValidationResult(
            validation_status="accepted",
            is_valid=True,
            quality_metrics=metrics,
            warning_message=LEAF_SUITABILITY_NOTE,
            rejection_reason=None,
        )
