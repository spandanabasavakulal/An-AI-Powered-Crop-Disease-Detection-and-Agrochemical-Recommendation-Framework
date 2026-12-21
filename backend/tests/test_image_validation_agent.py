"""Unit tests for ImageValidationAgent."""

from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from backend.app.agents.image_validation_agent import ImageValidationAgent


def _sharp_well_lit_image(size: tuple[int, int] = (128, 128)) -> Image.Image:
    """Create a high-contrast checkerboard RGB image with normal brightness."""
    height, width = size[1], size[0]
    y_idx, x_idx = np.indices((height, width))
    pattern = (((x_idx // 8) + (y_idx // 8)) % 2) * 160 + 40
    rgb = np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _blurry_flat_image(size: tuple[int, int] = (128, 128), value: int = 128) -> Image.Image:
    """Create a uniform-color RGB image with zero edge variance (maximally blurry)."""
    rgb = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def test_image_validation_agent_accepts_sharp_well_lit_image():
    agent = ImageValidationAgent()
    result = agent.validate(_sharp_well_lit_image())

    assert result.validation_status == "accepted"
    assert result.is_valid is True
    assert result.rejection_reason is None
    assert result.quality_metrics["width"] == 128
    assert result.quality_metrics["height"] == 128
    assert result.quality_metrics["laplacian_variance"] >= agent.blur_uncertain_threshold
    assert result.quality_metrics["leaf_suitability_checked"] is False
    assert "do not verify that the image contains a plant leaf" in (result.warning_message or "")


def test_image_validation_agent_rejects_blurry_image():
    agent = ImageValidationAgent()
    result = agent.validate(_blurry_flat_image(value=120))

    assert result.validation_status == "rejected"
    assert result.is_valid is False
    assert result.rejection_reason is not None
    assert "blurry" in result.rejection_reason.lower()
    assert result.quality_metrics["laplacian_variance"] == 0.0


def test_image_validation_agent_rejects_dark_image():
    # Add texture so it fails on brightness rather than blur.
    agent = ImageValidationAgent()
    y_idx, x_idx = np.indices((128, 128))
    pattern = (((x_idx // 4) + (y_idx // 4)) % 2) * 18 + 2
    rgb = np.stack([pattern, pattern, pattern], axis=-1).astype(np.uint8)
    dark_textured = Image.fromarray(rgb, mode="RGB")

    result = agent.validate(dark_textured)

    assert result.validation_status == "rejected"
    assert result.is_valid is False
    assert result.rejection_reason is not None
    assert "dark" in result.rejection_reason.lower()
    assert result.quality_metrics["mean_brightness"] < agent.min_brightness


def test_image_validation_agent_rejects_unsuitable_small_dimensions():
    agent = ImageValidationAgent()
    small_image = _sharp_well_lit_image(size=(24, 24))

    result = agent.validate(small_image)

    assert result.validation_status == "rejected"
    assert result.is_valid is False
    assert result.rejection_reason is not None
    assert "below the minimum" in result.rejection_reason.lower()


def test_image_validation_agent_rejects_invalid_non_pil_input():
    agent = ImageValidationAgent()
    result = agent.validate("not-a-pil-image")  # type: ignore[arg-type]

    assert result.validation_status == "rejected"
    assert result.is_valid is False
    assert result.rejection_reason == "Input is not a valid PIL Image."


def test_image_validation_agent_handles_corrupted_image_processing_error():
    agent = ImageValidationAgent()
    broken_image = MagicMock(spec=Image.Image)
    broken_image.size = (128, 128)
    broken_image.mode = "RGB"
    broken_image.__array__ = MagicMock(side_effect=OSError("corrupted pixel buffer"))

    result = agent.validate(broken_image)

    assert result.validation_status == "rejected"
    assert result.is_valid is False
    assert result.rejection_reason == "Image could not be processed for quality validation."


def test_image_validation_agent_marks_borderline_quality_as_uncertain(monkeypatch):
    agent = ImageValidationAgent()
    monkeypatch.setattr(
        "backend.app.agents.image_validation_agent.cv2.Laplacian",
        lambda gray, ddepth: MagicMock(var=lambda: 35.0),
    )

    result = agent.validate(_sharp_well_lit_image())

    assert result.validation_status == "uncertain"
    assert result.is_valid is True
    assert result.rejection_reason is None
    assert "borderline" in (result.warning_message or "").lower()
