"""Unit tests for DiseaseDetectionAgent using a mocked model."""

from unittest.mock import MagicMock

import pytest
from PIL import Image

from backend.app.agents.disease_detection_agent import DiseaseDetectionAgent
from backend.app.routes import prediction as prediction_config


def _sample_image() -> Image.Image:
    return Image.new("RGB", (64, 64), color=(40, 130, 50))


def test_disease_detection_agent_reliable_prediction():
    mock_model = MagicMock()
    mock_model.predict.return_value = [
        {"class_name": "Tomato___Early_blight", "confidence": 87.5},
        {"class_name": "Tomato___Late_blight", "confidence": 8.0},
        {"class_name": "Tomato___healthy", "confidence": 4.5},
    ]
    agent = DiseaseDetectionAgent(model=mock_model)

    image = _sample_image()
    result = agent.detect(image, top_k=3)

    mock_model.predict.assert_called_once_with(image, top_k=3)
    assert result.prediction_status == "reliable_prediction"
    assert result.predicted_disease == "Tomato___Early_blight"
    assert result.confidence == 87.5
    assert len(result.top_predictions) == 3
    assert "not a calibrated probability" in result.warning_message
    assert result.error is None


def test_disease_detection_agent_below_threshold_is_uncertain_and_preserves_top_predictions():
    threshold = prediction_config.CONFIDENCE_THRESHOLD_PERCENT
    below_threshold = round(threshold - 0.01, 2)

    mock_model = MagicMock()
    mock_model.predict.return_value = [
        {"class_name": "Potato___Early_blight", "confidence": below_threshold},
        {"class_name": "Potato___Late_blight", "confidence": 25.0},
        {"class_name": "Potato___healthy", "confidence": 10.0},
    ]
    agent = DiseaseDetectionAgent(model=mock_model)

    result = agent.detect(_sample_image())

    assert result.prediction_status == "uncertain_prediction"
    assert result.predicted_disease is None
    assert result.confidence == below_threshold
    assert len(result.top_predictions) == 3
    assert result.top_predictions[0]["class_name"] == "Potato___Early_blight"
    assert "not a confirmed diagnosis" in result.warning_message
    assert result.error is None


def test_disease_detection_agent_respects_configured_threshold_monkeypatch(monkeypatch):
    monkeypatch.setattr(prediction_config, "CONFIDENCE_THRESHOLD_PERCENT", 80.0)

    mock_model = MagicMock()
    mock_model.predict.return_value = [
        {"class_name": "Apple___Apple_scab", "confidence": 75.0},
    ]
    agent = DiseaseDetectionAgent(model=mock_model)

    result = agent.detect(_sample_image())

    assert result.prediction_status == "uncertain_prediction"
    assert result.predicted_disease is None
    assert "80%" in result.warning_message


def test_disease_detection_agent_handles_inference_exception():
    mock_model = MagicMock()
    mock_model.predict.side_effect = RuntimeError("Model tensor mismatch")
    agent = DiseaseDetectionAgent(model=mock_model)

    result = agent.detect(_sample_image())

    assert result.prediction_status == "uncertain_prediction"
    assert result.predicted_disease is None
    assert result.confidence == 0.0
    assert result.top_predictions == []
    assert "not a confirmed diagnosis" in result.warning_message
    assert result.error == "Inference failed (RuntimeError)."


@pytest.mark.parametrize(
    "invalid_output",
    [
        [],
        None,
        [{"class_name": "Apple___Apple_scab", "confidence": float("nan")}],
        [{"class_name": "Apple___Apple_scab", "confidence": float("inf")}],
        [{"class_name": "Apple___Apple_scab", "confidence": -1.0}],
        [{"class_name": "Apple___Apple_scab", "confidence": 101.0}],
        [{"class_name": "", "confidence": 90.0}],
        ["not-a-dict"],
    ],
)
def test_disease_detection_agent_handles_invalid_or_non_finite_scores(invalid_output):
    mock_model = MagicMock()
    mock_model.predict.return_value = invalid_output
    agent = DiseaseDetectionAgent(model=mock_model)

    result = agent.detect(_sample_image())

    assert result.prediction_status == "uncertain_prediction"
    assert result.predicted_disease is None
    assert result.confidence == 0.0
    assert result.top_predictions == []
    assert result.error == "Invalid model prediction output."


def test_disease_detection_agent_rejects_non_pil_image():
    mock_model = MagicMock()
    agent = DiseaseDetectionAgent(model=mock_model)

    result = agent.detect("not-an-image")  # type: ignore[arg-type]

    mock_model.predict.assert_not_called()
    assert result.prediction_status == "uncertain_prediction"
    assert result.predicted_disease is None
    assert result.error == "Invalid image input."
