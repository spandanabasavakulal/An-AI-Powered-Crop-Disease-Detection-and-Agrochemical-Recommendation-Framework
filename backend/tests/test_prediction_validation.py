from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app
from backend.app.routes import prediction


client = TestClient(app)


def encoded_image(image_format: str = "PNG", size: tuple[int, int] = (96, 96)) -> bytes:
    stream = BytesIO()
    Image.new("RGB", size, color=(30, 120, 45)).save(stream, format=image_format)
    return stream.getvalue()


def model_predictions(confidence: float) -> list[dict[str, str | float]]:
    class_names = prediction.crop_disease_model.class_names
    return [
        {"class_name": class_names[index], "confidence": score}
        for index, score in enumerate((confidence, 20.0, 10.0))
    ]


def test_high_confidence_prediction_is_reliable_and_preserves_top_three(monkeypatch):
    monkeypatch.setattr(
        prediction.crop_disease_model,
        "predict",
        lambda image, top_k=3: model_predictions(82.5)[:top_k],
    )

    response = client.post(
        "/api/predict",
        files={"file": ("leaf.png", encoded_image(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["prediction_status"] == "reliable_prediction"
    assert body["predicted_disease"] == model_predictions(82.5)[0]["class_name"]
    assert body["confidence"] == 82.5
    assert len(body["top_predictions"]) == 3
    assert "not a calibrated probability" in body["warning_message"]


def test_low_confidence_is_uncertain_and_does_not_confirm_disease(monkeypatch):
    monkeypatch.setattr(
        prediction.crop_disease_model,
        "predict",
        lambda image, top_k=3: model_predictions(59.99)[:top_k],
    )

    response = client.post(
        "/api/predict",
        files={"file": ("leaf.png", encoded_image(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_status"] == "uncertain_prediction"
    assert body["predicted_disease"] is None
    assert body["confidence"] == 59.99
    assert len(body["top_predictions"]) == 3
    assert "not a confirmed diagnosis" in body["warning_message"]


def test_unsupported_image_content_type_is_rejected():
    response = client.post(
        "/api/predict",
        files={"file": ("leaf.gif", b"GIF89a", "image/gif")},
    )

    assert response.status_code == 400
    assert "JPG, PNG, or WEBP" in response.json()["detail"]


def test_corrupted_image_is_rejected():
    response = client.post(
        "/api/predict",
        files={"file": ("leaf.png", b"not a valid image", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid or corrupted image."


def test_empty_upload_is_rejected():
    response = client.post(
        "/api/predict",
        files={"file": ("leaf.png", b"", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."


def test_unsuitable_small_image_is_rejected():
    response = client.post(
        "/api/predict",
        files={"file": ("leaf.png", encoded_image(size=(20, 20)), "image/png")},
    )

    assert response.status_code == 422


def test_health_endpoint_remains_available():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
