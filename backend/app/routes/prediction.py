
import logging
import os
import warnings
from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.app.services.model_service import crop_disease_model
from backend.app.schemas.prediction import PredictionResponse

router = APIRouter(prefix="/api", tags=["Crop Disease Prediction"])
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MIN_IMAGE_SIDE_PIXELS = 32

try:
    CONFIDENCE_THRESHOLD_PERCENT = float(
        os.getenv("AGRODISEASE_CONFIDENCE_THRESHOLD_PERCENT", "60")
    )
except ValueError as exc:
    raise RuntimeError(
        "AGRODISEASE_CONFIDENCE_THRESHOLD_PERCENT must be numeric"
    ) from exc
if not 0 <= CONFIDENCE_THRESHOLD_PERCENT <= 100:
    raise RuntimeError(
        "AGRODISEASE_CONFIDENCE_THRESHOLD_PERCENT must be between 0 and 100"
    )

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


def decode_upload(contents: bytes) -> Image.Image:
    """Verify image bytes and return an RGB image fit for model preprocessing."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(contents)) as probe:
                if probe.format not in ALLOWED_FORMATS:
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported image format. Upload a JPG, PNG, or WEBP image.",
                    )
                width, height = probe.size
                if width < MIN_IMAGE_SIDE_PIXELS or height < MIN_IMAGE_SIDE_PIXELS:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Image dimensions must be at least {MIN_IMAGE_SIDE_PIXELS} × {MIN_IMAGE_SIDE_PIXELS} pixels.",
                    )
                if width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel safety limit.",
                    )
                probe.verify()

            with Image.open(BytesIO(contents)) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported image format. Upload a JPG, PNG, or WEBP image.",
                    )
                image.load()
                return image.convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel safety limit.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        ) from exc


@router.post("/predict")
async def predict_disease(
    file: UploadFile = File(...),
) -> PredictionResponse:
    if (file.content_type or "").lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG, or WEBP image."
        )

    contents = await file.read(MAX_UPLOAD_BYTES + 1)

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

    image = decode_upload(contents)
    try:
        predictions = crop_disease_model.predict(image, top_k=3)
    except Exception as exc:
        logger.exception("Crop disease inference failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed.",
        ) from exc

    if not predictions:
        logger.error("Crop disease model returned no predictions")
        raise HTTPException(status_code=500, detail="Prediction could not be completed.")

    top_prediction = predictions[0]
    confidence = float(top_prediction["confidence"])
    is_reliable = confidence >= CONFIDENCE_THRESHOLD_PERCENT
    status = "reliable_prediction" if is_reliable else "uncertain_prediction"
    warning = "Model confidence is an uncalibrated score, not a calibrated probability."
    if not is_reliable:
        warning = (
            f"The top model score is below the {CONFIDENCE_THRESHOLD_PERCENT:g}% review threshold. "
            "This is not a confirmed diagnosis. Model confidence is not a calibrated probability."
        )

    return PredictionResponse(
        success=True,
        prediction_status=status,
        predicted_disease=top_prediction["class_name"] if is_reliable else None,
        confidence=confidence,
        top_predictions=predictions,
        warning_message=warning,
    )
