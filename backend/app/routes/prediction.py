
from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.app.services.model_service import crop_disease_model

router = APIRouter(prefix="/api", tags=["Crop Disease Prediction"])


@router.post("/predict")
async def predict_disease(file: UploadFile = File(...)):

    allowed_types = {"image/jpeg", "image/png", "image/webp"}

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG, or WEBP image."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents)).convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    predictions = crop_disease_model.predict(image)

    return {
        "success": True,
        "predicted_disease": predictions[0]["class_name"],
        "confidence": predictions[0]["confidence"],
        "top_predictions": predictions
    }
