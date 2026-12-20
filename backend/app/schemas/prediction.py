"""Response models for the crop disease prediction endpoint."""

from typing import Literal

from pydantic import BaseModel, Field


class TopPrediction(BaseModel):
    class_name: str
    confidence: float = Field(
        ge=0,
        le=100,
        description="Model score expressed as a percentage; not a calibrated probability.",
    )


class PredictionResponse(BaseModel):
    success: bool
    prediction_status: Literal["reliable_prediction", "uncertain_prediction"]
    predicted_disease: str | None = None
    confidence: float = Field(
        ge=0,
        le=100,
        description="Top model score expressed as a percentage; not a calibrated probability.",
    )
    top_predictions: list[TopPrediction]
    warning_message: str | None = None
