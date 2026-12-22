"""Agrochemical Recommendation Agent delegating strictly to TreatmentRetrievalService."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy.orm import Session

from backend.app.services.treatment_retrieval_service import (
    ApprovedAgrochemicalUsageRecord,
    ResearchTreatmentRecord,
    TreatmentRetrievalService,
)


@dataclass(frozen=True)
class AgrochemicalRecommendationResult:
    """Structured result returned by the Agrochemical Recommendation Agent."""

    crop_name: str
    disease_name: str
    is_verified: bool
    verification_status: Literal["verified", "unavailable"]
    message: str
    official_regulatory_usages: list[ApprovedAgrochemicalUsageRecord] = field(
        default_factory=list
    )
    supporting_research_treatments: list[ResearchTreatmentRecord] = field(
        default_factory=list
    )
    error: str | None = None


class AgrochemicalRecommendationAgent:
    """Retrieves verified official agrochemical recommendations without LLM generation."""

    def __init__(self, retrieval_service: TreatmentRetrievalService | None = None) -> None:
        self._retrieval_service = retrieval_service or TreatmentRetrievalService()

    def recommend(
        self,
        *,
        prediction_status: str,
        crop_name: str | None,
        disease_name: str | None,
        session: Session | None = None,
    ) -> AgrochemicalRecommendationResult:
        """Retrieve verified agrochemical usages only for reliable disease predictions."""
        clean_crop = crop_name.strip() if isinstance(crop_name, str) else ""
        clean_disease = disease_name.strip() if isinstance(disease_name, str) else ""

        if prediction_status != "reliable_prediction":
            return AgrochemicalRecommendationResult(
                crop_name=clean_crop,
                disease_name=clean_disease,
                is_verified=False,
                verification_status="unavailable",
                message=(
                    "Agrochemical retrieval and recommendation are withheld because the disease "
                    "prediction is uncertain."
                ),
                official_regulatory_usages=[],
                supporting_research_treatments=[],
                error=None,
            )

        if not clean_crop or not clean_disease:
            return AgrochemicalRecommendationResult(
                crop_name=clean_crop,
                disease_name=clean_disease,
                is_verified=False,
                verification_status="unavailable",
                message=(
                    "Verified treatment information is unavailable because crop name or disease "
                    "name is missing."
                ),
                official_regulatory_usages=[],
                supporting_research_treatments=[],
                error="Missing crop_name or disease_name.",
            )

        retrieval_result = self._retrieval_service.retrieve_treatments(
            crop_name=clean_crop,
            disease_name=clean_disease,
            session=session,
        )

        return AgrochemicalRecommendationResult(
            crop_name=retrieval_result.crop_name,
            disease_name=retrieval_result.disease_name,
            is_verified=retrieval_result.is_verified,
            verification_status=retrieval_result.verification_status,
            message=retrieval_result.message,
            official_regulatory_usages=retrieval_result.official_regulatory_usages,
            supporting_research_treatments=retrieval_result.supporting_research_treatments,
            error=retrieval_result.error,
        )
