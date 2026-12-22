"""Treatment Safety Agent for deterministic validation of official agrochemical records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Literal

from backend.app.agents.agrochemical_recommendation_agent import (
    AgrochemicalRecommendationResult,
)
from backend.app.services.treatment_retrieval_service import (
    ApprovedAgrochemicalUsageRecord,
    EvidenceSourceRecord,
)

DEFAULT_MAX_VERIFICATION_AGE_DAYS = 365


@dataclass(frozen=True)
class TreatmentSafetyResult:
    """Structured safety validation output for agrochemical recommendations."""

    safety_status: Literal["approved", "rejected", "unavailable"]
    is_safe_to_present: bool
    validated_treatments: list[ApprovedAgrochemicalUsageRecord] = field(default_factory=list)
    rejected_treatments: list[ApprovedAgrochemicalUsageRecord] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)
    evidence_sources: list[EvidenceSourceRecord] = field(default_factory=list)


def _is_non_empty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_verified_status(status: Any) -> bool:
    return isinstance(status, str) and status.strip().lower() == "verified"


def _is_valid_phi(phi: Any) -> bool:
    return not isinstance(phi, bool) and isinstance(phi, int) and phi >= 0


def _coerce_date(value: date | datetime | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip()[:10])
    return None


def _coerce_utc_datetime(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        parsed = datetime.fromisoformat(value.strip())
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return None


class TreatmentSafetyAgent:
    """Deterministically validates retrieved agrochemical records against official label rules."""

    def __init__(self, *, max_verification_age_days: int = DEFAULT_MAX_VERIFICATION_AGE_DAYS) -> None:
        self.max_verification_age_days = int(max_verification_age_days)

    def validate(
        self,
        recommendation: AgrochemicalRecommendationResult,
        *,
        expected_crop_name: str | None = None,
        expected_disease_name: str | None = None,
        reference_date: date | None = None,
    ) -> TreatmentSafetyResult:
        """Validate AgrochemicalRecommendationResult without calling any LLM."""
        if not isinstance(recommendation, AgrochemicalRecommendationResult):
            return TreatmentSafetyResult(
                safety_status="rejected",
                is_safe_to_present=False,
                rejection_reasons=["Invalid recommendation payload."],
            )

        target_crop = (
            expected_crop_name.strip()
            if isinstance(expected_crop_name, str) and expected_crop_name.strip()
            else recommendation.crop_name.strip()
        )
        target_disease = (
            expected_disease_name.strip()
            if isinstance(expected_disease_name, str) and expected_disease_name.strip()
            else recommendation.disease_name.strip()
        )

        if not target_crop or not target_disease:
            return TreatmentSafetyResult(
                safety_status="rejected",
                is_safe_to_present=False,
                rejected_treatments=list(recommendation.official_regulatory_usages),
                rejection_reasons=["Missing expected crop name or disease name for applicability check."],
            )

        if (
            recommendation.crop_name.strip().lower() != target_crop.lower()
            or recommendation.disease_name.strip().lower() != target_disease.lower()
        ):
            return TreatmentSafetyResult(
                safety_status="rejected",
                is_safe_to_present=False,
                rejected_treatments=list(recommendation.official_regulatory_usages),
                rejection_reasons=[
                    f"Crop/disease mismatch: expected '{target_crop}' / '{target_disease}', "
                    f"got '{recommendation.crop_name}' / '{recommendation.disease_name}'."
                ],
            )

        if not recommendation.official_regulatory_usages:
            reason = (
                recommendation.message
                if _is_non_empty(recommendation.message)
                else "Verified official regulatory treatment information is unavailable."
            )
            return TreatmentSafetyResult(
                safety_status="unavailable",
                is_safe_to_present=False,
                rejection_reasons=[reason],
            )

        if not recommendation.is_verified or not _is_verified_status(recommendation.verification_status):
            return TreatmentSafetyResult(
                safety_status="rejected",
                is_safe_to_present=False,
                rejected_treatments=list(recommendation.official_regulatory_usages),
                rejection_reasons=[
                    "Recommendation is not marked as verified official regulatory guidance."
                ],
            )

        today = reference_date or date.today()
        now_utc = datetime.combine(today, datetime.max.time(), tzinfo=timezone.utc)

        validated: list[ApprovedAgrochemicalUsageRecord] = []
        rejected: list[ApprovedAgrochemicalUsageRecord] = []
        reasons: list[str] = []
        sources: list[EvidenceSourceRecord] = []
        seen_urls: set[str] = set()

        for usage in recommendation.official_regulatory_usages:
            usage_errors = self._validate_usage_record(
                usage,
                expected_crop=target_crop,
                expected_disease=target_disease,
                today=today,
                now_utc=now_utc,
            )
            if usage_errors:
                rejected.append(usage)
                reasons.extend(usage_errors)
                continue

            validated.append(usage)
            src = usage.evidence_source
            if src.source_url not in seen_urls:
                seen_urls.add(src.source_url)
                sources.append(src)

        if not validated:
            return TreatmentSafetyResult(
                safety_status="rejected",
                is_safe_to_present=False,
                validated_treatments=[],
                rejected_treatments=rejected,
                rejection_reasons=reasons,
                evidence_sources=[],
            )

        return TreatmentSafetyResult(
            safety_status="approved",
            is_safe_to_present=True,
            validated_treatments=validated,
            rejected_treatments=rejected,
            rejection_reasons=reasons,
            evidence_sources=sources,
        )

    def _validate_usage_record(
        self,
        usage: ApprovedAgrochemicalUsageRecord,
        *,
        expected_crop: str,
        expected_disease: str,
        today: date,
        now_utc: datetime,
    ) -> list[str]:
        errors: list[str] = []
        label = usage.active_ingredient if _is_non_empty(usage.active_ingredient) else "<unknown>"

        if not _is_verified_status(usage.verification_status):
            errors.append(f"{label}: usage verification_status is not 'verified'.")

        if not _is_non_empty(usage.crop_name) or usage.crop_name.strip().lower() != expected_crop.lower():
            errors.append(f"{label}: record crop '{usage.crop_name}' does not match '{expected_crop}'.")

        if (
            not _is_non_empty(usage.disease_name)
            or usage.disease_name.strip().lower() != expected_disease.lower()
        ):
            errors.append(
                f"{label}: record disease '{usage.disease_name}' does not match '{expected_disease}'."
            )

        src = usage.evidence_source
        if src is None:
            errors.append(f"{label}: missing evidence_source.")
        else:
            if src.evidence_category != "official_regulatory":
                errors.append(
                    f"{label}: evidence_category '{src.evidence_category}' is not official_regulatory."
                )
            if not _is_verified_status(src.verification_status):
                errors.append(f"{label}: evidence_source is not verified.")
            if not _is_non_empty(src.source_organization) or not _is_non_empty(src.source_url):
                errors.append(f"{label}: incomplete evidence_source organization or URL.")

        if not _is_non_empty(usage.active_ingredient):
            errors.append(f"{label}: missing active_ingredient.")
        if not _is_non_empty(usage.formulation):
            errors.append(f"{label}: missing formulation.")
        if not _is_non_empty(usage.jurisdiction):
            errors.append(f"{label}: missing jurisdiction.")
        if not _is_non_empty(usage.label_registration_number):
            errors.append(f"{label}: missing label_registration_number.")
        if not _is_non_empty(usage.label_reference):
            errors.append(f"{label}: missing label_reference.")
        if not _is_non_empty(usage.dosage_instruction):
            errors.append(f"{label}: missing dosage_instruction.")
        if not _is_non_empty(usage.application_method):
            errors.append(f"{label}: missing application_method.")

        phi_status = (
            usage.pre_harvest_interval_status.strip().lower()
            if isinstance(usage.pre_harvest_interval_status, str)
            else ""
        )
        phi_days = usage.pre_harvest_interval_days
        if phi_status == "specified":
            if not _is_valid_phi(phi_days):
                errors.append(f"{label}: missing or invalid pre_harvest_interval_days for 'specified' PHI.")
        elif phi_status == "not_applicable":
            if phi_days is not None:
                errors.append(
                    f"{label}: pre_harvest_interval_days must be None when pre_harvest_interval_status is 'not_applicable'."
                )
            elif not _is_non_empty(usage.label_reference) or src is None or src.evidence_category != "official_regulatory":
                errors.append(
                    f"{label}: official label evidence is required to support 'not_applicable' PHI status."
                )
        elif phi_status == "not_available":
            errors.append(f"{label}: pre_harvest_interval_status is 'not_available' (incomplete safety information).")
        else:
            errors.append(f"{label}: invalid pre_harvest_interval_status '{usage.pre_harvest_interval_status}'.")

        try:
            valid_until = _coerce_date(usage.valid_until)
        except ValueError:
            errors.append(f"{label}: invalid valid_until date format.")
            valid_until = None
        if valid_until is not None and valid_until < today:
            errors.append(f"{label}: official label record expired on {valid_until.isoformat()}.")

        try:
            last_verified_at = _coerce_utc_datetime(usage.last_verified_at)
        except ValueError:
            errors.append(f"{label}: invalid last_verified_at timestamp.")
            last_verified_at = None
        if last_verified_at is None:
            errors.append(f"{label}: missing last_verified_at timestamp.")
        else:
            max_age = timedelta(days=self.max_verification_age_days)
            if now_utc - last_verified_at > max_age:
                errors.append(
                    f"{label}: verification timestamp is older than {self.max_verification_age_days} days."
                )

        return errors
