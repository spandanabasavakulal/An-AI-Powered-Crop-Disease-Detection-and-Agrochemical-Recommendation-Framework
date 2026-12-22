"""Deterministic Treatment Retrieval Service backed by SQLite and SQLAlchemy."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload, selectinload

from backend.app.database.connection import SessionLocal
from backend.app.database.models import (
    ApprovedUsage,
    Crop,
    Disease,
    EvidenceSource,
    Treatment,
    TreatmentEvidence,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceSourceRecord:
    """Serialized evidence source metadata."""

    title: str
    source_organization: str
    source_url: str
    evidence_category: Literal["official_regulatory", "scientific_research"]
    publication_date: str | None
    verification_status: str


@dataclass(frozen=True)
class ApprovedAgrochemicalUsageRecord:
    """Official regulatory/product-label agrochemical usage record."""

    crop_name: str
    disease_name: str
    active_ingredient: str
    chemical_class: str | None
    mode_of_action: str | None
    formulation: str | None
    jurisdiction: str
    label_registration_number: str
    label_reference: str | None
    dosage_instruction: str | None
    application_method: str | None
    pre_harvest_interval_status: Literal["specified", "not_applicable", "not_available"]
    pre_harvest_interval_days: int | None
    verification_status: str
    evidence_source: EvidenceSourceRecord
    last_verified_at: datetime | None = None
    valid_until: date | None = None


@dataclass(frozen=True)
class ResearchTreatmentRecord:
    """Supporting research or cultural treatment record (not pesticide authorization)."""

    title: str
    treatment_type: str
    summary: str
    verification_status: str
    evidence_sources: list[EvidenceSourceRecord] = field(default_factory=list)
    is_regulatory_authorization: bool = False


@dataclass(frozen=True)
class TreatmentRetrievalResult:
    """Structured retrieval result distinguishing official regulatory vs. research evidence."""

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


def _is_verified_status(status: str | None) -> bool:
    return isinstance(status, str) and status.strip().lower() == "verified"


def _is_non_empty(value: str | None) -> bool:
    return isinstance(value, str) and bool(value.strip())


DEFAULT_MAX_VERIFICATION_AGE_DAYS = 365


def _is_valid_phi_pair(status: str | None, days: int | None) -> bool:
    if not isinstance(status, str):
        return False
    normalized = status.strip().lower()
    if normalized == "specified":
        return not isinstance(days, bool) and isinstance(days, int) and days >= 0
    if normalized == "not_applicable":
        return days is None
    return False


def _normalize_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _serialize_source(source: EvidenceSource) -> EvidenceSourceRecord:
    return EvidenceSourceRecord(
        title=source.title,
        source_organization=source.source_organization,
        source_url=source.source_url,
        evidence_category=source.evidence_category,  # type: ignore[arg-type]
        publication_date=source.publication_date.isoformat() if source.publication_date else None,
        verification_status=source.verification_status,
    )


def _is_valid_official_usage(
    usage: ApprovedUsage,
    *,
    today: date | None = None,
    max_verification_age_days: int = DEFAULT_MAX_VERIFICATION_AGE_DAYS,
) -> bool:
    """Verify official regulatory source, verification statuses, freshness, and required label fields."""
    if not _is_verified_status(usage.verification_status):
        return False

    current_date = today or date.today()
    if usage.valid_until is not None and usage.valid_until < current_date:
        return False

    last_verified = _normalize_utc(usage.last_verified_at)
    if last_verified is None:
        return False
    now_utc = datetime.combine(current_date, datetime.max.time(), tzinfo=timezone.utc)
    if now_utc - last_verified > timedelta(days=max_verification_age_days):
        return False

    if not _is_non_empty(usage.formulation):
        return False
    if not _is_non_empty(usage.jurisdiction):
        return False
    if not _is_non_empty(usage.label_registration_number):
        return False
    if not _is_non_empty(usage.label_reference):
        return False
    if not _is_non_empty(usage.dosage_instruction):
        return False
    if not _is_non_empty(usage.application_method):
        return False
    if not _is_valid_phi_pair(usage.pre_harvest_interval_status, usage.pre_harvest_interval_days):
        return False

    chem = usage.agrochemical
    if chem is None or not _is_non_empty(chem.active_ingredient):
        return False

    source = usage.evidence_source
    if source is None:
        return False
    if source.evidence_category != "official_regulatory":
        return False
    if not _is_verified_status(source.verification_status):
        return False
    if not _is_non_empty(source.source_organization) or not _is_non_empty(source.source_url):
        return False

    return True


class TreatmentRetrievalService:
    """Retrieves verified official label usages and supporting research treatments from SQLite."""

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
        *,
        max_verification_age_days: int = DEFAULT_MAX_VERIFICATION_AGE_DAYS,
    ) -> None:
        self._session_factory = session_factory
        self._max_verification_age_days = int(max_verification_age_days)

    def retrieve_treatments(
        self,
        *,
        crop_name: str,
        disease_name: str,
        session: Session | None = None,
    ) -> TreatmentRetrievalResult:
        """Retrieve treatment and approved agrochemical evidence for a crop and disease."""
        if not _is_non_empty(crop_name) or not _is_non_empty(disease_name):
            return TreatmentRetrievalResult(
                crop_name=crop_name.strip() if isinstance(crop_name, str) else "",
                disease_name=disease_name.strip() if isinstance(disease_name, str) else "",
                is_verified=False,
                verification_status="unavailable",
                message="Verified treatment information is unavailable without valid crop and disease names.",
                error="Invalid crop_name or disease_name.",
            )

        normalized_crop = crop_name.strip()
        normalized_disease = disease_name.strip()

        if session is not None:
            return self._retrieve_with_session(session, normalized_crop, normalized_disease)

        try:
            with self._session_factory() as db_session:
                return self._retrieve_with_session(db_session, normalized_crop, normalized_disease)
        except SQLAlchemyError as exc:
            logger.warning("Database error during treatment retrieval: %s", type(exc).__name__)
            return TreatmentRetrievalResult(
                crop_name=normalized_crop,
                disease_name=normalized_disease,
                is_verified=False,
                verification_status="unavailable",
                message="Verified treatment information is temporarily unavailable due to a database error.",
                error="Database retrieval failed.",
            )
        except Exception as exc:
            logger.warning("Unexpected error during treatment retrieval: %s", type(exc).__name__)
            return TreatmentRetrievalResult(
                crop_name=normalized_crop,
                disease_name=normalized_disease,
                is_verified=False,
                verification_status="unavailable",
                message="Verified treatment information is temporarily unavailable.",
                error="Database retrieval failed.",
            )

    def _retrieve_with_session(
        self,
        db_session: Session,
        crop_name: str,
        disease_name: str,
    ) -> TreatmentRetrievalResult:
        try:
            crops = db_session.scalars(
                select(Crop)
                .where(func.lower(Crop.name) == crop_name.lower())
                .order_by(Crop.id.asc())
            ).all()
            if not crops:
                return TreatmentRetrievalResult(
                    crop_name=crop_name,
                    disease_name=disease_name,
                    is_verified=False,
                    verification_status="unavailable",
                    message="Verified treatment information is unavailable for this crop and disease.",
                )

            crop_by_id = {c.id: c.name for c in crops}
            crop_ids = list(crop_by_id.keys())
            diseases = db_session.scalars(
                select(Disease)
                .where(
                    Disease.crop_id.in_(crop_ids),
                    func.lower(Disease.name) == disease_name.lower(),
                )
                .order_by(Disease.id.asc())
            ).all()
            if not diseases:
                return TreatmentRetrievalResult(
                    crop_name=crop_name,
                    disease_name=disease_name,
                    is_verified=False,
                    verification_status="unavailable",
                    message="Verified treatment information is unavailable for this crop and disease.",
                )

            disease_by_id = {d.id: d.name for d in diseases}
            disease_ids = list(disease_by_id.keys())

            raw_usages = db_session.scalars(
                select(ApprovedUsage)
                .options(
                    joinedload(ApprovedUsage.agrochemical),
                    joinedload(ApprovedUsage.evidence_source),
                )
                .where(
                    ApprovedUsage.crop_id.in_(crop_ids),
                    ApprovedUsage.disease_id.in_(disease_ids),
                )
                .order_by(ApprovedUsage.id.asc())
            ).all()

            official_usages: list[ApprovedAgrochemicalUsageRecord] = []
            seen_usage_keys: set[tuple[str, str, str, str]] = set()
            today = date.today()
            for usage in raw_usages:
                if not _is_valid_official_usage(
                    usage,
                    today=today,
                    max_verification_age_days=self._max_verification_age_days,
                ):
                    continue
                dedupe_key = (
                    usage.agrochemical.active_ingredient.strip().lower(),
                    (usage.formulation or "").strip().lower(),
                    usage.jurisdiction.strip().lower(),
                    (usage.label_registration_number or "").strip().lower(),
                )
                if dedupe_key in seen_usage_keys:
                    continue
                seen_usage_keys.add(dedupe_key)
                official_usages.append(
                    ApprovedAgrochemicalUsageRecord(
                        crop_name=crop_by_id.get(usage.crop_id, crop_name),
                        disease_name=disease_by_id.get(usage.disease_id, disease_name),
                        active_ingredient=usage.agrochemical.active_ingredient,
                        chemical_class=usage.agrochemical.chemical_class,
                        mode_of_action=usage.agrochemical.mode_of_action,
                        formulation=usage.formulation,
                        jurisdiction=usage.jurisdiction,
                        label_registration_number=usage.label_registration_number or "",
                        label_reference=usage.label_reference,
                        dosage_instruction=usage.dosage_instruction,
                        application_method=usage.application_method,
                        pre_harvest_interval_status=usage.pre_harvest_interval_status,  # type: ignore[arg-type]
                        pre_harvest_interval_days=usage.pre_harvest_interval_days,
                        verification_status="verified",
                        evidence_source=_serialize_source(usage.evidence_source),
                        last_verified_at=_normalize_utc(usage.last_verified_at),
                        valid_until=usage.valid_until,
                    )
                )

            raw_treatments = db_session.scalars(
                select(Treatment)
                .options(
                    selectinload(Treatment.evidence_links).joinedload(
                        TreatmentEvidence.evidence_source
                    )
                )
                .where(Treatment.disease_id.in_(disease_ids))
                .order_by(Treatment.id.asc())
            ).all()

            research_treatments: list[ResearchTreatmentRecord] = []
            seen_treatment_titles: set[str] = set()
            for treatment in raw_treatments:
                if not _is_verified_status(treatment.verification_status):
                    continue
                research_sources: list[EvidenceSourceRecord] = []
                for link in treatment.evidence_links:
                    src = link.evidence_source
                    if (
                        src is not None
                        and src.evidence_category == "scientific_research"
                        and _is_verified_status(link.verification_status)
                        and _is_verified_status(src.verification_status)
                        and _is_non_empty(src.source_organization)
                        and _is_non_empty(src.source_url)
                    ):
                        research_sources.append(_serialize_source(src))

                if not research_sources:
                    continue

                title_key = treatment.title.strip().lower()
                if title_key in seen_treatment_titles:
                    continue
                seen_treatment_titles.add(title_key)
                research_treatments.append(
                    ResearchTreatmentRecord(
                        title=treatment.title,
                        treatment_type=treatment.treatment_type,
                        summary=treatment.summary,
                        verification_status="verified",
                        evidence_sources=research_sources,
                        is_regulatory_authorization=False,
                    )
                )

            if official_usages:
                return TreatmentRetrievalResult(
                    crop_name=crop_name,
                    disease_name=disease_name,
                    is_verified=True,
                    verification_status="verified",
                    message="Verified official regulatory treatment information retrieved.",
                    official_regulatory_usages=official_usages,
                    supporting_research_treatments=research_treatments,
                )

            if research_treatments:
                return TreatmentRetrievalResult(
                    crop_name=crop_name,
                    disease_name=disease_name,
                    is_verified=False,
                    verification_status="unavailable",
                    message=(
                        "Verified official regulatory/product-label treatment information is "
                        "unavailable. Only supporting scientific research records were found, which "
                        "do not authorize pesticide usage."
                    ),
                    official_regulatory_usages=[],
                    supporting_research_treatments=research_treatments,
                )

            return TreatmentRetrievalResult(
                crop_name=crop_name,
                disease_name=disease_name,
                is_verified=False,
                verification_status="unavailable",
                message="Verified treatment information is unavailable for this crop and disease.",
                official_regulatory_usages=[],
                supporting_research_treatments=[],
            )
        except SQLAlchemyError as exc:
            logger.warning("Database error during treatment query: %s", type(exc).__name__)
            return TreatmentRetrievalResult(
                crop_name=crop_name,
                disease_name=disease_name,
                is_verified=False,
                verification_status="unavailable",
                message="Verified treatment information is temporarily unavailable due to a database error.",
                error="Database retrieval failed.",
            )
        except Exception as exc:
            logger.warning("Unexpected error during treatment query: %s", type(exc).__name__)
            return TreatmentRetrievalResult(
                crop_name=crop_name,
                disease_name=disease_name,
                is_verified=False,
                verification_status="unavailable",
                message="Verified treatment information is temporarily unavailable.",
                error="Database retrieval failed.",
            )
