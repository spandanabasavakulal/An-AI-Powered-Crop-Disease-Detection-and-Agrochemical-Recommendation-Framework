"""Unit tests for TreatmentSafetyAgent."""

from datetime import date, datetime, timedelta, timezone

import pytest

from backend.app.agents.agrochemical_recommendation_agent import (
    AgrochemicalRecommendationResult,
)
from backend.app.agents.treatment_safety_agent import TreatmentSafetyAgent
from backend.app.services.treatment_retrieval_service import (
    ApprovedAgrochemicalUsageRecord,
    EvidenceSourceRecord,
    ResearchTreatmentRecord,
)

_UNSET = object()


def _official_source(
    *,
    status: str = "verified",
    category: str = "official_regulatory",
    source_url: str = "https://example.gov/labels/azoxystrobin",
) -> EvidenceSourceRecord:
    return EvidenceSourceRecord(
        title="Official Regulatory Label",
        source_organization="Central Insecticides Board",
        source_url=source_url,
        evidence_category=category,  # type: ignore[arg-type]
        publication_date="2025-01-15",
        verification_status=status,
    )


def _valid_usage(
    *,
    crop_name: str = "Tomato",
    disease_name: str = "Early blight",
    active_ingredient: str = "Azoxystrobin",
    formulation: str | None = "23% SC",
    dosage_instruction: str | None = "1 ml per liter of water",
    application_method: str | None = "Foliar spray",
    pre_harvest_interval_status: str = "specified",
    pre_harvest_interval_days: int | None = 3,
    label_registration_number: str = "REG-1001",
    label_reference: str | None = "CIB-TOM-EB-01",
    verification_status: str = "verified",
    source: EvidenceSourceRecord | None = None,
    last_verified_at: datetime | None | object = _UNSET,
    valid_until: date | None = None,
) -> ApprovedAgrochemicalUsageRecord:
    resolved_last_verified = (
        datetime.now(timezone.utc) if last_verified_at is _UNSET else last_verified_at
    )
    return ApprovedAgrochemicalUsageRecord(
        crop_name=crop_name,
        disease_name=disease_name,
        active_ingredient=active_ingredient,
        chemical_class="Strobilurin",
        mode_of_action="QoI fungicide",
        formulation=formulation,
        jurisdiction="IN-CIBRC",
        label_registration_number=label_registration_number,
        label_reference=label_reference,
        dosage_instruction=dosage_instruction,
        application_method=application_method,
        pre_harvest_interval_status=pre_harvest_interval_status,  # type: ignore[arg-type]
        pre_harvest_interval_days=pre_harvest_interval_days,
        verification_status=verification_status,
        evidence_source=source or _official_source(),
        last_verified_at=resolved_last_verified,  # type: ignore[arg-type]
        valid_until=valid_until or (date.today() + timedelta(days=90)),
    )


@pytest.mark.parametrize(
    ("phi_status", "phi_days"),
    [
        ("specified", 3),
        ("not_applicable", None),
    ],
)
def test_treatment_safety_agent_approves_complete_verified_record(phi_status, phi_days):
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified official regulatory treatment information retrieved.",
        official_regulatory_usages=[
            _valid_usage(
                pre_harvest_interval_status=phi_status,
                pre_harvest_interval_days=phi_days,
            )
        ],
        supporting_research_treatments=[
            ResearchTreatmentRecord(
                title="Sanitation Study",
                treatment_type="cultural",
                summary="Remove lower infected leaves.",
                verification_status="verified",
                evidence_sources=[],
                is_regulatory_authorization=False,
            )
        ],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(
        recommendation,
        expected_crop_name="Tomato",
        expected_disease_name="Early blight",
    )

    assert result.safety_status == "approved"
    assert result.is_safe_to_present is True
    assert len(result.validated_treatments) == 1
    assert result.rejected_treatments == []
    assert result.rejection_reasons == []
    assert len(result.evidence_sources) == 1
    assert result.evidence_sources[0].evidence_category == "official_regulatory"


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"formulation": None}, "formulation"),
        ({"formulation": "   "}, "formulation"),
        ({"application_method": None}, "application_method"),
        ({"application_method": ""}, "application_method"),
        ({"dosage_instruction": None}, "dosage_instruction"),
        ({"label_registration_number": ""}, "label_registration_number"),
        ({"label_reference": None}, "label_reference"),
        ({"label_reference": "  "}, "label_reference"),
        ({"pre_harvest_interval_status": "specified", "pre_harvest_interval_days": None}, "pre_harvest_interval_days"),
        ({"pre_harvest_interval_status": "specified", "pre_harvest_interval_days": -2}, "pre_harvest_interval_days"),
        ({"pre_harvest_interval_status": "specified", "pre_harvest_interval_days": True}, "pre_harvest_interval_days"),
        ({"pre_harvest_interval_status": "not_applicable", "pre_harvest_interval_days": 5}, "must be None"),
        ({"pre_harvest_interval_status": "not_available", "pre_harvest_interval_days": None}, "not_available"),
        ({"last_verified_at": None}, "missing last_verified_at"),
        ({"source": _official_source(source_url="")}, "organization or URL"),
        ({"valid_until": date.today() - timedelta(days=1)}, "expired"),
    ],
)
def test_treatment_safety_agent_rejects_incomplete_or_invalid_records(
    overrides, expected_fragment
):
    usage = _valid_usage(**overrides)
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[usage],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(recommendation)

    assert result.safety_status == "rejected"
    assert result.is_safe_to_present is False
    assert result.validated_treatments == []
    assert len(result.rejected_treatments) == 1
    assert any(expected_fragment in r for r in result.rejection_reasons)
    assert result.evidence_sources == []


@pytest.mark.parametrize(
    "stale_time",
    [
        datetime.now(timezone.utc) - timedelta(days=400),
        datetime.now() - timedelta(days=400),  # naive datetime from SQLite
    ],
)
def test_treatment_safety_agent_rejects_stale_verification_timestamp(stale_time):
    usage = _valid_usage(last_verified_at=stale_time)
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[usage],
    )

    agent = TreatmentSafetyAgent(max_verification_age_days=365)
    result = agent.validate(recommendation)

    assert result.safety_status == "rejected"
    assert result.is_safe_to_present is False
    assert any("older than 365 days" in r for r in result.rejection_reasons)


def test_treatment_safety_agent_accepts_naive_recent_verification_timestamp():
    recent_naive = datetime.now() - timedelta(days=5)
    usage = _valid_usage(last_verified_at=recent_naive)
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[usage],
    )

    agent = TreatmentSafetyAgent(max_verification_age_days=365)
    result = agent.validate(recommendation)

    assert result.safety_status == "approved"
    assert result.is_safe_to_present is True


def test_treatment_safety_agent_rejects_crop_or_disease_mismatch():
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Potato",
        disease_name="Late blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[_valid_usage(crop_name="Potato", disease_name="Late blight")],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(
        recommendation,
        expected_crop_name="Tomato",
        expected_disease_name="Early blight",
    )

    assert result.safety_status == "rejected"
    assert result.is_safe_to_present is False
    assert result.validated_treatments == []
    assert len(result.rejected_treatments) == 1
    assert "mismatch" in result.rejection_reasons[0].lower()


def test_treatment_safety_agent_rejects_unverified_or_research_source():
    unverified_usage = _valid_usage(
        source=_official_source(status="unverified"),
    )
    research_disguised_usage = _valid_usage(
        active_ingredient="Copper",
        source=_official_source(status="verified", category="scientific_research"),
    )

    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[unverified_usage, research_disguised_usage],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(recommendation)

    assert result.safety_status == "rejected"
    assert result.is_safe_to_present is False
    assert result.validated_treatments == []
    assert len(result.rejected_treatments) == 2
    assert any("not verified" in r for r in result.rejection_reasons)
    assert any("not official_regulatory" in r for r in result.rejection_reasons)


def test_treatment_safety_agent_handles_unavailable_research_only_recommendation():
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Potato",
        disease_name="Late blight",
        is_verified=False,
        verification_status="unavailable",
        message="Only supporting scientific research records were found, which do not authorize pesticide usage.",
        official_regulatory_usages=[],
        supporting_research_treatments=[
            ResearchTreatmentRecord(
                title="Trial Study",
                treatment_type="chemical_research",
                summary="Experimental study.",
                verification_status="verified",
                evidence_sources=[],
                is_regulatory_authorization=False,
            )
        ],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(recommendation)

    assert result.safety_status == "unavailable"
    assert result.is_safe_to_present is False
    assert result.validated_treatments == []
    assert result.evidence_sources == []
    assert "do not authorize pesticide usage" in result.rejection_reasons[0]


def test_treatment_safety_agent_filters_mixed_valid_and_invalid_usages():
    valid = _valid_usage(active_ingredient="Azoxystrobin", formulation="23% SC")
    invalid = _valid_usage(active_ingredient="UnknownChem", dosage_instruction=None)

    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[valid, invalid],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(recommendation)

    assert result.safety_status == "approved"
    assert result.is_safe_to_present is True
    assert len(result.validated_treatments) == 1
    assert result.validated_treatments[0].active_ingredient == "Azoxystrobin"
    assert len(result.rejected_treatments) == 1
    assert result.rejected_treatments[0].active_ingredient == "UnknownChem"
