"""Unit tests for TreatmentSafetyAgent."""

from backend.app.agents.agrochemical_recommendation_agent import (
    AgrochemicalRecommendationResult,
)
from backend.app.agents.treatment_safety_agent import TreatmentSafetyAgent
from backend.app.services.treatment_retrieval_service import (
    ApprovedAgrochemicalUsageRecord,
    EvidenceSourceRecord,
    ResearchTreatmentRecord,
)


def _official_source(*, status: str = "verified", category: str = "official_regulatory") -> EvidenceSourceRecord:
    return EvidenceSourceRecord(
        title="Official Regulatory Label",
        source_organization="Central Insecticides Board",
        source_url="https://example.gov/labels/azoxystrobin",
        evidence_category=category,  # type: ignore[arg-type]
        publication_date="2025-01-15",
        verification_status=status,
    )


def _valid_usage(
    *,
    active_ingredient: str = "Azoxystrobin",
    dosage_instruction: str | None = "1 ml per liter of water",
    pre_harvest_interval_days: int | None = 3,
    label_registration_number: str = "REG-1001",
    verification_status: str = "verified",
    source: EvidenceSourceRecord | None = None,
) -> ApprovedAgrochemicalUsageRecord:
    return ApprovedAgrochemicalUsageRecord(
        active_ingredient=active_ingredient,
        chemical_class="Strobilurin",
        mode_of_action="QoI fungicide",
        jurisdiction="IN-CIBRC",
        label_registration_number=label_registration_number,
        dosage_instruction=dosage_instruction,
        pre_harvest_interval_days=pre_harvest_interval_days,
        verification_status=verification_status,
        evidence_source=source or _official_source(),
    )


def test_treatment_safety_agent_approves_complete_verified_record():
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified official regulatory treatment information retrieved.",
        official_regulatory_usages=[_valid_usage()],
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


def test_treatment_safety_agent_rejects_incomplete_label_information():
    missing_dosage = _valid_usage(dosage_instruction=None)
    missing_phi = _valid_usage(active_ingredient="Mancozeb", pre_harvest_interval_days=None)
    missing_reg = _valid_usage(active_ingredient="Captan", label_registration_number="")

    recommendation = AgrochemicalRecommendationResult(
        crop_name="Tomato",
        disease_name="Early blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[missing_dosage, missing_phi, missing_reg],
    )

    agent = TreatmentSafetyAgent()
    result = agent.validate(recommendation)

    assert result.safety_status == "rejected"
    assert result.is_safe_to_present is False
    assert result.validated_treatments == []
    assert len(result.rejected_treatments) == 3
    assert any("dosage_instruction" in r for r in result.rejection_reasons)
    assert any("pre_harvest_interval_days" in r for r in result.rejection_reasons)
    assert any("label_registration_number" in r for r in result.rejection_reasons)
    assert result.evidence_sources == []


def test_treatment_safety_agent_rejects_crop_or_disease_mismatch():
    recommendation = AgrochemicalRecommendationResult(
        crop_name="Potato",
        disease_name="Late blight",
        is_verified=True,
        verification_status="verified",
        message="Verified",
        official_regulatory_usages=[_valid_usage()],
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
    valid = _valid_usage(active_ingredient="Azoxystrobin")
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
