"""Unit tests for TreatmentRetrievalService."""

from datetime import date, datetime, timezone

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from backend.app.database import (
    Agrochemical,
    ApprovedUsage,
    Crop,
    Disease,
    EvidenceSource,
    Treatment,
    TreatmentEvidence,
    create_db_engine,
    init_db,
)
from backend.app.services.treatment_retrieval_service import TreatmentRetrievalService


@pytest.fixture()
def seeded_session_factory(tmp_path):
    """Create an isolated SQLite database and return (SessionFactory, session)."""
    db_file = tmp_path / "test_retrieval.db"
    engine = create_db_engine(db_path=db_file)
    init_db(engine)
    TestingSession = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    yield TestingSession
    engine.dispose()


def test_verified_treatment_retrieval(seeded_session_factory):
    now = datetime.now(timezone.utc)
    with seeded_session_factory() as session:
        crop = Crop(name="Tomato", scientific_name="Solanum lycopersicum")
        session.add(crop)
        session.flush()

        disease = Disease(
            crop_id=crop.id,
            name="Early blight",
            model_class_name="Tomato___Early_blight",
        )
        chem = Agrochemical(
            active_ingredient="Azoxystrobin",
            chemical_class="Strobilurin",
            mode_of_action="QoI fungicide",
        )
        official_source = EvidenceSource(
            title="Official Crop Protection Label",
            source_organization="Central Insecticides Board",
            source_url="https://example.gov/labels/azoxystrobin-tomato",
            evidence_category="official_regulatory",
            publication_date=date(2025, 2, 1),
            verification_status="verified",
            verified_at=now,
        )
        research_source = EvidenceSource(
            title="Field Trial on Cultural Pruning",
            source_organization="Plant Pathology Journal",
            source_url="https://example.org/papers/early-blight-pruning",
            evidence_category="scientific_research",
            publication_date=date(2024, 6, 15),
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([disease, chem, official_source, research_source])
        session.flush()

        usage = ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=official_source.id,
            jurisdiction="TEST-NAT",
            label_registration_number="REG-TOM-101",
            dosage_instruction=None,
            pre_harvest_interval_days=3,
            verification_status="verified",
            verified_at=now,
        )
        treatment = Treatment(
            disease_id=disease.id,
            title="Lower Leaf Sanitation",
            treatment_type="cultural",
            summary="Remove severely blighted lower leaves to reduce splash dispersal.",
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([usage, treatment])
        session.flush()

        session.add(
            TreatmentEvidence(
                treatment_id=treatment.id,
                evidence_source_id=research_source.id,
                verification_status="verified",
                verified_at=now,
            )
        )
        session.commit()

    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="  tomato ", disease_name="early blight")

    assert result.is_verified is True
    assert result.verification_status == "verified"
    assert result.error is None
    assert len(result.official_regulatory_usages) == 1
    official = result.official_regulatory_usages[0]
    assert official.active_ingredient == "Azoxystrobin"
    assert official.label_registration_number == "REG-TOM-101"
    assert official.dosage_instruction is None  # Never fabricated when missing
    assert official.pre_harvest_interval_days == 3
    assert official.evidence_source.evidence_category == "official_regulatory"

    assert len(result.supporting_research_treatments) == 1
    research = result.supporting_research_treatments[0]
    assert research.is_regulatory_authorization is False
    assert research.evidence_sources[0].evidence_category == "scientific_research"


def test_missing_treatment_records_returns_unavailable(seeded_session_factory):
    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Mango", disease_name="Anthracnose")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.supporting_research_treatments == []
    assert "unavailable" in result.message.lower()
    assert result.error is None


def test_research_only_evidence_does_not_mark_treatment_verified(seeded_session_factory):
    now = datetime.now(timezone.utc)
    with seeded_session_factory() as session:
        crop = Crop(name="Potato")
        session.add(crop)
        session.flush()
        disease = Disease(crop_id=crop.id, name="Late blight")
        research_source = EvidenceSource(
            title="Fungicide Efficacy Study",
            source_organization="University Research",
            source_url="https://example.edu/papers/late-blight",
            evidence_category="scientific_research",
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([disease, research_source])
        session.flush()

        treatment = Treatment(
            disease_id=disease.id,
            title="Research Copper Trial",
            treatment_type="chemical_research",
            summary="Experimental trial summary only.",
            verification_status="verified",
            verified_at=now,
        )
        session.add(treatment)
        session.flush()
        session.add(
            TreatmentEvidence(
                treatment_id=treatment.id,
                evidence_source_id=research_source.id,
                verification_status="verified",
                verified_at=now,
            )
        )
        session.commit()

    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Potato", disease_name="Late blight")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert len(result.supporting_research_treatments) == 1
    assert result.supporting_research_treatments[0].is_regulatory_authorization is False
    assert "do not authorize pesticide usage" in result.message.lower()


def test_missing_official_label_information_rejects_verification(seeded_session_factory):
    now = datetime.now(timezone.utc)
    with seeded_session_factory() as session:
        crop = Crop(name="Apple")
        session.add(crop)
        session.flush()
        disease = Disease(crop_id=crop.id, name="Apple scab")
        chem = Agrochemical(active_ingredient="Captan")
        official_source = EvidenceSource(
            title="Official Registry",
            source_organization="Regulator",
            source_url="https://example.gov/reg/captan",
            evidence_category="official_regulatory",
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([disease, chem, official_source])
        session.flush()

        # Missing label_registration_number
        session.add(
            ApprovedUsage(
                crop_id=crop.id,
                disease_id=disease.id,
                agrochemical_id=chem.id,
                evidence_source_id=official_source.id,
                jurisdiction="TEST-NAT",
                label_registration_number=None,
                verification_status="verified",
                verified_at=now,
            )
        )
        session.commit()

    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Apple", disease_name="Apple scab")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []


def test_unverified_sources_are_rejected(seeded_session_factory):
    now = datetime.now(timezone.utc)
    with seeded_session_factory() as session:
        crop = Crop(name="Corn")
        session.add(crop)
        session.flush()
        disease = Disease(crop_id=crop.id, name="Common rust")
        chem = Agrochemical(active_ingredient="Propiconazole")
        unverified_source = EvidenceSource(
            title="Draft Label",
            source_organization="Regulator",
            source_url="https://example.gov/draft/propiconazole",
            evidence_category="official_regulatory",
            verification_status="unverified",
        )
        session.add_all([disease, chem, unverified_source])
        session.flush()

        session.add(
            ApprovedUsage(
                crop_id=crop.id,
                disease_id=disease.id,
                agrochemical_id=chem.id,
                evidence_source_id=unverified_source.id,
                jurisdiction="TEST-NAT",
                label_registration_number="REG-CORN-1",
                verification_status="verified",
                verified_at=now,
            )
        )
        session.commit()

    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Corn", disease_name="Common rust")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []


def test_database_error_handling_returns_safe_unavailable_result():
    def failing_session_factory():
        raise SQLAlchemyError("connection refused")

    service = TreatmentRetrievalService(session_factory=failing_session_factory)
    result = service.retrieve_treatments(crop_name="Tomato", disease_name="Early blight")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.supporting_research_treatments == []
    assert result.error == "Database retrieval failed."
    assert "connection refused" not in result.message
