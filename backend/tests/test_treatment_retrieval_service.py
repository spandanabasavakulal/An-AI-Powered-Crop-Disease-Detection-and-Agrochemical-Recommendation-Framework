"""Unit tests for TreatmentRetrievalService."""

from datetime import date, datetime, timedelta, timezone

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
    """Create an isolated SQLite database and return a SessionLocal factory."""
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


def _seed_base_entities(session, *, crop_name="Tomato", disease_name="Early blight", active_ingredient="Azoxystrobin"):
    now = datetime.now(timezone.utc)
    crop = Crop(name=crop_name, scientific_name="Solanum lycopersicum")
    session.add(crop)
    session.flush()
    disease = Disease(crop_id=crop.id, name=disease_name)
    chem = Agrochemical(active_ingredient=active_ingredient, chemical_class="Strobilurin")
    official_source = EvidenceSource(
        title="Official Crop Protection Label",
        source_organization="Central Insecticides Board",
        source_url=f"https://example.gov/labels/{crop_name.lower()}-{active_ingredient.lower()}",
        evidence_category="official_regulatory",
        publication_date=date(2025, 2, 1),
        verification_status="verified",
        verified_at=now,
    )
    session.add_all([disease, chem, official_source])
    session.flush()
    return crop, disease, chem, official_source, now


def test_verified_treatment_retrieval_and_distinct_formulations(seeded_session_factory):
    with seeded_session_factory() as session:
        crop, disease, chem, official_source, now = _seed_base_entities(session)
        research_source = EvidenceSource(
            title="Field Trial on Cultural Pruning",
            source_organization="Plant Pathology Journal",
            source_url="https://example.org/papers/early-blight-pruning",
            evidence_category="scientific_research",
            publication_date=date(2024, 6, 15),
            verification_status="verified",
            verified_at=now,
        )
        session.add(research_source)
        session.flush()

        # Two distinct registered formulations for the same active ingredient.
        usage_sc = ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=official_source.id,
            formulation="23% SC",
            jurisdiction="TEST-NAT",
            label_registration_number="REG-TOM-101",
            label_reference="CIB-TOM-SC-01",
            dosage_instruction="1 ml per liter of water",
            application_method="High-volume foliar spray",
            pre_harvest_interval_status="specified",
            pre_harvest_interval_days=3,
            verification_status="verified",
            verified_at=now,
            last_verified_at=now,
            valid_until=date.today() + timedelta(days=180),
        )
        usage_wg = ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=official_source.id,
            formulation="50% WG",
            jurisdiction="TEST-NAT",
            label_registration_number="REG-TOM-102",
            label_reference="CIB-TOM-WG-02",
            dosage_instruction="0.5 g per liter of water",
            application_method="Knapsack foliar spray",
            pre_harvest_interval_status="not_applicable",
            pre_harvest_interval_days=None,
            verification_status="verified",
            verified_at=now,
            last_verified_at=now,
        )
        treatment = Treatment(
            disease_id=disease.id,
            title="Lower Leaf Sanitation",
            treatment_type="cultural",
            summary="Remove severely blighted lower leaves to reduce splash dispersal.",
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([usage_sc, usage_wg, treatment])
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
    assert len(result.official_regulatory_usages) == 2
    formulations = {u.formulation for u in result.official_regulatory_usages}
    assert formulations == {"23% SC", "50% WG"}
    assert result.official_regulatory_usages[0].crop_name == "Tomato"
    assert result.official_regulatory_usages[0].disease_name == "Early blight"
    assert result.official_regulatory_usages[1].pre_harvest_interval_days is None

    assert len(result.supporting_research_treatments) == 1
    assert result.supporting_research_treatments[0].is_regulatory_authorization is False


@pytest.mark.parametrize(
    ("missing_field", "phi_status", "phi_days"),
    [
        ("formulation", "specified", 3),
        ("application_method", "specified", 3),
        ("label_registration_number", "specified", 3),
        ("label_reference", "specified", 3),
        ("last_verified_at", "specified", 3),
        (None, "not_available", None),
    ],
)
def test_incomplete_label_fields_are_not_verified(
    seeded_session_factory, missing_field, phi_status, phi_days
):
    with seeded_session_factory() as session:
        crop, disease, chem, official_source, now = _seed_base_entities(session)
        kwargs = {
            "crop_id": crop.id,
            "disease_id": disease.id,
            "agrochemical_id": chem.id,
            "evidence_source_id": official_source.id,
            "formulation": "23% SC",
            "jurisdiction": "TEST-NAT",
            "label_registration_number": "REG-101",
            "label_reference": "CIB-REF-101",
            "dosage_instruction": "1 ml/L",
            "application_method": "Foliar spray",
            "pre_harvest_interval_status": phi_status,
            "pre_harvest_interval_days": phi_days,
            "verification_status": "verified",
            "verified_at": now,
            "last_verified_at": now,
        }
        if missing_field is not None:
            kwargs[missing_field] = None
        session.add(ApprovedUsage(**kwargs))
        session.commit()

    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Tomato", disease_name="Early blight")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []


def test_expired_label_record_is_rejected(seeded_session_factory):
    with seeded_session_factory() as session:
        crop, disease, chem, official_source, now = _seed_base_entities(session)
        session.add(
            ApprovedUsage(
                crop_id=crop.id,
                disease_id=disease.id,
                agrochemical_id=chem.id,
                evidence_source_id=official_source.id,
                formulation="23% SC",
                jurisdiction="TEST-NAT",
                label_registration_number="REG-EXP-1",
                label_reference="CIB-EXP-1",
                dosage_instruction="1 ml/L",
                application_method="Foliar spray",
                pre_harvest_interval_status="specified",
                pre_harvest_interval_days=3,
                verification_status="verified",
                verified_at=now,
                last_verified_at=now,
                valid_until=date.today() - timedelta(days=1),
            )
        )
        session.commit()

    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Tomato", disease_name="Early blight")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []


def test_missing_treatment_records_returns_unavailable(seeded_session_factory):
    service = TreatmentRetrievalService(session_factory=seeded_session_factory)
    result = service.retrieve_treatments(crop_name="Mango", disease_name="Anthracnose")

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.supporting_research_treatments == []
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
                formulation="25% EC",
                jurisdiction="TEST-NAT",
                label_registration_number="REG-CORN-1",
                label_reference="CIB-CORN-1",
                dosage_instruction="1 ml/L",
                application_method="Foliar spray",
                pre_harvest_interval_status="specified",
                pre_harvest_interval_days=7,
                verification_status="verified",
                verified_at=now,
                last_verified_at=now,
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
