"""Unit tests for SQLite database initialization, schema, constraints, and relationships."""

from datetime import date, datetime, timezone

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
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


@pytest.fixture()
def db_session(tmp_path):
    """Create an isolated temporary SQLite database and yield a session."""
    db_file = tmp_path / "test_agrodisease.db"
    test_engine = create_db_engine(db_path=db_file)
    init_db(test_engine)
    TestingSession = sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    with TestingSession() as session:
        yield session, test_engine
    test_engine.dispose()


def test_database_initialization_and_table_creation(tmp_path):
    db_file = tmp_path / "init_check.db"
    test_engine = create_db_engine(db_path=db_file)
    init_db(test_engine)

    assert db_file.exists()
    table_names = set(inspect(test_engine).get_table_names())
    expected_tables = {
        "crops",
        "diseases",
        "treatments",
        "agrochemicals",
        "evidence_sources",
        "approved_usages",
        "treatment_evidence",
    }
    assert expected_tables.issubset(table_names)
    test_engine.dispose()


def test_foreign_key_relationships_and_enforcement(db_session):
    session, _ = db_session

    # SQLite PRAGMA foreign_keys=ON should reject an orphan Disease with nonexistent crop_id.
    orphan_disease = Disease(crop_id=9999, name="Early blight")
    session.add(orphan_disease)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # Valid Crop -> Disease relationship traversal.
    crop = Crop(name="Tomato", scientific_name="Solanum lycopersicum")
    session.add(crop)
    session.flush()

    disease = Disease(
        crop_id=crop.id,
        name="Early blight",
        model_class_name="Tomato___Early_blight",
        pathogen="Alternaria solani",
    )
    session.add(disease)
    session.commit()

    assert disease.crop.id == crop.id
    assert len(crop.diseases) == 1
    assert crop.diseases[0].model_class_name == "Tomato___Early_blight"
    assert disease.created_at is not None


def test_invalid_database_crop_disease_relationship_rejected(db_session):
    session, _ = db_session
    now = datetime.now(timezone.utc)

    tomato = Crop(name="Tomato")
    potato = Crop(name="Potato")
    session.add_all([tomato, potato])
    session.flush()

    potato_disease = Disease(crop_id=potato.id, name="Late blight")
    chem = Agrochemical(active_ingredient="Azoxystrobin")
    source = EvidenceSource(
        title="Official Label",
        source_organization="Regulator",
        source_url="https://example.gov/labels/1",
        evidence_category="official_regulatory",
        verification_status="verified",
        verified_at=now,
    )
    session.add_all([potato_disease, chem, source])
    session.flush()

    # Composite FK (crop_id, disease_id) -> diseases(crop_id, id) must reject mismatched crop/disease.
    mismatched_usage = ApprovedUsage(
        crop_id=tomato.id,
        disease_id=potato_disease.id,
        agrochemical_id=chem.id,
        evidence_source_id=source.id,
        formulation="23% SC",
        jurisdiction="TEST-NAT",
        label_registration_number="REG-1",
        dosage_instruction="1 ml/L",
        application_method="Foliar spray",
        verification_status="verified",
        verified_at=now,
    )
    session.add(mismatched_usage)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_approved_usage_check_constraints_enforced(db_session):
    session, _ = db_session
    now = datetime.now(timezone.utc)

    crop = Crop(name="Tomato")
    session.add(crop)
    session.flush()
    disease = Disease(crop_id=crop.id, name="Early blight")
    chem = Agrochemical(active_ingredient="Azoxystrobin")
    source = EvidenceSource(
        title="Official Label",
        source_organization="Regulator",
        source_url="https://example.gov/labels/constraints",
        evidence_category="official_regulatory",
        verification_status="verified",
        verified_at=now,
    )
    session.add_all([disease, chem, source])
    session.flush()

    # 1. Negative PHI must be rejected.
    session.add(
        ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=source.id,
            jurisdiction="TEST-NAT",
            label_registration_number="REG-NEG-PHI",
            pre_harvest_interval_days=-1,
            verification_status="unverified",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # 2. Verified status with blank/NULL dosage_instruction must be rejected.
    session.add(
        ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=source.id,
            jurisdiction="TEST-NAT",
            label_registration_number="REG-BLANK-DOSAGE",
            dosage_instruction="   ",
            verification_status="verified",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # 4. Inconsistent PHI status vs days must be rejected.
    session.add(
        ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=source.id,
            jurisdiction="TEST-NAT",
            label_registration_number="REG-BAD-PHI-STATUS",
            pre_harvest_interval_status="not_applicable",
            pre_harvest_interval_days=5,
            verification_status="unverified",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # 5. Unsupported pre_harvest_interval_status must be rejected.
    session.add(
        ApprovedUsage(
            crop_id=crop.id,
            disease_id=disease.id,
            agrochemical_id=chem.id,
            evidence_source_id=source.id,
            jurisdiction="TEST-NAT",
            label_registration_number="REG-UNKNOWN-PHI-STATUS",
            pre_harvest_interval_status="guessed",
            verification_status="unverified",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_duplicate_record_prevention(db_session):
    session, _ = db_session

    crop1 = Crop(name="Potato")
    session.add(crop1)
    session.commit()

    # Duplicate Crop.name
    session.add(Crop(name="Potato"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # Duplicate Disease (crop_id, name)
    session.add(Disease(crop_id=crop1.id, name="Late blight", model_class_name="Potato___Late_blight"))
    session.commit()

    session.add(Disease(crop_id=crop1.id, name="Late blight"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # Duplicate Agrochemical.active_ingredient
    chem = Agrochemical(active_ingredient="Azoxystrobin")
    session.add(chem)
    session.commit()

    session.add(Agrochemical(active_ingredient="Azoxystrobin"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # Duplicate EvidenceSource.source_url
    src = EvidenceSource(
        title="Sample Regulatory Label",
        source_organization="Test Regulatory Authority",
        source_url="https://example.org/labels/1",
        evidence_category="official_regulatory",
        verification_status="verified",
        verified_at=datetime.now(timezone.utc),
    )
    session.add(src)
    session.commit()

    session.add(
        EvidenceSource(
            title="Duplicate URL",
            source_organization="Other Org",
            source_url="https://example.org/labels/1",
            evidence_category="scientific_research",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_evidence_source_association_and_category_separation(db_session):
    session, _ = db_session
    now = datetime.now(timezone.utc)

    crop = Crop(name="Apple")
    session.add(crop)
    session.flush()

    disease = Disease(crop_id=crop.id, name="Apple scab", model_class_name="Apple___Apple_scab")
    chem = Agrochemical(active_ingredient="Captan", chemical_class="Phthalimide")
    session.add_all([disease, chem])
    session.flush()

    # Reject invalid evidence_category via CheckConstraint.
    invalid_source = EvidenceSource(
        title="Unclassified Blog",
        source_organization="Unknown",
        source_url="https://example.org/blog/1",
        evidence_category="blog_post",
    )
    session.add(invalid_source)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # Re-create base records after rollback and associate both regulatory and research evidence.
    crop = Crop(name="Apple")
    session.add(crop)
    session.flush()
    disease = Disease(crop_id=crop.id, name="Apple scab", model_class_name="Apple___Apple_scab")
    chem = Agrochemical(active_ingredient="Captan", chemical_class="Phthalimide")
    research_source = EvidenceSource(
        title="Orchard Sanitation Study",
        source_organization="Agricultural Research Institute",
        source_url="https://example.org/research/apple-scab-sanitation",
        evidence_category="scientific_research",
        publication_date=date(2024, 5, 10),
        verification_status="verified",
        verified_at=now,
    )
    regulatory_source = EvidenceSource(
        title="Official Label Registry Entry",
        source_organization="National Pesticide Regulator",
        source_url="https://example.org/regulatory/captan-apple",
        evidence_category="official_regulatory",
        publication_date=date(2025, 1, 15),
        verification_status="verified",
        verified_at=now,
    )
    session.add_all([disease, chem, research_source, regulatory_source])
    session.flush()

    treatment = Treatment(
        disease_id=disease.id,
        title="Fallen Leaf Sanitation",
        treatment_type="cultural",
        summary="Remove and compost or destroy fallen leaves to reduce overwintering inoculum.",
        verification_status="verified",
        verified_at=now,
    )
    session.add(treatment)
    session.flush()

    link = TreatmentEvidence(
        treatment_id=treatment.id,
        evidence_source_id=research_source.id,
        relevance_note="Supports cultural inoculum reduction.",
        verification_status="verified",
        verified_at=now,
    )
    approved_usage = ApprovedUsage(
        crop_id=crop.id,
        disease_id=disease.id,
        agrochemical_id=chem.id,
        evidence_source_id=regulatory_source.id,
        formulation="50% WP",
        jurisdiction="TEST-REG",
        label_registration_number="REG-0001",
        label_reference="REG-REF-0001",
        dosage_instruction="2 g/L water",
        application_method="Foliar spray",
        pre_harvest_interval_status="specified",
        pre_harvest_interval_days=14,
        verification_status="verified",
        verified_at=now,
        last_verified_at=now,
        valid_until=date(2028, 12, 31),
    )
    session.add_all([link, approved_usage])
    session.commit()

    assert treatment.evidence_links[0].evidence_source.evidence_category == "scientific_research"
    assert approved_usage.evidence_source.evidence_category == "official_regulatory"
    assert approved_usage.agrochemical.active_ingredient == "Captan"
    assert approved_usage.formulation == "50% WP"
    assert approved_usage.last_verified_at is not None

    # Duplicate TreatmentEvidence pair should be prevented.
    session.add(
        TreatmentEvidence(
            treatment_id=treatment.id,
            evidence_source_id=research_source.id,
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
