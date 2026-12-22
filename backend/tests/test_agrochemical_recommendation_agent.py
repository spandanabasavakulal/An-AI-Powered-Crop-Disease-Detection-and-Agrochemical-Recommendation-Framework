"""Unit tests for AgrochemicalRecommendationAgent."""

from datetime import date, datetime, timezone
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from backend.app.agents.agrochemical_recommendation_agent import (
    AgrochemicalRecommendationAgent,
)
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
def session_factory(tmp_path):
    db_file = tmp_path / "test_agro_agent.db"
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


def test_reliable_disease_with_verified_treatment(session_factory):
    now = datetime.now(timezone.utc)
    with session_factory() as session:
        crop = Crop(name="Tomato")
        session.add(crop)
        session.flush()
        disease = Disease(crop_id=crop.id, name="Early blight")
        chem = Agrochemical(active_ingredient="Azoxystrobin", chemical_class="Strobilurin")
        source = EvidenceSource(
            title="Official Tomato Label",
            source_organization="Central Insecticides Board",
            source_url="https://example.gov/labels/tomato-eb",
            evidence_category="official_regulatory",
            publication_date=date(2025, 1, 10),
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([disease, chem, source])
        session.flush()
        session.add(
            ApprovedUsage(
                crop_id=crop.id,
                disease_id=disease.id,
                agrochemical_id=chem.id,
                evidence_source_id=source.id,
                formulation="23% SC",
                jurisdiction="TEST-NAT",
                label_registration_number="REG-100",
                label_reference="CIB-TOM-100",
                dosage_instruction="1 ml per liter",
                application_method="Foliar spray",
                pre_harvest_interval_status="not_applicable",
                pre_harvest_interval_days=None,
                verification_status="verified",
                verified_at=now,
                last_verified_at=now,
            )
        )
        session.commit()

    agent = AgrochemicalRecommendationAgent(
        retrieval_service=TreatmentRetrievalService(session_factory=session_factory)
    )
    result = agent.recommend(
        prediction_status="reliable_prediction",
        crop_name="Tomato",
        disease_name="Early blight",
    )

    assert result.is_verified is True
    assert result.verification_status == "verified"
    assert result.error is None
    assert len(result.official_regulatory_usages) == 1
    usage = result.official_regulatory_usages[0]
    assert usage.active_ingredient == "Azoxystrobin"
    assert usage.formulation == "23% SC"
    assert usage.dosage_instruction == "1 ml per liter"
    assert usage.application_method == "Foliar spray"
    assert usage.pre_harvest_interval_days is None
    assert usage.evidence_source.source_organization == "Central Insecticides Board"
    assert usage.evidence_source.verification_status == "verified"


def test_uncertain_disease_prediction_does_not_retrieve_or_recommend():
    mock_retrieval = MagicMock(spec=TreatmentRetrievalService)
    agent = AgrochemicalRecommendationAgent(retrieval_service=mock_retrieval)

    result = agent.recommend(
        prediction_status="uncertain_prediction",
        crop_name="Tomato",
        disease_name="Early blight",
    )

    mock_retrieval.retrieve_treatments.assert_not_called()
    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.supporting_research_treatments == []
    assert "uncertain" in result.message.lower()


def test_missing_treatment_records_returns_unavailable(session_factory):
    agent = AgrochemicalRecommendationAgent(
        retrieval_service=TreatmentRetrievalService(session_factory=session_factory)
    )

    result = agent.recommend(
        prediction_status="reliable_prediction",
        crop_name="Grape",
        disease_name="Black rot",
    )

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.supporting_research_treatments == []
    assert result.error is None


def test_research_only_evidence_never_treated_as_official_authorization(session_factory):
    now = datetime.now(timezone.utc)
    with session_factory() as session:
        crop = Crop(name="Potato")
        session.add(crop)
        session.flush()
        disease = Disease(crop_id=crop.id, name="Late blight")
        research_source = EvidenceSource(
            title="Potato Late Blight Study",
            source_organization="Agricultural University",
            source_url="https://example.edu/papers/potato-lb",
            evidence_category="scientific_research",
            verification_status="verified",
            verified_at=now,
        )
        session.add_all([disease, research_source])
        session.flush()
        treatment = Treatment(
            disease_id=disease.id,
            title="Experimental Bio-control",
            treatment_type="biological",
            summary="Research trial summary only.",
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

    agent = AgrochemicalRecommendationAgent(
        retrieval_service=TreatmentRetrievalService(session_factory=session_factory)
    )
    result = agent.recommend(
        prediction_status="reliable_prediction",
        crop_name="Potato",
        disease_name="Late blight",
    )

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert len(result.supporting_research_treatments) == 1
    assert result.supporting_research_treatments[0].is_regulatory_authorization is False


def test_unverified_treatment_information_returns_unavailable(session_factory):
    with session_factory() as session:
        crop = Crop(name="Apple")
        session.add(crop)
        session.flush()
        disease = Disease(crop_id=crop.id, name="Apple scab")
        chem = Agrochemical(active_ingredient="Captan")
        unverified_source = EvidenceSource(
            title="Unverified Draft Label",
            source_organization="Regulator",
            source_url="https://example.gov/draft/apple-scab",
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
                label_registration_number="REG-200",
                verification_status="unverified",
            )
        )
        session.commit()

    agent = AgrochemicalRecommendationAgent(
        retrieval_service=TreatmentRetrievalService(session_factory=session_factory)
    )
    result = agent.recommend(
        prediction_status="reliable_prediction",
        crop_name="Apple",
        disease_name="Apple scab",
    )

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []


def test_database_retrieval_failure_returns_safe_unavailable():
    def failing_session():
        raise SQLAlchemyError("db unavailable")

    agent = AgrochemicalRecommendationAgent(
        retrieval_service=TreatmentRetrievalService(session_factory=failing_session)
    )
    result = agent.recommend(
        prediction_status="reliable_prediction",
        crop_name="Tomato",
        disease_name="Early blight",
    )

    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.error == "Database retrieval failed."


@pytest.mark.parametrize(
    ("crop_name", "disease_name"),
    [
        (None, "Early blight"),
        ("", "Early blight"),
        ("   ", "Early blight"),
        ("Tomato", None),
        ("Tomato", ""),
        ("Tomato", "   "),
    ],
)
def test_missing_crop_or_disease_input_returns_unavailable(crop_name, disease_name):
    mock_retrieval = MagicMock(spec=TreatmentRetrievalService)
    agent = AgrochemicalRecommendationAgent(retrieval_service=mock_retrieval)

    result = agent.recommend(
        prediction_status="reliable_prediction",
        crop_name=crop_name,
        disease_name=disease_name,
    )

    mock_retrieval.retrieve_treatments.assert_not_called()
    assert result.is_verified is False
    assert result.verification_status == "unavailable"
    assert result.official_regulatory_usages == []
    assert result.error == "Missing crop_name or disease_name."
