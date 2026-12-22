"""Normalized SQLAlchemy ORM models for AgroDisease AI."""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import CheckConstraint, Date, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Crop(Base):
    """Agricultural crop species."""

    __tablename__ = "crops"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    scientific_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    diseases: Mapped[list["Disease"]] = relationship(
        back_populates="crop", cascade="all, delete-orphan"
    )
    approved_usages: Mapped[list["ApprovedUsage"]] = relationship(
        back_populates="crop", cascade="all, delete-orphan"
    )


class Disease(Base):
    """Crop disease entity, optionally mapped to an EfficientNet-B0 class label."""

    __tablename__ = "diseases"
    __table_args__ = (
        UniqueConstraint("crop_id", "name", name="uq_disease_crop_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    crop_id: Mapped[int] = mapped_column(
        ForeignKey("crops.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    model_class_name: Mapped[str | None] = mapped_column(
        String(160), unique=True, nullable=True
    )
    pathogen: Mapped[str | None] = mapped_column(String(160), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    crop: Mapped["Crop"] = relationship(back_populates="diseases")
    treatments: Mapped[list["Treatment"]] = relationship(
        back_populates="disease", cascade="all, delete-orphan"
    )
    approved_usages: Mapped[list["ApprovedUsage"]] = relationship(
        back_populates="disease", cascade="all, delete-orphan"
    )


class Treatment(Base):
    """Research-supported or cultural/biological treatment guidance (separate from regulatory approvals)."""

    __tablename__ = "treatments"
    __table_args__ = (
        UniqueConstraint("disease_id", "title", name="uq_treatment_disease_title"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    disease_id: Mapped[int] = mapped_column(
        ForeignKey("diseases.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    treatment_type: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="unverified", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    disease: Mapped["Disease"] = relationship(back_populates="treatments")
    evidence_links: Mapped[list["TreatmentEvidence"]] = relationship(
        back_populates="treatment", cascade="all, delete-orphan"
    )


class Agrochemical(Base):
    """Active agrochemical substance."""

    __tablename__ = "agrochemicals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    active_ingredient: Mapped[str] = mapped_column(
        String(160), unique=True, nullable=False
    )
    chemical_class: Mapped[str | None] = mapped_column(String(120), nullable=True)
    mode_of_action: Mapped[str | None] = mapped_column(String(160), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    approved_usages: Mapped[list["ApprovedUsage"]] = relationship(
        back_populates="agrochemical", cascade="all, delete-orphan"
    )


class EvidenceSource(Base):
    """Official regulatory/label or scientific research source record."""

    __tablename__ = "evidence_sources"
    __table_args__ = (
        CheckConstraint(
            "evidence_category IN ('official_regulatory', 'scientific_research')",
            name="ck_evidence_source_category",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    source_organization: Mapped[str] = mapped_column(String(200), nullable=False)
    source_url: Mapped[str] = mapped_column(String(500), unique=True, nullable=False)
    evidence_category: Mapped[str] = mapped_column(String(32), nullable=False)
    publication_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="unverified", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    treatment_links: Mapped[list["TreatmentEvidence"]] = relationship(
        back_populates="evidence_source", cascade="all, delete-orphan"
    )
    approved_usages: Mapped[list["ApprovedUsage"]] = relationship(
        back_populates="evidence_source"
    )


class ApprovedUsage(Base):
    """Official regulatory/label-approved agrochemical usage for a crop and disease."""

    __tablename__ = "approved_usages"
    __table_args__ = (
        UniqueConstraint(
            "crop_id",
            "disease_id",
            "agrochemical_id",
            "jurisdiction",
            name="uq_approved_usage_crop_disease_chem_jurisdiction",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    crop_id: Mapped[int] = mapped_column(
        ForeignKey("crops.id", ondelete="CASCADE"), nullable=False
    )
    disease_id: Mapped[int] = mapped_column(
        ForeignKey("diseases.id", ondelete="CASCADE"), nullable=False
    )
    agrochemical_id: Mapped[int] = mapped_column(
        ForeignKey("agrochemicals.id", ondelete="CASCADE"), nullable=False
    )
    evidence_source_id: Mapped[int] = mapped_column(
        ForeignKey("evidence_sources.id", ondelete="RESTRICT"), nullable=False
    )
    jurisdiction: Mapped[str] = mapped_column(String(80), nullable=False)
    label_registration_number: Mapped[str | None] = mapped_column(String(120), nullable=True)
    dosage_instruction: Mapped[str | None] = mapped_column(Text, nullable=True)
    pre_harvest_interval_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="unverified", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    crop: Mapped["Crop"] = relationship(back_populates="approved_usages")
    disease: Mapped["Disease"] = relationship(back_populates="approved_usages")
    agrochemical: Mapped["Agrochemical"] = relationship(back_populates="approved_usages")
    evidence_source: Mapped["EvidenceSource"] = relationship(back_populates="approved_usages")


class TreatmentEvidence(Base):
    """Association linking a Treatment record to a supporting EvidenceSource."""

    __tablename__ = "treatment_evidence"
    __table_args__ = (
        UniqueConstraint("treatment_id", "evidence_source_id", name="uq_treatment_evidence_pair"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    treatment_id: Mapped[int] = mapped_column(
        ForeignKey("treatments.id", ondelete="CASCADE"), nullable=False
    )
    evidence_source_id: Mapped[int] = mapped_column(
        ForeignKey("evidence_sources.id", ondelete="CASCADE"), nullable=False
    )
    relevance_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="unverified", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    treatment: Mapped["Treatment"] = relationship(back_populates="evidence_links")
    evidence_source: Mapped["EvidenceSource"] = relationship(back_populates="treatment_links")
