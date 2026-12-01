"""Genogram layer tables (add-genogram-emotional-lines and later steps).

Kept apart from ``models.py`` (already very long); imported at the end of
``models.py`` so ``Base.metadata.create_all`` creates these tables too.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models import Base

# ---------------------------------------------------------------------------
# Emotional links (add-genogram-emotional-lines)
# ---------------------------------------------------------------------------

EMOTIONAL_GROUPS = ("standard", "extended", "positive", "hostility", "abuse", "attention")

# code -> (group, directed). Directed: person_b is the one affected.
EMOTIONAL_TYPES: dict[str, tuple[str, bool]] = {
    "connected": ("standard", False),
    "close": ("standard", False),
    "fused": ("standard", False),
    "distant": ("standard", False),
    "hostile": ("standard", False),
    "close_hostile": ("standard", False),
    "emotional_abuse": ("standard", True),
    "physical_abuse": ("standard", True),
    "sexual_abuse": ("standard", True),
    "focused_on": ("standard", True),
    "focused_on_negatively": ("standard", True),
    "caretaker": ("standard", True),
    "cutoff": ("standard", False),
    "cutoff_repaired": ("standard", False),
    "indifferent": ("extended", False),
    "never_met": ("extended", False),
    "harmony": ("positive", False),
    "friendship": ("positive", False),
    "love": ("positive", False),
    "in_love": ("positive", False),
    "attachment": ("positive", False),
    "limerence": ("positive", True),
    "conflict": ("hostility", False),
    "hatred": ("hostility", False),
    "distrust": ("hostility", False),
    "distant_hostile": ("hostility", False),
    "fused_conflict": ("hostility", False),
    "fused_hostile": ("hostility", False),
    "violence": ("hostility", False),
    "distant_violent": ("hostility", False),
    "close_violent": ("hostility", False),
    "fused_violent": ("hostility", False),
    "abuse": ("abuse", True),
    "physical_neglect": ("abuse", True),
    "emotional_neglect": ("abuse", True),
    "manipulative": ("abuse", True),
    "controlling": ("abuse", True),
    "jealous": ("attention", True),
    "admirer": ("attention", True),
    "influence": ("attention", True),
}


def emotional_group(code: str) -> Optional[str]:
    info = EMOTIONAL_TYPES.get(code)
    return info[0] if info else None


def is_directed(code: str) -> bool:
    info = EMOTIONAL_TYPES.get(code)
    return bool(info and info[1])


class EmotionalLink(Base):
    """An emotional link; directed types point from person_a to person_b."""

    __tablename__ = "emotional_links"
    __table_args__ = (
        CheckConstraint("person_a_id != person_b_id", name="ck_emotional_not_self"),
        Index("ix_emotional_a", "person_a_id"),
        Index("ix_emotional_b", "person_b_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_a_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    person_b_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    subtype: Mapped[str] = mapped_column(String(32), nullable=False)
    start_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    end_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )


# ---------------------------------------------------------------------------
# Acquaintances (add-genogram-emotional-lines)
# ---------------------------------------------------------------------------

# code -> (en, hu); seeded idempotently, not deletable.
BUILTIN_ACQUAINTANCE_CONTEXTS: dict[str, tuple[str, str]] = {
    "friend": ("Friend", "Barát"),
    "colleague": ("Colleague", "Kolléga"),
    "classmate": ("Classmate", "Osztálytárs"),
    "comrade": ("Comrade-in-arms", "Bajtárs"),
    "neighbour": ("Neighbour", "Szomszéd"),
    "other": ("Other", "Egyéb"),
}


class AcquaintanceContext(Base):
    __tablename__ = "acquaintance_contexts"

    code: Mapped[str] = mapped_column(String(32), primary_key=True)
    name_en: Mapped[str] = mapped_column(String(128), nullable=False)
    name_hu: Mapped[str] = mapped_column(String(128), nullable=False)
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_builtin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class AcquaintanceLink(Base):
    """Two persons know each other (symmetric; stored with a < b)."""

    __tablename__ = "acquaintance_links"
    __table_args__ = (
        CheckConstraint("person_a_id != person_b_id", name="ck_acq_not_self"),
        UniqueConstraint(
            "person_a_id", "person_b_id", "context_code", "start_date", name="ux_acq_link"
        ),
        Index("ix_acq_a", "person_a_id"),
        Index("ix_acq_b", "person_b_id"),
        Index("ix_acq_context", "context_code"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_a_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    person_b_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    context_code: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("acquaintance_contexts.code"), nullable=True
    )
    start_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    end_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )




# ---------------------------------------------------------------------------
# Health markings (add-genogram-health-markings)
# ---------------------------------------------------------------------------

HEALTH_AREAS = ("illness", "substance")
HEALTH_STATUSES = ("active", "suspected", "remission")

# code -> (en, hu, colour, area); colours follow the genogram legend palette.
BUILTIN_HEALTH_CONDITIONS: dict[str, tuple[str, str, str, str]] = {
    "cardiac": ("Cardiac", "Szív/kardiológiai", "#e53935", "illness"),
    "cancer": ("Cancer", "Rák", "#8e44ad", "illness"),
    "diabetes": ("Diabetes", "Cukorbetegség", "#2e9e4f", "illness"),
    "mental_health": ("Mental health", "Mentális egészség", "#2f6fd6", "illness"),
    "substance": ("Substance use", "Szerhasználat", "#f2711c", "substance"),
    "alcohol": ("Alcohol", "Alkohol", "#8b4513", "substance"),
    "neurological": ("Neurological", "Neurológiai", "#17a2b8", "illness"),
    "respiratory": ("Respiratory", "Légzőszervi", "#8bc34a", "illness"),
    "autoimmune": ("Autoimmune", "Autoimmun", "#e84393", "illness"),
    "genetic": ("Genetic", "Genetikai", "#9b59d6", "illness"),
    "reproductive": ("Reproductive", "Reproduktív", "#f39c12", "illness"),
    "anxiety": ("Anxiety", "Szorongás", "#1abc9c", "illness"),
    "bipolar": ("Bipolar", "Bipoláris", "#3fa9f5", "illness"),
    "depression": ("Depression", "Depresszió", "#5c6bc0", "illness"),
    "ptsd": ("PTSD", "PTSD", "#b388ff", "illness"),
    "other": ("Other", "Egyéb", "#7f8c8d", "illness"),
    "ocd": ("OCD", "OCD", "#d63adb", "illness"),
    "adhd": ("ADHD", "ADHD", "#ffa94d", "illness"),
    "eating_disorder": ("Eating disorder", "Evészavar", "#dc143c", "illness"),
    "schizophrenia": ("Schizophrenia", "Skizofrénia", "#6a1b9a", "illness"),
    "trauma": ("Trauma", "Trauma", "#b71c1c", "illness"),
    "learning_disorder": ("Learning disorder", "Tanulási zavar", "#00897b", "illness"),
}


class HealthCondition(Base):
    __tablename__ = "health_conditions"
    __table_args__ = (
        CheckConstraint("area IN ('illness', 'substance')", name="ck_health_area"),
    )

    code: Mapped[str] = mapped_column(String(32), primary_key=True)
    name_en: Mapped[str] = mapped_column(String(128), nullable=False)
    name_hu: Mapped[str] = mapped_column(String(128), nullable=False)
    color: Mapped[str] = mapped_column(String(16), nullable=False)
    area: Mapped[str] = mapped_column(String(16), nullable=False, default="illness")
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_builtin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class PersonCondition(Base):
    __tablename__ = "person_conditions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'suspected', 'remission')", name="ck_person_condition_status"
        ),
        Index("ix_person_conditions_code", "condition_code"),
    )

    person_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), primary_key=True
    )
    condition_code: Mapped[str] = mapped_column(
        String(32), ForeignKey("health_conditions.code"), primary_key=True
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    onset_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


# ---------------------------------------------------------------------------
# Family context (add-genogram-family-context)
# ---------------------------------------------------------------------------

PREGNANCY_OUTCOMES = ("pregnancy", "miscarriage", "abortion", "stillbirth")
TWIN_KINDS = ("fraternal", "identical", "unknown")
BACKGROUND_PATTERNS = (
    "horizontal", "vertical", "diagonal_right", "diagonal_left", "grid", "dots",
    "waves", "braid", "checkerboard",
)


class Pregnancy(Base):
    """A pregnancy and its outcome; not a person (keeps person lists clean)."""

    __tablename__ = "pregnancies"
    __table_args__ = (
        CheckConstraint(
            "outcome IN ('pregnancy', 'miscarriage', 'abortion', 'stillbirth')",
            name="ck_pregnancy_outcome",
        ),
        Index("ix_pregnancy_mother", "mother_id"),
        Index("ix_pregnancy_father", "father_id"),
        Index("ix_pregnancy_person", "person_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    mother_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="SET NULL"), nullable=True
    )
    father_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="SET NULL"), nullable=True
    )
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    event_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    sex: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    gestation_weeks: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # Stillbirth with a named person (e.g. a gravestone photo).
    person_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="SET NULL"), nullable=True
    )
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )


class TwinSet(Base):
    __tablename__ = "twin_sets"
    __table_args__ = (
        CheckConstraint("kind IN ('fraternal', 'identical', 'unknown')", name="ck_twin_kind"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")


class TwinMember(Base):
    __tablename__ = "twin_members"
    __table_args__ = (UniqueConstraint("person_id", name="ux_twin_member_person"),)

    twin_set_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("twin_sets.id", ondelete="CASCADE"), primary_key=True
    )
    person_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), primary_key=True
    )


class CulturalBackground(Base):
    __tablename__ = "cultural_backgrounds"
    __table_args__ = (
        CheckConstraint(
            "pattern IN ('horizontal', 'vertical', 'diagonal_right', 'diagonal_left', 'grid', "
            "'dots', 'waves', 'braid', 'checkerboard')",
            name="ck_background_pattern",
        ),
        Index("ux_background_name", "name", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128, collation="NOCASE"), nullable=False)
    pattern: Mapped[str] = mapped_column(String(16), nullable=False)
    color: Mapped[str] = mapped_column(String(16), nullable=False, default="#607d8b")
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class PersonBackground(Base):
    __tablename__ = "person_backgrounds"
    __table_args__ = (Index("ix_person_background_bg", "background_id"),)

    person_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), primary_key=True
    )
    background_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cultural_backgrounds.id", ondelete="RESTRICT"), primary_key=True
    )
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Household(Base):
    __tablename__ = "households"
    __table_args__ = (Index("ix_household_place", "place_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    place_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("places.id", ondelete="SET NULL"), nullable=True
    )
    start_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    end_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    color: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class HouseholdMember(Base):
    __tablename__ = "household_members"
    __table_args__ = (Index("ix_household_member_person", "person_id"),)

    household_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("households.id", ondelete="CASCADE"), primary_key=True
    )
    person_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("persons.id", ondelete="CASCADE"), primary_key=True
    )
    start_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    end_date: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

def seed_genogram_catalogs(session) -> None:
    """Insert missing built-in catalog rows (idempotent)."""
    have = {c for (c,) in session.query(AcquaintanceContext.code).all()}
    for i, (code, (en, hu)) in enumerate(BUILTIN_ACQUAINTANCE_CONTEXTS.items()):
        if code not in have:
            session.add(AcquaintanceContext(
                code=code, name_en=en, name_hu=hu, sort_order=i, is_builtin=True,
            ))
    have = {c for (c,) in session.query(HealthCondition.code).all()}
    for i, (code, (en, hu, color, area)) in enumerate(BUILTIN_HEALTH_CONDITIONS.items()):
        if code not in have:
            session.add(HealthCondition(
                code=code, name_en=en, name_hu=hu, color=color, area=area,
                sort_order=i, is_builtin=True,
            ))
