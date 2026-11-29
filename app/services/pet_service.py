"""Pet data on tagged objects (add-genogram-style).

An object is a pet when it has a :class:`Pet` row. Owners are the persons
linked to the object with role ``owner`` or ``family``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional

from sqlalchemy.orm import Session

from app.db.models import (
    OBJECT_ROLE_FAMILY,
    OBJECT_ROLE_OWNER,
    PET_SEXES,
    ObjectPersonLink,
    Pet,
    TaggedObject,
)

log = logging.getLogger(__name__)

PET_OWNER_ROLES = (OBJECT_ROLE_OWNER, OBJECT_ROLE_FAMILY)


@dataclass(frozen=True)
class PetData:
    species: Optional[str] = None
    sex: Optional[str] = None
    birth_date: Optional[str] = None
    death_date: Optional[str] = None


def _clean(value: Optional[str]) -> Optional[str]:
    return (value or "").strip() or None


class PetService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_pet(self, object_id: int) -> Optional[PetData]:
        pet = self._session.get(Pet, object_id)
        if pet is None:
            return None
        return PetData(pet.species, pet.sex, pet.birth_date, pet.death_date)

    def set_pet(self, object_id: int, data: PetData) -> Pet:
        """Mark *object_id* as a pet (or update its pet data)."""
        if self._session.get(TaggedObject, object_id) is None:
            raise ValueError(f"Object id={object_id} not found")
        pet = self._session.get(Pet, object_id)
        if pet is None:
            pet = Pet(object_id=object_id)
            self._session.add(pet)
        pet.species = _clean(data.species)
        pet.sex = data.sex if data.sex in PET_SEXES else None
        pet.birth_date = _clean(data.birth_date)
        pet.death_date = _clean(data.death_date)
        self._session.flush()
        return pet

    def clear_pet(self, object_id: int) -> bool:
        """Remove the pet data; the object itself is kept."""
        pet = self._session.get(Pet, object_id)
        if pet is None:
            return False
        obj = self._session.get(TaggedObject, object_id)
        if obj is not None:
            obj.pet = None  # delete-orphan
        else:
            self._session.delete(pet)
        self._session.flush()
        return True

    def owner_ids(self, object_id: int) -> list[int]:
        rows = (
            self._session.query(ObjectPersonLink.person_id)
            .filter(
                ObjectPersonLink.object_id == object_id,
                ObjectPersonLink.role.in_(PET_OWNER_ROLES),
            )
            .distinct()
            .all()
        )
        return sorted(r[0] for r in rows)

    def merge_into(self, source_ids: Iterable[int], target_id: int) -> None:
        """Before merging objects: the target keeps its own pet data, or takes
        over the first source's when it has none."""
        if self._session.get(Pet, target_id) is not None:
            return
        for sid in sorted(source_ids):
            src = self._session.get(Pet, sid)
            if src is not None:
                self.set_pet(target_id, PetData(src.species, src.sex, src.birth_date, src.death_date))
                log.info("Pet data of object %d moved to %d", sid, target_id)
                return
