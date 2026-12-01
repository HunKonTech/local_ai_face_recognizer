"""Create a family relationship between two persons (shared by both apps).

Moved out of Tree Studio's drop handler so the tree's drag-to-connect menu in
Face-Local writes relationships the same way (add-genogram-emotional-lines).
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.services.family_service import FamilyService

RELATIONS = ("parent", "child", "spouse", "sibling")


def target_parents(session: Session, target: int) -> list[int]:
    return FamilyService(session)._parent_ids(target)


def create_relationship(session: Session, pid: int, target: int, relation: str,
                        parents=None) -> None:  # noqa: ANN001
    """Write *pid* as the *relation* of *target* (e.g. "parent": pid is target's parent).

    For "sibling", *parents* overrides the target's stored parents (Tree Studio
    passes the drawn parents, which include inferred co-parents).
    """
    fam = FamilyService(session)
    if relation == "parent":
        fam.add_parent_child(pid, target)
    elif relation == "child":
        fam.add_parent_child(target, pid)
    elif relation == "spouse":
        fam.add_spouse(target, pid)
    elif relation == "sibling":
        parents = list(parents) if parents is not None else target_parents(session, target)
        if not parents:
            raise ValueError("target has no parents")
        for parent in parents:
            fam.add_parent_child(parent, pid)
    else:
        raise ValueError(relation)
