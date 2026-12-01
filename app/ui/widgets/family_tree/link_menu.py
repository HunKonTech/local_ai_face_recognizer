"""Menu shown after dragging a line from one person to another (both apps).

Offers an emotional link, an acquaintance, or a family relationship between
*source* and *target*; returns True when something was stored so the caller
redraws. The person the drag started from is the acquaintance anchor
(add-genogram-emotional-lines, D10).
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QDialog, QMenu, QMessageBox

from app.db.database import session_scope
from app.db.models import Person
from app.services.relationship_actions import RELATIONS, create_relationship, target_parents
from app.ui.i18n import t

log = logging.getLogger(__name__)


def build_link_menu(parent, source: int, target: int) -> tuple[QMenu, dict]:
    """The menu and ``{action: choice}``; choice is "emotional", "acquaintance" or a relation."""
    with session_scope() as s:
        names = {p.id: p.name for p in s.query(Person).filter(Person.id.in_([source, target]))}
        has_parents = bool(target_parents(s, target))
    a, b = names.get(source, "?"), names.get(target, "?")
    menu = QMenu(parent)
    choices: dict = {}
    choices[menu.addAction(t("lm_emotional"))] = "emotional"
    choices[menu.addAction(t("lm_acquaintance"))] = "acquaintance"
    menu.addSeparator()
    for rel in RELATIONS:
        if rel == "sibling" and not has_parents:
            continue
        choices[menu.addAction(t(f"lm_{rel}", a=a, b=b))] = rel
    return menu, choices


def apply_link_choice(parent, source: int, target: int, choice: str) -> bool:
    from app.ui.dialogs.person_links_dialog import AcquaintanceDialog, EmotionalLinkDialog

    if choice == "emotional":
        return EmotionalLinkDialog(source, target, parent=parent).exec() == QDialog.Accepted
    if choice == "acquaintance":
        return AcquaintanceDialog(source, target, parent=parent).exec() == QDialog.Accepted
    try:
        with session_scope() as s:
            create_relationship(s, source, target, choice)
    except Exception as exc:  # noqa: BLE001
        log.exception("Relationship from drag failed")
        QMessageBox.warning(parent, t("pl_error"), str(exc))
        return False
    return True


def run_link_menu(parent, source: int, target: int, global_pos) -> bool:  # noqa: ANN001
    menu, choices = build_link_menu(parent, source, target)
    chosen = menu.exec(global_pos)
    if chosen is None or chosen not in choices:
        return False
    return apply_link_choice(parent, source, target, choices[chosen])
