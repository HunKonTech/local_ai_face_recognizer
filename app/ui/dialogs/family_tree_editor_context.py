"""Relationship editor: birth events and twins (add-genogram-family-context).

Mixin for :class:`FamilyTreeEditorDialog`: lists the person's birth events in
the relationship list (role ``EVENT_ROW``), adds "Add birth event…" and
"Twins…" buttons, and shows the same-birth-date twin suggestion banner.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QPushButton,
    QWidget,
)

from app.db.database import session_scope
from app.db.models import Person
from app.services.family_context_service import BirthEventService, TwinService
from app.ui.i18n import t

EVENT_ROW = "birth_event"
_ROLE = 0x0100


class EditorContextMixin:
    def _build_context_section(self, layout) -> None:  # noqa: ANN001
        self._twin_banner = QWidget()
        row = QHBoxLayout(self._twin_banner)
        row.setContentsMargins(0, 0, 0, 0)
        self._twin_banner_label = QLabel()
        self._twin_banner_label.setWordWrap(True)
        row.addWidget(self._twin_banner_label, 1)
        self._twin_banner_btn = QPushButton(t("tw_suggest_btn"))
        self._twin_banner_btn.clicked.connect(self._accept_twin_suggestion)
        row.addWidget(self._twin_banner_btn)
        self._twin_banner.setVisible(False)
        layout.addWidget(self._twin_banner)
        buttons = QHBoxLayout()
        self._add_event_btn = QPushButton(t("be_add"))
        self._add_event_btn.clicked.connect(self._on_add_event)
        buttons.addWidget(self._add_event_btn)
        self._twins_btn = QPushButton(t("tw_menu"))
        self._twins_btn.clicked.connect(self._on_twins)
        buttons.addWidget(self._twins_btn)
        layout.addLayout(buttons)
        self._twin_suggestion: list[int] = []

    def _context_rows(self) -> None:
        """Append birth event rows and refresh the twin suggestion."""
        with session_scope() as s:
            events = BirthEventService(s).for_person(self._person_id)
            self._twin_suggestion = TwinService(s).suggestion_for(self._person_id)
            names = {p.id: p.name for p in s.query(Person).filter(
                Person.id.in_(self._twin_suggestion))} if self._twin_suggestion else {}
        for e in events:
            text = f"{t('be_list')}: {t('po_' + e.outcome)}"
            if e.event_date:
                text += f" ({e.event_date})"
            item = QListWidgetItem(text)
            item.setData(_ROLE, (EVENT_ROW, e.id))
            self._rel_list.addItem(item)
        if events:
            self._remove_btn.setEnabled(True)
        if self._twin_suggestion:
            self._twin_banner_label.setText(
                t("tw_suggest", names=", ".join(names[p] for p in self._twin_suggestion))
            )
        self._twin_banner.setVisible(bool(self._twin_suggestion))

    def _subject_parent_kw(self) -> dict:
        with session_scope() as s:
            p = s.get(Person, self._person_id)
            gender = p.gender if p else None
        return {"father": self._person_id} if gender == "male" else {"mother": self._person_id}

    def _on_add_event(self) -> None:
        from app.ui.dialogs.family_context_dialogs import BirthEventDialog

        if BirthEventDialog(**self._subject_parent_kw(), parent=self).exec() == QDialog.Accepted:
            self._reload()
            self.relationships_changed.emit()

    def _edit_event(self, event_id: int) -> None:
        from app.ui.dialogs.family_context_dialogs import BirthEventDialog

        event = next((e for e in self._events_of_subject() if e.id == event_id), None)
        if event is not None and BirthEventDialog(event=event, parent=self).exec() == QDialog.Accepted:
            self._reload()
            self.relationships_changed.emit()

    def _delete_event(self, event_id: int) -> None:
        with session_scope() as s:
            BirthEventService(s).delete(event_id)
        self._reload()
        self.relationships_changed.emit()

    def _events_of_subject(self):
        with session_scope() as s:
            return BirthEventService(s).for_person(self._person_id)

    def _on_twins(self) -> None:
        from app.ui.dialogs.family_context_dialogs import TwinsDialog

        if TwinsDialog(self._person_id, parent=self).exec() == QDialog.Accepted:
            self._reload()
            self.relationships_changed.emit()

    def _accept_twin_suggestion(self) -> None:
        if not self._twin_suggestion:
            return
        with session_scope() as s:
            TwinService(s).save(None, "unknown", [self._person_id, *self._twin_suggestion])
        self._reload()
        self.relationships_changed.emit()
