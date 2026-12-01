"""Health section of the person editor (add-genogram-health-markings).

Collapsed by default (sensitive data). Rows of condition + status + onset +
note; saved by ``save_person_dialog`` in the same transaction as the person.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.db.database import session_scope
from app.db.genogram_models import HEALTH_STATUSES
from app.services.health_service import HealthService, PersonConditionInfo
from app.ui.i18n import current_language, t


def _swatch(color: str) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(QColor(color))
    return QIcon(pix)


class _Row(QWidget):
    def __init__(self, catalog, item: Optional[PersonConditionInfo], on_remove, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.condition = QComboBox()
        lang = current_language()
        for area in ("illness", "substance"):
            for c in catalog:
                if c.area == area:
                    self.condition.addItem(_swatch(c.color), c.name(lang), c.code)
        row.addWidget(self.condition, 2)
        self.status = QComboBox()
        for st in HEALTH_STATUSES:
            self.status.addItem(t(f"health_status_{st}"), st)
        row.addWidget(self.status, 1)
        self.onset = QLineEdit()
        self.onset.setPlaceholderText(t("health_onset"))
        row.addWidget(self.onset, 1)
        self.note = QLineEdit()
        self.note.setPlaceholderText(t("health_note"))
        row.addWidget(self.note, 2)
        remove = QPushButton("×")
        remove.setFixedWidth(26)
        remove.setToolTip(t("health_remove"))
        remove.clicked.connect(lambda: on_remove(self))
        row.addWidget(remove)
        if item is not None:
            self.condition.setCurrentIndex(max(0, self.condition.findData(item.code)))
            self.status.setCurrentIndex(max(0, self.status.findData(item.status)))
            self.onset.setText(item.onset_date or "")
            self.note.setText(item.note or "")

    def value(self) -> PersonConditionInfo:
        return PersonConditionInfo(
            self.condition.currentData(), self.status.currentData(),
            self.onset.text(), self.note.text(),
        )


class HealthConditionsEditor(QGroupBox):
    def __init__(self, person_id: Optional[int], parent=None) -> None:
        super().__init__(t("health_section"), parent)
        self._person_id = person_id
        self.setCheckable(True)
        self.setChecked(False)  # collapsed by default
        outer = QVBoxLayout(self)
        self._body = QWidget()
        self._rows_layout = QVBoxLayout(self._body)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._body)
        buttons = QHBoxLayout()
        self._add_btn = QPushButton(t("health_add"))
        self._add_btn.clicked.connect(lambda: self._add_row(None))
        buttons.addWidget(self._add_btn)
        self._manage_btn = QPushButton(t("health_manage"))
        self._manage_btn.clicked.connect(self._manage)
        buttons.addWidget(self._manage_btn)
        buttons.addStretch(1)
        outer.addLayout(buttons)
        self._rows: list[_Row] = []
        self._loaded: list[PersonConditionInfo] = []
        self.toggled.connect(self._on_toggled)
        self._load()
        self._on_toggled(False)

    def _on_toggled(self, on: bool) -> None:
        for w in (self._body, self._add_btn, self._manage_btn):
            w.setVisible(on)

    def _load(self) -> None:
        with session_scope() as s:
            svc = HealthService(s)
            self._catalog = svc.catalog()
            if self._person_id is not None:
                self._loaded = svc.person_conditions(self._person_id)
        for item in self._loaded:
            self._add_row(item)
        if self._loaded:
            self.setTitle(f"{t('health_section')} ({len(self._loaded)})")

    def _add_row(self, item) -> None:  # noqa: ANN001
        row = _Row(self._catalog, item, self._remove_row)
        self._rows.append(row)
        self._rows_layout.addWidget(row)

    def _remove_row(self, row: _Row) -> None:
        self._rows.remove(row)
        row.setParent(None)
        row.deleteLater()

    def _manage(self) -> None:
        from app.ui.dialogs.health_catalog_dialog import HealthCatalogDialog

        HealthCatalogDialog(self).exec()
        current = self.values()
        for row in list(self._rows):
            self._remove_row(row)
        with session_scope() as s:
            self._catalog = HealthService(s).catalog()
        for item in current:
            self._add_row(item)

    def values(self) -> list[PersonConditionInfo]:
        return [r.value() for r in self._rows if r.condition.currentData()]

    def changed(self) -> bool:
        def norm(items):
            return [(i.code, i.status, (i.onset_date or "").strip() or None,
                     (i.note or "").strip() or None) for i in items]
        return norm(self.values()) != norm(self._loaded)

    def save(self, session, person_id: int) -> None:
        if self.changed():
            HealthService(session).set_person_conditions(person_id, self.values())
