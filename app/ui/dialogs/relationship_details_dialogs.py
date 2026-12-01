"""Genogram relationship details (add-genogram-style).

* :class:`CoupleDetailsDialog` — the marriage period dialog plus couple status
  and each partner's marriage order (manual or derived).
* :class:`ParentKindDialog` — the kind of one parent–child relationship.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.db.database import session_scope
from app.db.models import COUPLE_STATUSES, PARENT_KINDS, Person
from app.ui.dialogs.family_tree_editor_dialog import MarriagePeriodDialog
from app.ui.i18n import t


def couple_status_combo(current: Optional[str]) -> QComboBox:
    combo = QComboBox()
    combo.addItem(t("cs_default"), None)
    for code in COUPLE_STATUSES:
        combo.addItem(t(f"cs_{code}"), code)
    idx = combo.findData(current)
    combo.setCurrentIndex(idx if idx >= 0 else 0)
    return combo


def parent_kind_combo(current: Optional[str]) -> QComboBox:
    combo = QComboBox()
    combo.addItem(t("pk_default"), None)
    for code in PARENT_KINDS:
        combo.addItem(t(f"pk_{code}"), code)
    idx = combo.findData(current)
    combo.setCurrentIndex(idx if idx >= 0 else 0)
    return combo


class _OrderRow(QWidget):
    """Spin box (0 = derived) + derived/manual note + "Fill in" button."""

    def __init__(self, manual: Optional[int], derived: Optional[int], parent=None) -> None:
        super().__init__(parent)
        self._derived = derived
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.spin = QSpinBox()
        self.spin.setRange(0, 20)
        self.spin.setSpecialValueText(t("marriage_order_none"))
        self.spin.setValue(manual or 0)
        row.addWidget(self.spin)
        self.note = QLabel()
        self.note.setStyleSheet("color:#888;")
        row.addWidget(self.note, 1)
        self.fill_btn = QPushButton(t("marriage_order_fill"))
        self.fill_btn.setToolTip(t("marriage_order_fill_tip"))
        self.fill_btn.clicked.connect(self._fill)
        row.addWidget(self.fill_btn)
        self.spin.valueChanged.connect(self._update)
        self._update()

    def _fill(self) -> None:
        if self._derived:
            self.spin.setValue(self._derived)

    def _update(self, *_a) -> None:
        manual = self.spin.value() > 0
        if manual:
            self.note.setText(t("marriage_order_manual"))
        elif self._derived:
            self.note.setText(t("marriage_order_derived", n=self._derived))
        else:
            self.note.setText("")
        self.fill_btn.setEnabled(not manual and bool(self._derived))

    def value(self) -> Optional[int]:
        return self.spin.value() or None


class CoupleDetailsDialog(MarriagePeriodDialog):
    """Marriage period + couple status + per-partner marriage order."""

    def __init__(
        self,
        subject_name: str,
        spouse_name: str,
        start: Optional[str],
        end: Optional[str],
        place: Optional[str],
        status: Optional[str],
        subject_order: tuple[Optional[int], Optional[int]],
        spouse_order: tuple[Optional[int], Optional[int]],
        parent: Optional[QWidget] = None,
        subject_id: Optional[int] = None,
        spouse_id: Optional[int] = None,
    ) -> None:
        """*_order* tuples are ``(manual, derived)``."""
        super().__init__(spouse_name, start, end, place, parent=parent)
        layout: QVBoxLayout = self.layout()
        form = QFormLayout()
        self._status = couple_status_combo(status)
        form.addRow(t("couple_status"), self._status)
        self._subject_order = _OrderRow(*subject_order)
        form.addRow(t("marriage_order_for", name=subject_name), self._subject_order)
        self._spouse_order = _OrderRow(*spouse_order)
        form.addRow(t("marriage_order_for", name=spouse_name), self._spouse_order)
        layout.insertLayout(layout.count() - 1, form)
        self._partners = (subject_id, spouse_id)
        if subject_id is not None and spouse_id is not None:
            add_event = QPushButton(t("be_add"))
            add_event.clicked.connect(self._add_birth_event)
            layout.insertWidget(layout.count() - 1, add_event)

    def _add_birth_event(self) -> None:
        from app.ui.dialogs.family_context_dialogs import BirthEventDialog

        a, b = self._partners
        with session_scope() as s:
            ga = getattr(s.get(Person, a), "gender", None)
        mother, father = (b, a) if ga == "male" else (a, b)
        BirthEventDialog(mother=mother, father=father, parent=self).exec()

    def couple_status(self) -> Optional[str]:
        return self._status.currentData()

    def subject_order(self) -> Optional[int]:
        return self._subject_order.value()

    def spouse_order(self) -> Optional[int]:
        return self._spouse_order.value()


class ParentKindDialog(QDialog):
    """Choose the kind of one parent–child relationship."""

    def __init__(self, title: str, kind: Optional[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(320)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._kind = parent_kind_combo(kind)
        form.addRow(t("parent_kind"), self._kind)
        layout.addLayout(form)
        buttons = QDialogButtonBox()
        buttons.addButton(t("ft_save_code"), QDialogButtonBox.AcceptRole)
        buttons.addButton(t("cancel"), QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def kind(self) -> Optional[str]:
        return self._kind.currentData()
