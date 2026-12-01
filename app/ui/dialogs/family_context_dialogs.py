"""Editors for birth events, twins, backgrounds and households
(add-genogram-family-context).

* :class:`BirthEventDialog` — one pregnancy / outcome.
* :class:`TwinsDialog` — the twin set of a person (siblings + kind).
* :class:`BackgroundCatalogDialog` — user-defined cultural backgrounds.
* :class:`HouseholdsDialog` / :class:`HouseholdDialog` — a person's households.
"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.db.database import session_scope
from app.db.genogram_models import BACKGROUND_PATTERNS, PREGNANCY_OUTCOMES, TWIN_KINDS
from app.db.models import Person
from app.services.family_context_service import (
    BackgroundService,
    BirthEventService,
    HouseholdService,
    TwinService,
)
from app.ui.i18n import t

log = logging.getLogger(__name__)
_ROLE = Qt.UserRole


def _names(ids) -> dict[int, str]:  # noqa: ANN001
    ids = [i for i in ids if i is not None]
    if not ids:
        return {}
    with session_scope() as s:
        return {p.id: p.name for p in s.query(Person).filter(Person.id.in_(ids))}


def _person_combo(current: Optional[int], candidates: list[int]) -> QComboBox:
    combo = QComboBox()
    combo.addItem(t("be_none"), None)
    names = _names(candidates)
    for pid in candidates:
        combo.addItem(names.get(pid, str(pid)), pid)
    idx = combo.findData(current)
    combo.setCurrentIndex(idx if idx >= 0 else 0)
    return combo


class BirthEventDialog(QDialog):
    def __init__(self, *, mother: Optional[int] = None, father: Optional[int] = None,
                 event=None, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setWindowTitle(t("be_title"))
        self.setMinimumWidth(380)
        self._event = event
        if event is not None:
            mother, father = event.mother_id, event.father_id
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.outcome = QComboBox()
        for o in PREGNANCY_OUTCOMES:
            self.outcome.addItem(t(f"po_{o}"), o)
        if event is not None:
            self.outcome.setCurrentIndex(self.outcome.findData(event.outcome))
        form.addRow(t("be_outcome"), self.outcome)
        parents = [p for p in (mother, father) if p is not None]
        self.mother = _person_combo(mother, parents)
        self.father = _person_combo(father, parents)
        form.addRow(t("be_mother"), self.mother)
        form.addRow(t("be_father"), self.father)
        self.date = QLineEdit(event.event_date or "" if event else "")
        self.date.setPlaceholderText(t("ft_date_placeholder"))
        form.addRow(t("be_date"), self.date)
        self.sex = QComboBox()
        for code, key in ((None, "be_none"), ("male", "gender_male"), ("female", "gender_female")):
            self.sex.addItem(t(key), code)
        if event is not None:
            self.sex.setCurrentIndex(max(0, self.sex.findData(event.sex)))
        form.addRow(t("be_sex"), self.sex)
        self.weeks = QSpinBox()
        self.weeks.setRange(0, 45)
        self.weeks.setSpecialValueText(t("be_none"))
        self.weeks.setValue(event.gestation_weeks or 0 if event else 0)
        form.addRow(t("be_weeks"), self.weeks)
        self.note = QLineEdit(event.note or "" if event else "")
        form.addRow(t("pl_note"), self.note)
        layout.addLayout(form)
        box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def accept(self) -> None:
        try:
            with session_scope() as s:
                BirthEventService(s).save(
                    self._event.id if self._event else None,
                    mother_id=self.mother.currentData(), father_id=self.father.currentData(),
                    outcome=self.outcome.currentData(), event_date=self.date.text(),
                    sex=self.sex.currentData(), gestation_weeks=self.weeks.value() or None,
                    person_id=self._event.person_id if self._event else None,
                    note=self.note.text(),
                )
        except ValueError as exc:
            QMessageBox.warning(self, t("be_error"), str(exc))
            return
        super().accept()


class TwinsDialog(QDialog):
    """Choose which siblings form a twin set with *person* and the kind."""

    def __init__(self, person: int, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setWindowTitle(t("tw_title"))
        self.setMinimumWidth(340)
        self._person = person
        with session_scope() as s:
            tw = TwinService(s)
            current = tw.set_of(person)
            from app.db.models import Relationship
            from app.services.family_context_service import _parents

            parents = _parents(s, person)
            sibs = sorted({b for (b,) in s.query(Relationship.person_b_id).filter(
                Relationship.relationship_type == "ParentChild",
                Relationship.person_a_id.in_(list(parents)))} - {person}) if parents else []
        self._set_id = current.id if current else None
        names = _names(sibs + [person])
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.kind = QComboBox()
        for k in TWIN_KINDS:
            self.kind.addItem(t(f"tw_{k}"), k)
        if current:
            self.kind.setCurrentIndex(self.kind.findData(current.kind))
        form.addRow(t("tw_kind"), self.kind)
        layout.addLayout(form)
        self.members = QListWidget()
        for sid in sibs:
            item = QListWidgetItem(names.get(sid, str(sid)))
            item.setData(_ROLE, sid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if current and sid in current.members else Qt.Unchecked)
            self.members.addItem(item)
        layout.addWidget(self.members)
        row = QHBoxLayout()
        self.remove_btn = QPushButton(t("tw_remove"))
        self.remove_btn.setEnabled(current is not None)
        self.remove_btn.clicked.connect(self._remove)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        layout.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def checked(self) -> list[int]:
        return [self.members.item(i).data(_ROLE) for i in range(self.members.count())
                if self.members.item(i).checkState() == Qt.Checked]

    def _remove(self) -> None:
        if self._set_id is not None:
            with session_scope() as s:
                TwinService(s).delete(self._set_id)
        super().accept()

    def accept(self) -> None:
        members = [self._person, *self.checked()]
        try:
            with session_scope() as s:
                tw = TwinService(s)
                if len(members) >= 2 and not tw.share_parent(members):
                    answer = QMessageBox.question(self, t("tw_title"), t("tw_no_parent"))
                    if answer != QMessageBox.Yes:
                        return
                tw.save(self._set_id, self.kind.currentData(), members)
        except ValueError as exc:
            QMessageBox.warning(self, t("be_error"), str(exc))
            return
        super().accept()


def _pattern_icon(pattern: str, color: str) -> QIcon:
    from PySide6.QtGui import QPainter

    from app.ui.widgets.family_tree.family_context import pattern_brush

    pix = QPixmap(24, 16)
    pix.fill(QColor("#ffffff"))
    p = QPainter(pix)
    p.fillRect(pix.rect(), pattern_brush(pattern, color))
    p.end()
    return QIcon(pix)


class BackgroundCatalogDialog(QDialog):
    def __init__(self, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setWindowTitle(t("bg_catalog_title"))
        self.setMinimumSize(380, 380)
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda *_a: self._load_current())
        layout.addWidget(self.list)
        form = QFormLayout()
        self.name = QLineEdit()
        form.addRow(t("bg_name"), self.name)
        self.pattern = QComboBox()
        for pat in BACKGROUND_PATTERNS:
            self.pattern.addItem(t(f"bp_{pat}"), pat)
        form.addRow(t("bg_pattern"), self.pattern)
        self._color = "#607d8b"
        self.color_btn = QPushButton(t("bg_color"))
        self.color_btn.clicked.connect(self._pick_color)
        form.addRow("", self.color_btn)
        layout.addLayout(form)
        row = QHBoxLayout()
        for key, slot in (("bg_add", self._add), ("bg_save", self._save), ("bg_delete", self._delete)):
            btn = QPushButton(t(key))
            btn.clicked.connect(slot)
            row.addWidget(btn)
        layout.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        layout.addWidget(box)
        self._reload()

    def _reload(self, select: Optional[int] = None) -> None:
        self.list.clear()
        with session_scope() as s:
            self._items = {b.id: b for b in BackgroundService(s).catalog()}
        for b in self._items.values():
            item = QListWidgetItem(_pattern_icon(b.pattern, b.color), b.name)
            item.setData(_ROLE, b.id)
            self.list.addItem(item)
            if b.id == select:
                self.list.setCurrentItem(item)

    def _current(self):
        item = self.list.currentItem()
        return self._items.get(item.data(_ROLE)) if item else None

    def _load_current(self) -> None:
        b = self._current()
        if b is not None:
            self.name.setText(b.name)
            self.pattern.setCurrentIndex(self.pattern.findData(b.pattern))
            self._color = b.color

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self._color), self)
        if c.isValid():
            self._color = c.name()

    def _run(self, fn) -> None:  # noqa: ANN001
        try:
            with session_scope() as s:
                result = fn(BackgroundService(s))
        except ValueError as exc:
            QMessageBox.warning(self, t("bg_error"), str(exc))
            return
        self._reload(getattr(result, "id", None))

    def _add(self) -> None:
        self._run(lambda svc: svc.save(None, self.name.text(), self.pattern.currentData(),
                                       self._color))

    def _save(self) -> None:
        b = self._current()
        if b is not None:
            self._run(lambda svc: svc.save(b.id, self.name.text(), self.pattern.currentData(),
                                           self._color))

    def _delete(self) -> None:
        b = self._current()
        if b is not None:
            self._run(lambda svc: svc.delete(b.id))


class HouseholdDialog(QDialog):
    def __init__(self, person: int, household=None, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setWindowTitle(t("hh_edit_title"))
        self.setMinimumSize(460, 380)
        self._hh = household
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(household.name or "" if household else "")
        form.addRow(t("hh_name"), self.name)
        self.start = QLineEdit(household.start_date or "" if household else "")
        self.end = QLineEdit(household.end_date or "" if household else "")
        form.addRow(t("hh_from"), self.start)
        form.addRow(t("hh_until"), self.end)
        self.note = QLineEdit(household.note or "" if household else "")
        form.addRow(t("hh_note"), self.note)
        layout.addLayout(form)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([t("hh_members"), t("hh_from"), t("hh_until")])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        members = household.members if household else ((person, None, None),)
        names = _names([m[0] for m in members])
        for pid, s, e in members:
            self._add_member_row(pid, names.get(pid, str(pid)), s, e)
        row = QHBoxLayout()
        add = QPushButton(t("hh_add_member"))
        add.clicked.connect(self._add_member)
        rem = QPushButton(t("hh_remove_member"))
        rem.clicked.connect(lambda: self.table.removeRow(self.table.currentRow())
                            if self.table.currentRow() >= 0 else None)
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        layout.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def _add_member_row(self, pid: int, name: str, start=None, end=None) -> None:  # noqa: ANN001
        r = self.table.rowCount()
        self.table.insertRow(r)
        item = QTableWidgetItem(name)
        item.setData(_ROLE, pid)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, 0, item)
        self.table.setItem(r, 1, QTableWidgetItem(start or ""))
        self.table.setItem(r, 2, QTableWidgetItem(end or ""))

    def _add_member(self) -> None:
        from app.ui.dialogs.person_links_dialog import _pick_person

        pid = _pick_person(self, -1)
        if pid is not None:
            self._add_member_row(pid, _names([pid]).get(pid, str(pid)))

    def members(self) -> list[tuple]:
        out = []
        for r in range(self.table.rowCount()):
            pid = self.table.item(r, 0).data(_ROLE)
            s = self.table.item(r, 1).text() if self.table.item(r, 1) else ""
            e = self.table.item(r, 2).text() if self.table.item(r, 2) else ""
            out.append((pid, s, e))
        return out

    def accept(self) -> None:
        with session_scope() as s:
            HouseholdService(s).save(
                self._hh.id if self._hh else None, name=self.name.text(),
                place_id=self._hh.place_id if self._hh else None, start_date=self.start.text(),
                end_date=self.end.text(), color=self._hh.color if self._hh else None,
                note=self.note.text(), members=self.members(),
            )
        super().accept()


class HouseholdsDialog(QDialog):
    def __init__(self, person: int, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self._person = person
        self.changed = False
        self.setWindowTitle(t("hh_title", name=_names([person]).get(person, "")))
        self.setMinimumSize(360, 300)
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _i: self._edit())
        layout.addWidget(self.list)
        row = QHBoxLayout()
        for key, slot in (("pl_add", self._add), ("pl_edit", self._edit), ("pl_delete", self._delete)):
            btn = QPushButton(t(key))
            btn.clicked.connect(slot)
            row.addWidget(btn)
        layout.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        layout.addWidget(box)
        self._reload()

    def _reload(self) -> None:
        self.list.clear()
        with session_scope() as s:
            self._items = HouseholdService(s).for_person(self._person)
        for hh in self._items:
            period = f" ({hh.start_date or ''}–{hh.end_date or ''})" if (hh.start_date or hh.end_date) else ""
            item = QListWidgetItem(f"{hh.name or t('hh_unnamed')}{period} · {len(hh.members)}")
            item.setData(_ROLE, hh.id)
            self.list.addItem(item)

    def _current(self):
        item = self.list.currentItem()
        if item is None:
            return None
        return next((h for h in self._items if h.id == item.data(_ROLE)), None)

    def _done(self, ok: bool) -> None:
        if ok:
            self.changed = True
            self._reload()

    def _add(self) -> None:
        self._done(HouseholdDialog(self._person, parent=self).exec() == QDialog.Accepted)

    def _edit(self) -> None:
        hh = self._current()
        if hh is not None:
            self._done(HouseholdDialog(self._person, hh, parent=self).exec() == QDialog.Accepted)

    def _delete(self) -> None:
        hh = self._current()
        if hh is not None:
            with session_scope() as s:
                HouseholdService(s).delete(hh.id)
            self._done(True)


def edit_households(person_id: int, parent=None) -> bool:  # noqa: ANN001
    dlg = HouseholdsDialog(person_id, parent=parent)
    dlg.exec()
    return dlg.changed
