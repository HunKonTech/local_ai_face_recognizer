"""Emotional links and acquaintances of a person (add-genogram-emotional-lines).

* :class:`PersonLinksDialog` — tabs listing the person's emotional links and
  acquaintances with add / edit / delete.
* :class:`EmotionalLinkDialog` — one emotional link (type picker with line
  previews, direction, period, note).
* :class:`AcquaintanceDialog` — one acquaintance (context, period, note, and
  optionally the friend family code).
* :class:`ContextsDialog` — manage own acquaintance contexts.
"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.db.database import session_scope
from app.db.genogram_models import EMOTIONAL_GROUPS, EMOTIONAL_TYPES, is_directed
from app.db.models import Person
from app.services.acquaintance_service import AcquaintanceService
from app.services.emotional_link_service import EmotionalLinkService
from app.ui.i18n import current_language, t

log = logging.getLogger(__name__)
_ROLE = 0x0100


def _name(pid: Optional[int]) -> str:
    if pid is None:
        return "—"
    with session_scope() as s:
        p = s.get(Person, pid)
        return p.name if p is not None else str(pid)


def _pick_person(parent, exclude: int) -> Optional[int]:
    from app.ui.dialogs.person_picker_dialog import PersonPickerDialog

    with session_scope() as s:
        persons = s.query(Person).order_by(Person.name).all()
        s.expunge_all()
    dlg = PersonPickerDialog(persons, title=t("pl_other_person"), exclude_person_id=exclude,
                             parent=parent)
    if dlg.exec() != QDialog.Accepted:
        return None
    return dlg.selected_person_id()


def emotional_type_combo(current: Optional[str] = None) -> QComboBox:
    """Grouped type picker (standard group first) with line previews."""
    from app.ui.widgets.family_tree.emotional_styles import preview_pixmap

    combo = QComboBox()
    for group in EMOTIONAL_GROUPS:
        combo.addItem(f"— {t(f'eg_{group}')} —", None)
        combo.model().item(combo.count() - 1).setEnabled(False)
        for code, (g, directed) in EMOTIONAL_TYPES.items():
            if g == group:
                label = t(f"et_{code}") + (" →" if directed else "")
                combo.addItem(QIcon(preview_pixmap(code)), label, code)
    idx = combo.findData(current) if current else 1
    combo.setCurrentIndex(idx if idx >= 0 else 1)
    return combo


def _period(start, end) -> str:
    return f"{start or ''}–{end or ''}" if (start or end) else ""


class EmotionalLinkDialog(QDialog):
    def __init__(self, subject: int, other: Optional[int] = None, *, link=None,
                 subtype: Optional[str] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("pl_tab_emotional"))
        self.setMinimumWidth(420)
        self._subject = subject
        self._other = other if link is None else link.other(subject)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        row = QHBoxLayout()
        self._other_label = QLabel(_name(self._other))
        row.addWidget(self._other_label, 1)
        choose = QPushButton(t("pl_choose_person"))
        choose.clicked.connect(self._choose)
        row.addWidget(choose)
        form.addRow(t("pl_other_person"), row)
        self._type = emotional_type_combo(link.subtype if link else subtype)
        self._type.currentIndexChanged.connect(self._sync)
        form.addRow(t("pl_type"), self._type)
        self._direction = QComboBox()
        form.addRow(t("pl_direction"), self._direction)
        self._start = QLineEdit(link.start_date or "" if link else "")
        self._start.setPlaceholderText(t("ft_date_placeholder"))
        self._end = QLineEdit(link.end_date or "" if link else "")
        self._end.setPlaceholderText(t("ft_date_placeholder"))
        form.addRow(t("pl_from"), self._start)
        form.addRow(t("pl_until"), self._end)
        self._note = QLineEdit(link.note or "" if link else "")
        form.addRow(t("pl_note"), self._note)
        layout.addLayout(form)
        box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        self._link = link
        self._fill_direction(link.person_a_id if link else subject)
        self._sync()

    def _fill_direction(self, first: int) -> None:
        self._direction.clear()
        me, other = _name(self._subject), _name(self._other)
        self._direction.addItem(t("pl_from_me", a=me, b=other), self._subject)
        self._direction.addItem(t("pl_from_me", a=other, b=me), self._other)
        self._direction.setCurrentIndex(0 if first == self._subject else 1)

    def _choose(self) -> None:
        pid = _pick_person(self, self._subject)
        if pid is not None:
            self._other = pid
            self._other_label.setText(_name(pid))
            self._fill_direction(self._subject)

    def _sync(self, *_a) -> None:
        code = self._type.currentData()
        self._direction.setEnabled(bool(code) and is_directed(code))

    def values(self) -> tuple[int, int, str]:
        code = self._type.currentData()
        first = self._direction.currentData() if is_directed(code) else self._subject
        second = self._other if first == self._subject else self._subject
        return first, second, code

    def accept(self) -> None:
        if self._other is None or not self._type.currentData():
            QMessageBox.warning(self, t("pl_error"), t("pl_other_person"))
            return
        a, b, code = self.values()
        try:
            with session_scope() as s:
                svc = EmotionalLinkService(s)
                kw = dict(start_date=self._start.text(), end_date=self._end.text(),
                          note=self._note.text())
                if self._link is None:
                    svc.add(a, b, code, **kw)
                else:
                    svc.update(self._link.id, a, b, code, **kw)
        except ValueError as exc:
            QMessageBox.warning(self, t("pl_error"), str(exc))
            return
        super().accept()


def _context_combo(current: Optional[str]) -> QComboBox:
    combo = QComboBox()
    combo.addItem(t("pl_context_none"), None)
    lang = current_language()
    with session_scope() as s:
        for c in AcquaintanceService(s).contexts():
            combo.addItem(c.name(lang), c.code)
    idx = combo.findData(current)
    combo.setCurrentIndex(idx if idx >= 0 else 0)
    return combo


class AcquaintanceDialog(QDialog):
    """Create or edit one acquaintance link between *anchor* and *other*."""

    def __init__(self, anchor: int, other: int, *, link=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("pl_acquaintance_title", a=_name(anchor), b=_name(other)))
        self.setMinimumWidth(400)
        self._anchor, self._other, self._link = anchor, other, link
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._context = _context_combo(link.context_code if link else "friend")
        form.addRow(t("pl_context"), self._context)
        self._start = QLineEdit(link.start_date or "" if link else "")
        self._end = QLineEdit(link.end_date or "" if link else "")
        for edit in (self._start, self._end):
            edit.setPlaceholderText(t("ft_date_placeholder"))
        form.addRow(t("pl_from"), self._start)
        form.addRow(t("pl_until"), self._end)
        self._note = QLineEdit(link.note or "" if link else "")
        form.addRow(t("pl_note"), self._note)
        layout.addLayout(form)
        # Offer the friend code only for new links whose anchor has a code.
        with session_scope() as s:
            anchor_p = s.get(Person, anchor)
            code = AcquaintanceService.suggest_friend_code(anchor_p.family_code if anchor_p else None)
        self._code = code if link is None else None
        self.code_check = QCheckBox(t("pl_add_code", code=self._code or ""))
        self.code_check.setVisible(bool(self._code))
        layout.addWidget(self.code_check)
        box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def accept(self) -> None:
        try:
            with session_scope() as s:
                svc = AcquaintanceService(s)
                kw = dict(start_date=self._start.text(), end_date=self._end.text(),
                          note=self._note.text())
                ctx = self._context.currentData()
                if self._link is None:
                    svc.add(self._anchor, self._other, ctx, **kw)
                    if self._code and self.code_check.isChecked():
                        svc.append_friend_code(self._other, self._code)
                else:
                    svc.update(self._link.id, ctx, **kw)
        except ValueError as exc:
            QMessageBox.warning(self, t("pl_error"), str(exc))
            return
        super().accept()


class ContextsDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("pl_contexts_title"))
        self.setMinimumSize(320, 320)
        layout = QVBoxLayout(self)
        self._list = QListWidget()
        layout.addWidget(self._list)
        row = QHBoxLayout()
        for label, slot in ((t("pl_add"), self._add), (t("pl_context_rename"), self._rename),
                            (t("pl_delete"), self._delete)):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            row.addWidget(btn)
        layout.addLayout(row)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        layout.addWidget(box)
        self._reload()

    def _reload(self) -> None:
        self._list.clear()
        lang = current_language()
        with session_scope() as s:
            for c in AcquaintanceService(s).contexts():
                item = QListWidgetItem(c.name(lang) + ("" if not c.is_builtin else " *"))
                item.setData(_ROLE, c.code)
                self._list.addItem(item)

    def _current(self) -> Optional[str]:
        item = self._list.currentItem()
        return item.data(_ROLE) if item else None

    def _run(self, fn) -> None:  # noqa: ANN001
        try:
            with session_scope() as s:
                fn(AcquaintanceService(s))
        except ValueError as exc:
            QMessageBox.warning(self, t("pl_error"), str(exc))
        self._reload()

    def _add(self) -> None:
        name, ok = QInputDialog.getText(self, t("pl_contexts_title"), t("pl_context_new"))
        if ok and name.strip():
            self._run(lambda svc: svc.add_context(name))

    def _rename(self) -> None:
        code = self._current()
        if code is None:
            return
        name, ok = QInputDialog.getText(self, t("pl_contexts_title"), t("pl_context_new"))
        if ok and name.strip():
            self._run(lambda svc: svc.rename_context(code, name))

    def _delete(self) -> None:
        code = self._current()
        if code is not None:
            self._run(lambda svc: svc.delete_context(code))


class PersonLinksDialog(QDialog):
    def __init__(self, person_id: int, parent=None) -> None:
        super().__init__(parent)
        self._pid = person_id
        self.changed = False
        self.setWindowTitle(t("pl_title", name=_name(person_id)))
        self.setMinimumSize(480, 420)
        layout = QVBoxLayout(self)
        self._tabs = QTabWidget()
        self._emo_list = QListWidget()
        self._acq_list = QListWidget()
        self._emo_list.itemDoubleClicked.connect(lambda _i: self._edit_emotional())
        self._acq_list.itemDoubleClicked.connect(lambda _i: self._edit_acquaintance())
        self._tabs.addTab(self._tab(self._emo_list, self._add_emotional, self._edit_emotional,
                                    self._delete_emotional), t("pl_tab_emotional"))
        self._tabs.addTab(self._tab(self._acq_list, self._add_acquaintance,
                                    self._edit_acquaintance, self._delete_acquaintance,
                                    extra=(t("pl_manage_contexts"), self._contexts)),
                          t("pl_tab_acquaintances"))
        layout.addWidget(self._tabs)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        layout.addWidget(box)
        self._reload()

    def _tab(self, lst, add, edit, delete, extra=None) -> QWidget:  # noqa: ANN001
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(lst)
        row = QHBoxLayout()
        buttons = [(t("pl_add"), add), (t("pl_edit"), edit), (t("pl_delete"), delete)]
        if extra:
            buttons.append(extra)
        for label, slot in buttons:
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            row.addWidget(btn)
        v.addLayout(row)
        return w

    def _reload(self) -> None:
        self._emo_list.clear()
        self._acq_list.clear()
        lang = current_language()
        with session_scope() as s:
            names = {p.id: p.name for p in s.query(Person.id, Person.name)}
            for link in EmotionalLinkService(s).for_person(self._pid):
                arrow = "→" if is_directed(link.subtype) else "—"
                text = (f"{names.get(link.person_a_id, '?')} {arrow} "
                        f"{names.get(link.person_b_id, '?')}: {t('et_' + link.subtype)}")
                per = _period(link.start_date, link.end_date)
                item = QListWidgetItem(t("pl_row_period", text=text, period=per) if per else text)
                item.setData(_ROLE, link)
                self._emo_list.addItem(item)
            ctx = {c.code: c.name(lang) for c in AcquaintanceService(s).contexts()}
            for link in AcquaintanceService(s).for_person(self._pid):
                label = ctx.get(link.context_code, t("pl_context_none"))
                text = f"{names.get(link.other(self._pid), '?')}: {label}"
                per = _period(link.start_date, link.end_date)
                item = QListWidgetItem(t("pl_row_period", text=text, period=per) if per else text)
                item.setData(_ROLE, link)
                self._acq_list.addItem(item)

    def _selected(self, lst):  # noqa: ANN001
        item = lst.currentItem()
        return item.data(_ROLE) if item else None

    def _done(self, ok: bool) -> None:
        if ok:
            self.changed = True
            self._reload()

    def _add_emotional(self) -> None:
        self._done(EmotionalLinkDialog(self._pid, parent=self).exec() == QDialog.Accepted)

    def _edit_emotional(self) -> None:
        link = self._selected(self._emo_list)
        if link is not None:
            self._done(EmotionalLinkDialog(self._pid, link=link, parent=self).exec()
                       == QDialog.Accepted)

    def _delete_emotional(self) -> None:
        link = self._selected(self._emo_list)
        if link is not None:
            with session_scope() as s:
                EmotionalLinkService(s).delete(link.id)
            self._done(True)

    def _add_acquaintance(self) -> None:
        other = _pick_person(self, self._pid)
        if other is not None:
            self._done(AcquaintanceDialog(self._pid, other, parent=self).exec()
                       == QDialog.Accepted)

    def _edit_acquaintance(self) -> None:
        link = self._selected(self._acq_list)
        if link is not None:
            self._done(AcquaintanceDialog(self._pid, link.other(self._pid), link=link,
                                          parent=self).exec() == QDialog.Accepted)

    def _delete_acquaintance(self) -> None:
        link = self._selected(self._acq_list)
        if link is not None:
            with session_scope() as s:
                AcquaintanceService(s).delete(link.id)
            self._done(True)

    def _contexts(self) -> None:
        ContextsDialog(self).exec()
        self._reload()


def edit_person_links(person_id: int, parent=None) -> bool:
    """Open the links dialog; True when anything was changed."""
    dlg = PersonLinksDialog(person_id, parent=parent)
    dlg.exec()
    return dlg.changed
