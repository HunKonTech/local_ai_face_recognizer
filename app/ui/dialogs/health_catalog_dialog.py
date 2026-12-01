"""Manage the health condition catalog (add-genogram-health-markings).

Own conditions: add, rename, recolour, change area, delete (not when in
use). Built-in conditions: recolour only.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from app.db.database import session_scope
from app.services.health_service import HealthService
from app.ui.i18n import current_language, t

_ROLE = 0x0100


class HealthCatalogDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("health_catalog_title"))
        self.setMinimumSize(380, 420)
        layout = QVBoxLayout(self)
        self._list = QListWidget()
        self._list.currentItemChanged.connect(lambda *_a: self._sync())
        layout.addWidget(self._list)
        row = QHBoxLayout()
        self._buttons = {}
        for key, slot in (("health_catalog_add", self._add), ("health_catalog_rename", self._rename),
                          ("health_catalog_color", self._recolor),
                          ("health_catalog_delete", self._delete)):
            btn = QPushButton(t(key))
            btn.clicked.connect(slot)
            row.addWidget(btn)
            self._buttons[key] = btn
        layout.addLayout(row)
        self._area = QComboBox()
        for area in ("illness", "substance"):
            self._area.addItem(t(f"health_area_{area}"), area)
        self._area.activated.connect(self._change_area)
        layout.addWidget(self._area)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        layout.addWidget(box)
        self._reload()

    def _reload(self, select: Optional[str] = None) -> None:
        self._list.clear()
        lang = current_language()
        with session_scope() as s:
            self._items = {c.code: c for c in HealthService(s).catalog()}
        for c in self._items.values():
            pix = QPixmap(14, 14)
            pix.fill(QColor(c.color))
            label = c.name(lang) + ("" if not c.is_builtin else " *")
            item = QListWidgetItem(QIcon(pix), label)
            item.setData(_ROLE, c.code)
            self._list.addItem(item)
            if c.code == select:
                self._list.setCurrentItem(item)
        self._sync()

    def _current(self):
        item = self._list.currentItem()
        return self._items.get(item.data(_ROLE)) if item else None

    def _sync(self) -> None:
        c = self._current()
        own = c is not None and not c.is_builtin
        for key in ("health_catalog_rename", "health_catalog_delete"):
            self._buttons[key].setEnabled(own)
        self._buttons["health_catalog_color"].setEnabled(c is not None)
        self._area.setEnabled(own)
        if c is not None:
            self._area.setCurrentIndex(self._area.findData(c.area))

    def _run(self, fn, select=None) -> bool:  # noqa: ANN001
        try:
            with session_scope() as s:
                fn(HealthService(s))
        except ValueError as exc:
            QMessageBox.warning(self, t("health_error"), str(exc))
            return False
        finally:
            self._reload(select)
        return True

    def _add(self) -> None:
        name, ok = QInputDialog.getText(self, t("health_catalog_title"), t("health_catalog_new"))
        if not ok or not name.strip():
            return
        self._run(lambda svc: svc.add_condition(name, "#607d8b", "illness"))

    def _rename(self) -> None:
        c = self._current()
        if c is None:
            return
        name, ok = QInputDialog.getText(self, t("health_catalog_title"), t("health_catalog_new"),
                                        text=c.name(current_language()))
        if ok and name.strip():
            self._run(lambda svc: svc.update_condition(c.code, name=name), select=c.code)

    def _recolor(self) -> None:
        c = self._current()
        if c is None:
            return
        color = QColorDialog.getColor(QColor(c.color), self)
        if color.isValid():
            self._run(lambda svc: svc.update_condition(c.code, color=color.name()), select=c.code)

    def _change_area(self, *_a) -> None:
        c = self._current()
        if c is not None and not c.is_builtin:
            area = self._area.currentData()
            self._run(lambda svc: svc.update_condition(c.code, area=area), select=c.code)

    def _delete(self) -> None:
        c = self._current()
        if c is not None:
            self._run(lambda svc: svc.delete_condition(c.code))
