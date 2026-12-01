"""Cultural background section of the person editor (add-genogram-family-context).

Checkable list of the user's backgrounds; drag to reorder (the order is the
stripe order on the symbol). Saved by ``save_person_dialog``.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from app.db.database import session_scope
from app.services.family_context_service import BackgroundService
from app.ui.i18n import t

_ROLE = Qt.UserRole


class BackgroundsEditor(QGroupBox):
    def __init__(self, person_id: Optional[int], parent=None) -> None:  # noqa: ANN001
        super().__init__(t("bg_section"), parent)
        self._person_id = person_id
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.setMaximumHeight(110)
        layout.addWidget(self.list)
        manage = QPushButton(t("bg_manage"))
        manage.clicked.connect(self._manage)
        layout.addWidget(manage)
        self._loaded: list[int] = []
        self._reload(initial=True)

    def _reload(self, initial: bool = False) -> None:
        from app.ui.dialogs.family_context_dialogs import _pattern_icon

        chosen = self._loaded if initial else self.values()
        with session_scope() as s:
            svc = BackgroundService(s)
            catalog = {b.id: b for b in svc.catalog()}
            if initial and self._person_id is not None:
                self._loaded = chosen = svc.person_backgrounds(self._person_id)
        self.list.clear()
        ordered = [b for b in chosen if b in catalog] + [b for b in catalog if b not in chosen]
        for bid in ordered:
            b = catalog[bid]
            item = QListWidgetItem(_pattern_icon(b.pattern, b.color), b.name)
            item.setData(_ROLE, bid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if bid in chosen else Qt.Unchecked)
            self.list.addItem(item)

    def _manage(self) -> None:
        from app.ui.dialogs.family_context_dialogs import BackgroundCatalogDialog

        BackgroundCatalogDialog(self).exec()
        self._reload()

    def values(self) -> list[int]:
        return [self.list.item(i).data(_ROLE) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def save(self, session, person_id: int) -> None:
        if self.values() != self._loaded:
            BackgroundService(session).set_person_backgrounds(person_id, self.values())
