"""Choose which emotional line groups / types a view shows (both apps)."""

from __future__ import annotations

from typing import Iterable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.db.genogram_models import EMOTIONAL_GROUPS, EMOTIONAL_TYPES
from app.ui.i18n import t


class EmotionalFilterDialog(QDialog):
    """Tree of groups with their types; a checked group selects all its types."""

    def __init__(self, selection: Iterable[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("ft_emotional_filter_title"))
        self.setMinimumSize(360, 460)
        chosen = set(selection)
        layout = QVBoxLayout(self)
        self._tree = QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._groups: dict[str, QTreeWidgetItem] = {}
        for group in EMOTIONAL_GROUPS:
            gi = QTreeWidgetItem([t(f"eg_{group}")])
            gi.setData(0, Qt.UserRole, group)
            gi.setFlags(gi.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            for code, (g, directed) in EMOTIONAL_TYPES.items():
                if g != group:
                    continue
                label = t(f"et_{code}") + (" →" if directed else "")
                ci = QTreeWidgetItem([label])
                ci.setData(0, Qt.UserRole, code)
                ci.setFlags(ci.flags() | Qt.ItemIsUserCheckable)
                on = group in chosen or code in chosen
                ci.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
                gi.addChild(ci)
            self._tree.addTopLevelItem(gi)
            self._groups[group] = gi
        self._tree.expandAll()
        layout.addWidget(self._tree)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def selection(self) -> set[str]:
        """Fully checked groups by name, otherwise the checked type codes."""
        out: set[str] = set()
        for group, gi in self._groups.items():
            if gi.checkState(0) == Qt.Checked:
                out.add(group)
                continue
            for i in range(gi.childCount()):
                ci = gi.child(i)
                if ci.checkState(0) == Qt.Checked:
                    out.add(ci.data(0, Qt.UserRole))
        return out
