"""Tree Studio: genogram display options (add-genogram-style).

Style (boxes / genogram), gender identity and pets toggles in the Compose
menu, and the index person from the box context menu. All stored in the
current view (``self.state``).
"""

from __future__ import annotations

from PySide6.QtGui import QActionGroup

from app.services.tree_view_service import render_options_for
from app.ui.i18n import t
from app.ui.widgets.family_tree.render_options import RENDER_STYLES


class GenogramOptionsMixin:
    def _build_genogram_menu(self, menu) -> None:  # noqa: ANN001
        self._style_menu = menu.addMenu("")
        group = QActionGroup(self)
        self._style_acts = {}
        for style in RENDER_STYLES:
            act = self._style_menu.addAction("")
            act.setCheckable(True)
            act.setActionGroup(group)
            act.triggered.connect(lambda _c=False, s=style: self.set_style(s))
            self._style_acts[style] = act
        self._act_gender_identity = menu.addAction("")
        self._act_gender_identity.setCheckable(True)
        self._act_gender_identity.toggled.connect(self.set_show_gender_identity)
        self._act_pets = menu.addAction("")
        self._act_pets.setCheckable(True)
        self._act_pets.toggled.connect(self.set_show_pets)

    def _retranslate_genogram(self) -> None:
        self._style_menu.setTitle(t("ft_style"))
        for style, act in self._style_acts.items():
            act.setText(t(f"ft_style_{style}"))
        self._act_gender_identity.setText(t("ft_show_gender_identity"))
        self._act_gender_identity.setToolTip(t("ft_show_gender_identity_tip"))
        self._act_pets.setText(t("ft_show_pets"))
        self._act_pets.setToolTip(t("ft_show_pets_tip"))
        self._sync_genogram_actions()

    def _sync_genogram_actions(self) -> None:
        for style, act in self._style_acts.items():
            act.setChecked(self.state.style == style)
        for act, value in (
            (self._act_gender_identity, self.state.show_gender_identity),
            (self._act_pets, self.state.show_pets),
        ):
            act.blockSignals(True)
            act.setChecked(value)
            act.blockSignals(False)

    def render_options(self):
        return render_options_for(self.state)

    def set_style(self, style: str) -> None:
        if style != self.state.style:
            self.state.style = style
            self._sync_genogram_actions()
            self._changed()

    def set_show_gender_identity(self, on: bool) -> None:
        if bool(on) != self.state.show_gender_identity:
            self.state.show_gender_identity = bool(on)
            self._changed()

    def set_show_pets(self, on: bool) -> None:
        if bool(on) != self.state.show_pets:
            self.state.show_pets = bool(on)
            self._changed()

    def set_index_person(self, pid) -> None:  # noqa: ANN001
        if pid != self.state.index_person_id:
            self.state.index_person_id = pid
            self._changed()

    def add_index_actions(self, menu, pid: int) -> None:  # noqa: ANN001
        if self.state.index_person_id != pid:
            menu.addAction(t("ft_set_index_person"), lambda: self.set_index_person(pid))
        if self.state.index_person_id is not None:
            menu.addAction(t("ft_reset_index_person"), lambda: self.set_index_person(None))
