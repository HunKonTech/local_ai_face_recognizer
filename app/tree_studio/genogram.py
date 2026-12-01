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
        self._emotional_menu = menu.addMenu("")
        egroup = QActionGroup(self)
        self._emotional_acts = {}
        for mode in ("off", "all", "filter"):
            act = self._emotional_menu.addAction("")
            act.setCheckable(True)
            act.setActionGroup(egroup)
            act.triggered.connect(lambda _c=False, m=mode: self.choose_emotional_mode(m))
            self._emotional_acts[mode] = act
        self._act_year = menu.addAction("", self.choose_at_year)
        self._act_health = menu.addAction("")
        self._act_health.setCheckable(True)
        self._act_health.toggled.connect(self.set_show_health)
        self._health_style_menu = menu.addMenu("")
        hgroup = QActionGroup(self)
        self._health_style_acts = {}
        for style in ("classic", "quadrants"):
            act = self._health_style_menu.addAction("")
            act.setCheckable(True)
            act.setActionGroup(hgroup)
            act.triggered.connect(lambda _c=False, s=style: self.set_health_style(s))
            self._health_style_acts[style] = act
        self._act_legend = menu.addAction("")
        self._act_legend.setCheckable(True)
        self._act_legend.toggled.connect(self.set_show_legend)
        self._context_acts = {}
        for attr in ("show_birth_events", "show_twins", "show_backgrounds", "show_households"):
            act = menu.addAction("")
            act.setCheckable(True)
            act.toggled.connect(lambda on, a=attr: self.set_context_flag(a, on))
            self._context_acts[attr] = act

    def _retranslate_genogram(self) -> None:
        self._style_menu.setTitle(t("ft_style"))
        for style, act in self._style_acts.items():
            act.setText(t(f"ft_style_{style}"))
        self._act_gender_identity.setText(t("ft_show_gender_identity"))
        self._act_gender_identity.setToolTip(t("ft_show_gender_identity_tip"))
        self._act_pets.setText(t("ft_show_pets"))
        self._act_pets.setToolTip(t("ft_show_pets_tip"))
        self._emotional_menu.setTitle(t("ft_emotional"))
        for mode, act in self._emotional_acts.items():
            act.setText(t(f"ft_emotional_{mode}"))
        self._act_health.setText(t("ft_show_health"))
        self._act_health.setToolTip(t("ft_show_health_tip"))
        self._health_style_menu.setTitle(t("ft_health_style"))
        for style, act in self._health_style_acts.items():
            act.setText(t(f"ft_health_{style}"))
        self._act_legend.setText(t("ft_show_legend"))
        for attr, act in self._context_acts.items():
            act.setText(t(f"ft_{attr}"))
        self._sync_genogram_actions()

    def _sync_genogram_actions(self) -> None:
        for style, act in self._style_acts.items():
            act.setChecked(self.state.style == style)
        for style, act in self._health_style_acts.items():
            act.setChecked(self.state.health_style == style)
        for act, value in (
            (self._act_gender_identity, self.state.show_gender_identity),
            (self._act_pets, self.state.show_pets),
            (self._act_health, self.state.show_health),
            (self._act_legend, self.state.show_legend),
            *((act, getattr(self.state, attr)) for attr, act in self._context_acts.items()),
        ):
            act.blockSignals(True)
            act.setChecked(value)
            act.blockSignals(False)
        for mode, act in self._emotional_acts.items():
            act.setChecked(self.state.emotional_mode == mode)
        year = self.state.at_year
        self._act_year.setText(
            t("ft_at_year") + " " + (str(year) if year else t("ft_at_year_none"))
        )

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

    def set_show_health(self, on: bool) -> None:
        if bool(on) != self.state.show_health:
            self.state.show_health = bool(on)
            self._changed()

    def set_health_style(self, style: str) -> None:
        if style != self.state.health_style:
            self.state.health_style = style
            self._changed()

    def set_context_flag(self, attr: str, on: bool) -> None:
        if bool(on) != getattr(self.state, attr):
            setattr(self.state, attr, bool(on))
            self._changed()

    def set_show_legend(self, on: bool) -> None:
        if bool(on) != self.state.show_legend:
            self.state.show_legend = bool(on)
            self._changed()

    def choose_emotional_mode(self, mode: str) -> None:
        selection = set(self.state.emotional_filter)
        if mode == "filter":
            from app.ui.widgets.family_tree.emotional_filter_dialog import EmotionalFilterDialog

            dlg = EmotionalFilterDialog(selection, parent=self)
            if dlg.exec() != EmotionalFilterDialog.Accepted:
                self._sync_genogram_actions()
                return
            selection = dlg.selection()
        self.set_emotional(mode, selection)

    def set_emotional(self, mode: str, selection=()) -> None:  # noqa: ANN001
        self.state.emotional_mode = mode
        self.state.emotional_filter = set(selection)
        self._changed()

    def choose_at_year(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        year, ok = QInputDialog.getInt(
            self, t("ft_at_year"), t("ft_at_year_prompt"), self.state.at_year or 0, 0, 2200
        )
        if ok:
            self.set_at_year(year or None)

    def set_at_year(self, year) -> None:  # noqa: ANN001
        if year != self.state.at_year:
            self.state.at_year = year
            self._changed()

    def set_index_person(self, pid) -> None:  # noqa: ANN001
        if pid != self.state.index_person_id:
            self.state.index_person_id = pid
            self._changed()

    # --- links (add-genogram-emotional-lines) ---------------------------

    def _on_link_requested(self, source: int, target: int, global_pos) -> None:  # noqa: ANN001
        from app.ui.widgets.family_tree.link_menu import run_link_menu

        if run_link_menu(self, source, target, global_pos):
            self.rebuild(keep_scroll=True)

    def open_person_links(self, pid: int) -> None:
        from app.ui.dialogs.person_links_dialog import edit_person_links

        if edit_person_links(pid, parent=self):
            self.rebuild(keep_scroll=True)

    def add_acquaintance(self, pid: int) -> None:
        from app.ui.dialogs.person_links_dialog import _pick_person

        other = _pick_person(self, pid)
        if other is not None and self._create_acquaintance(pid, other):
            self._changed()

    def add_link_actions(self, menu, pid: int) -> None:  # noqa: ANN001
        menu.addAction(t("pl_menu"), lambda: self.open_person_links(pid))
        menu.addAction(t("ft_add_acquaintance"), lambda: self.add_acquaintance(pid))
        menu.addAction(t("hh_menu"), lambda: self.open_households(pid))

    def open_households(self, pid: int) -> None:
        from app.ui.dialogs.family_context_dialogs import edit_households

        if edit_households(pid, parent=self):
            self.rebuild(keep_scroll=True)

    def add_index_actions(self, menu, pid: int) -> None:  # noqa: ANN001
        if self.state.index_person_id != pid:
            menu.addAction(t("ft_set_index_person"), lambda: self.set_index_person(pid))
        if self.state.index_person_id is not None:
            menu.addAction(t("ft_reset_index_person"), lambda: self.set_index_person(None))
