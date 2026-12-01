"""Face-Local tree tab: genogram display options (add-genogram-style).

Same options as a Tree Studio view, remembered in the app settings because
the tab has no saved views: style, index person, gender identity, pets.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional

from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QSpinBox

from app.ui.i18n import t
from app.ui.widgets.family_tree.render_options import (
    RENDER_STYLES,
    STYLE_BOXES,
    TreeRenderOptions,
    normalize_style,
)

log = logging.getLogger(__name__)

KEY_STYLE = "family_tree/style"
KEY_INDEX = "family_tree/index_person_id"
KEY_GENDER_IDENTITY = "family_tree/show_gender_identity"
KEY_PETS = "family_tree/show_pets"
KEY_EMOTIONAL_MODE = "family_tree/emotional_mode"
KEY_EMOTIONAL_FILTER = "family_tree/emotional_filter"
KEY_AT_YEAR = "family_tree/at_year"
KEY_HEALTH = "family_tree/show_health"
KEY_HEALTH_STYLE = "family_tree/health_style"
KEY_LEGEND = "family_tree/show_legend"
# Family context layers: (key, render-option field, default).
CONTEXT_FLAGS = (
    ("family_tree/show_birth_events", "show_birth_events", False),
    ("family_tree/show_twins", "show_twins", True),
    ("family_tree/show_backgrounds", "show_backgrounds", False),
    ("family_tree/show_households", "show_households", False),
)


def _settings():
    from app.app_settings import app_qsettings

    return app_qsettings()


def _mode(value) -> str:  # noqa: ANN001
    return value if value in ("off", "all", "filter") else "off"


def _int_or_none(value) -> Optional[int]:  # noqa: ANN001
    try:
        return int(value) if value not in (None, "", "None") else None
    except (TypeError, ValueError):
        return None


def load_render_options() -> TreeRenderOptions:
    try:
        s = _settings()
        raw_index = s.value(KEY_INDEX, None)
        index = int(raw_index) if raw_index not in (None, "", "None") else None
        return TreeRenderOptions(
            style=normalize_style(s.value(KEY_STYLE, STYLE_BOXES)),
            index_person_id=index,
            show_gender_identity=bool(s.value(KEY_GENDER_IDENTITY, False, type=bool)),
            show_pets=bool(s.value(KEY_PETS, False, type=bool)),
            emotional_mode=_mode(s.value(KEY_EMOTIONAL_MODE, "off")),
            emotional_filter=frozenset(
                x for x in str(s.value(KEY_EMOTIONAL_FILTER, "") or "").split(",") if x
            ),
            at_year=_int_or_none(s.value(KEY_AT_YEAR, None)),
            show_health=bool(s.value(KEY_HEALTH, False, type=bool)),
            health_style=(
                "quadrants" if s.value(KEY_HEALTH_STYLE, "classic") == "quadrants" else "classic"
            ),
            show_legend=bool(s.value(KEY_LEGEND, False, type=bool)),
            **{f: bool(s.value(k, d, type=bool)) for k, f, d in CONTEXT_FLAGS},
        )
    except Exception:  # noqa: BLE001
        log.exception("Could not read genogram settings")
        return TreeRenderOptions()


def save_render_options(opts: TreeRenderOptions) -> None:
    try:
        s = _settings()
        s.setValue(KEY_STYLE, opts.style)
        s.setValue(KEY_INDEX, "" if opts.index_person_id is None else int(opts.index_person_id))
        s.setValue(KEY_GENDER_IDENTITY, bool(opts.show_gender_identity))
        s.setValue(KEY_PETS, bool(opts.show_pets))
        s.setValue(KEY_EMOTIONAL_MODE, opts.emotional_mode)
        s.setValue(KEY_EMOTIONAL_FILTER, ",".join(sorted(opts.emotional_filter)))
        s.setValue(KEY_AT_YEAR, "" if opts.at_year is None else int(opts.at_year))
        s.setValue(KEY_HEALTH, bool(opts.show_health))
        s.setValue(KEY_HEALTH_STYLE, opts.health_style)
        s.setValue(KEY_LEGEND, bool(opts.show_legend))
        for key, attr, _default in CONTEXT_FLAGS:
            s.setValue(key, bool(getattr(opts, attr)))
    except Exception:  # noqa: BLE001
        log.exception("Could not store genogram settings")


class GenogramControlsMixin:
    """Style combo + gender identity / pets checkboxes for the toolbar row."""

    def _build_genogram_controls(self, controls) -> None:  # noqa: ANN001
        self._render_opts = load_render_options()
        self._style_label = QLabel()
        controls.addWidget(self._style_label)
        self._style_combo = QComboBox()
        for style in RENDER_STYLES:
            self._style_combo.addItem("", style)
        self._style_combo.setCurrentIndex(self._style_combo.findData(self._render_opts.style))
        self._style_combo.currentIndexChanged.connect(self._on_genogram_option_changed)
        controls.addWidget(self._style_combo)
        self._gender_identity_check = QCheckBox()
        self._gender_identity_check.setChecked(self._render_opts.show_gender_identity)
        self._gender_identity_check.toggled.connect(self._on_genogram_option_changed)
        controls.addWidget(self._gender_identity_check)
        self._pets_check = QCheckBox()
        self._pets_check.setChecked(self._render_opts.show_pets)
        self._pets_check.toggled.connect(self._on_genogram_option_changed)
        controls.addWidget(self._pets_check)
        self._emotional_label = QLabel()
        controls.addWidget(self._emotional_label)
        self._emotional_combo = QComboBox()
        for mode in ("off", "all", "filter"):
            self._emotional_combo.addItem("", mode)
        self._emotional_combo.setCurrentIndex(
            self._emotional_combo.findData(self._render_opts.emotional_mode)
        )
        self._emotional_combo.activated.connect(self._on_emotional_mode)
        controls.addWidget(self._emotional_combo)
        self._year_label = QLabel()
        controls.addWidget(self._year_label)
        self._year_spin = QSpinBox()
        self._year_spin.setRange(0, 2200)
        self._year_spin.setValue(self._render_opts.at_year or 0)
        self._year_spin.editingFinished.connect(self._on_year_changed)
        controls.addWidget(self._year_spin)
        self._health_check = QCheckBox()
        self._health_check.setChecked(self._render_opts.show_health)
        self._health_check.toggled.connect(self._on_health_changed)
        controls.addWidget(self._health_check)
        self._health_style_combo = QComboBox()
        for style in ("classic", "quadrants"):
            self._health_style_combo.addItem("", style)
        self._health_style_combo.setCurrentIndex(
            self._health_style_combo.findData(self._render_opts.health_style)
        )
        self._health_style_combo.currentIndexChanged.connect(self._on_health_changed)
        controls.addWidget(self._health_style_combo)
        self._legend_check = QCheckBox()
        self._legend_check.setChecked(self._render_opts.show_legend)
        self._legend_check.toggled.connect(self._on_health_changed)
        controls.addWidget(self._legend_check)
        self._context_checks = {}
        for _key, attr, _default in CONTEXT_FLAGS:
            box = QCheckBox()
            box.setChecked(bool(getattr(self._render_opts, attr)))
            box.toggled.connect(lambda on, a=attr: self._set_render_opts(
                replace(self._render_opts, **{a: bool(on)})))
            controls.addWidget(box)
            self._context_checks[attr] = box

    def _retranslate_genogram(self) -> None:
        self._style_label.setText(t("ft_style"))
        for i in range(self._style_combo.count()):
            self._style_combo.setItemText(i, t(f"ft_style_{self._style_combo.itemData(i)}"))
        self._gender_identity_check.setText(t("ft_show_gender_identity"))
        self._gender_identity_check.setToolTip(t("ft_show_gender_identity_tip"))
        self._pets_check.setText(t("ft_show_pets"))
        self._pets_check.setToolTip(t("ft_show_pets_tip"))
        self._emotional_label.setText(t("ft_emotional"))
        for i in range(self._emotional_combo.count()):
            self._emotional_combo.setItemText(
                i, t(f"ft_emotional_{self._emotional_combo.itemData(i)}")
            )
        self._year_label.setText(t("ft_at_year"))
        self._year_spin.setSpecialValueText(t("ft_at_year_none"))
        self._year_spin.setToolTip(t("ft_at_year_tip"))
        self._health_check.setText(t("ft_show_health"))
        self._health_check.setToolTip(t("ft_show_health_tip"))
        for i in range(self._health_style_combo.count()):
            self._health_style_combo.setItemText(
                i, t(f"ft_health_{self._health_style_combo.itemData(i)}")
            )
        self._health_style_combo.setToolTip(t("ft_health_style"))
        self._legend_check.setText(t("ft_show_legend"))
        self._legend_check.setToolTip(t("ft_show_legend_tip"))
        for attr, box in self._context_checks.items():
            box.setText(t(f"ft_{attr}"))
            tip = t(f"ft_{attr}_tip")
            box.setToolTip("" if tip == f"ft_{attr}_tip" else tip)

    def _set_render_opts(self, opts: TreeRenderOptions) -> None:
        self._render_opts = opts
        save_render_options(opts)
        self.refresh()

    def _on_genogram_option_changed(self, *_a) -> None:
        self._set_render_opts(replace(
            self._render_opts,
            style=normalize_style(self._style_combo.currentData()),
            show_gender_identity=self._gender_identity_check.isChecked(),
            show_pets=self._pets_check.isChecked(),
        ))

    def _on_emotional_mode(self, *_a) -> None:
        mode = self._emotional_combo.currentData()
        selection = self._render_opts.emotional_filter
        if mode == "filter":
            from app.ui.widgets.family_tree.emotional_filter_dialog import EmotionalFilterDialog

            dlg = EmotionalFilterDialog(selection, parent=self)
            if dlg.exec() != EmotionalFilterDialog.Accepted:
                self._emotional_combo.setCurrentIndex(
                    self._emotional_combo.findData(self._render_opts.emotional_mode)
                )
                return
            selection = frozenset(dlg.selection())
        self._set_render_opts(replace(
            self._render_opts, emotional_mode=mode, emotional_filter=frozenset(selection)
        ))

    def _on_health_changed(self, *_a) -> None:
        self._set_render_opts(replace(
            self._render_opts,
            show_health=self._health_check.isChecked(),
            health_style=self._health_style_combo.currentData() or "classic",
            show_legend=self._legend_check.isChecked(),
        ))

    def _on_year_changed(self) -> None:
        year = self._year_spin.value() or None
        if year != self._render_opts.at_year:
            self._set_render_opts(replace(self._render_opts, at_year=year))

    def _set_index_person(self, pid: Optional[int]) -> None:
        self._set_render_opts(replace(self._render_opts, index_person_id=pid))

    # --- links (add-genogram-emotional-lines) ---------------------------

    def _on_link_requested(self, source: int, target: int, global_pos) -> None:  # noqa: ANN001
        from app.ui.widgets.family_tree.link_menu import run_link_menu

        if run_link_menu(self, source, target, global_pos):
            self._on_relationships_changed()

    def _open_person_links(self, pid: int) -> None:
        from app.ui.dialogs.person_links_dialog import edit_person_links

        if edit_person_links(pid, parent=self):
            self._on_relationships_changed()

    def _add_acquaintance(self, pid: int) -> None:
        from PySide6.QtWidgets import QDialog

        from app.ui.dialogs.person_links_dialog import AcquaintanceDialog, _pick_person

        other = _pick_person(self, pid)
        if other is not None and AcquaintanceDialog(pid, other, parent=self).exec() == QDialog.Accepted:
            self._on_relationships_changed()

    def _add_link_actions(self, menu, pid: int) -> None:  # noqa: ANN001
        menu.addAction(t("pl_menu"), lambda: self._open_person_links(pid))
        menu.addAction(t("ft_add_acquaintance"), lambda: self._add_acquaintance(pid))
        menu.addAction(t("hh_menu"), lambda: self._open_households(pid))

    def _open_households(self, pid: int) -> None:
        from app.ui.dialogs.family_context_dialogs import edit_households

        if edit_households(pid, parent=self):
            self._on_relationships_changed()

    def _add_index_actions(self, menu, pid: int) -> None:  # noqa: ANN001
        if self._render_opts.index_person_id != pid:
            menu.addAction(t("ft_set_index_person"), lambda: self._set_index_person(pid))
        if self._render_opts.index_person_id is not None:
            menu.addAction(t("ft_reset_index_person"), lambda: self._set_index_person(None))
