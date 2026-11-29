"""Face-Local tree tab: genogram display options (add-genogram-style).

Same options as a Tree Studio view, remembered in the app settings because
the tab has no saved views: style, index person, gender identity, pets.
"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel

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


def _settings():
    from app.app_settings import app_qsettings

    return app_qsettings()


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

    def _retranslate_genogram(self) -> None:
        self._style_label.setText(t("ft_style"))
        for i in range(self._style_combo.count()):
            self._style_combo.setItemText(i, t(f"ft_style_{self._style_combo.itemData(i)}"))
        self._gender_identity_check.setText(t("ft_show_gender_identity"))
        self._gender_identity_check.setToolTip(t("ft_show_gender_identity_tip"))
        self._pets_check.setText(t("ft_show_pets"))
        self._pets_check.setToolTip(t("ft_show_pets_tip"))

    def _set_render_opts(self, opts: TreeRenderOptions) -> None:
        self._render_opts = opts
        save_render_options(opts)
        self.refresh()

    def _on_genogram_option_changed(self, *_a) -> None:
        o = self._render_opts
        self._set_render_opts(TreeRenderOptions(
            style=normalize_style(self._style_combo.currentData()),
            index_person_id=o.index_person_id,
            show_gender_identity=self._gender_identity_check.isChecked(),
            show_pets=self._pets_check.isChecked(),
        ))

    def _set_index_person(self, pid: Optional[int]) -> None:
        o = self._render_opts
        self._set_render_opts(TreeRenderOptions(
            o.style, pid, o.show_gender_identity, o.show_pets,
        ))

    def _add_index_actions(self, menu, pid: int) -> None:  # noqa: ANN001
        if self._render_opts.index_person_id != pid:
            menu.addAction(t("ft_set_index_person"), lambda: self._set_index_person(pid))
        if self._render_opts.index_person_id is not None:
            menu.addAction(t("ft_reset_index_person"), lambda: self._set_index_person(None))
