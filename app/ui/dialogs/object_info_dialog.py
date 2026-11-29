"""Object info dialog — edit a tagged object's name, description, notes and
pet data (add-genogram-style)."""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.db.database import session_scope
from app.db.models import PET_SEXES
from app.services.object_service import ObjectService
from app.ui.i18n import t

log = logging.getLogger(__name__)


class ObjectInfoDialog(QDialog):
    """Edit the editable fields of a :class:`TaggedObject`."""

    def __init__(self, object_id: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._object_id = object_id
        self.setWindowTitle(t("objects_edit"))
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._name = QLineEdit()
        self._name.setPlaceholderText(t("object_example_name"))
        form.addRow(t("object_name"), self._name)

        self._description = QLineEdit()
        self._description.setPlaceholderText(t("object_example_desc"))
        form.addRow(t("object_description"), self._description)
        layout.addLayout(form)

        layout.addWidget(QLabel(t("object_notes")))
        self._notes = QTextEdit()
        self._notes.setFixedHeight(100)
        layout.addWidget(self._notes)

        # Pet section: ticking "Pet" stores pet data for this object.
        self._pet_check = QCheckBox(t("pet_is_pet"))
        self._pet_check.toggled.connect(self._on_pet_toggled)
        layout.addWidget(self._pet_check)
        self._pet_form_host = QWidget()
        pet_form = QFormLayout(self._pet_form_host)
        pet_form.setContentsMargins(16, 0, 0, 0)
        self._species = QLineEdit()
        self._species.setPlaceholderText(t("pet_species_placeholder"))
        pet_form.addRow(t("pet_species"), self._species)
        self._sex = QComboBox()
        self._sex.addItem(t("pet_sex_none"), None)
        for code in PET_SEXES:
            self._sex.addItem(t(f"pet_sex_{code}"), code)
        pet_form.addRow(t("pet_sex"), self._sex)
        self._pet_birth = QLineEdit()
        self._pet_birth.setPlaceholderText(t("ft_date_placeholder"))
        pet_form.addRow(t("pet_birth_date"), self._pet_birth)
        self._pet_death = QLineEdit()
        self._pet_death.setPlaceholderText(t("ft_date_placeholder"))
        pet_form.addRow(t("pet_death_date"), self._pet_death)
        layout.addWidget(self._pet_form_host)
        self._pet_form_host.setVisible(False)
        self._was_pet = False

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load()

    def _load(self) -> None:
        from app.db.models import TaggedObject
        try:
            with session_scope() as session:
                obj = session.get(TaggedObject, self._object_id)
                if obj is None:
                    return
                self._name.setText(obj.name or "")
                self._description.setText(obj.description or "")
                self._notes.setPlainText(obj.notes or "")
                pet = obj.pet
                self._was_pet = pet is not None
                if pet is not None:
                    self._species.setText(pet.species or "")
                    idx = self._sex.findData(pet.sex)
                    self._sex.setCurrentIndex(idx if idx >= 0 else 0)
                    self._pet_birth.setText(pet.birth_date or "")
                    self._pet_death.setText(pet.death_date or "")
                self._pet_check.setChecked(self._was_pet)
        except Exception:
            log.exception("Failed to load object %d", self._object_id)

    def _on_pet_toggled(self, checked: bool) -> None:
        self._pet_form_host.setVisible(bool(checked))

    def _confirm_unmark_pet(self) -> bool:
        answer = QMessageBox.question(
            self, t("pet_unmark_title"), t("pet_unmark_confirm"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def pet_data(self):
        from app.services.pet_service import PetData

        return PetData(
            species=self._species.text(),
            sex=self._sex.currentData(),
            birth_date=self._pet_birth.text(),
            death_date=self._pet_death.text(),
        )

    def accept(self) -> None:
        from app.services.pet_service import PetService

        unmark = self._was_pet and not self._pet_check.isChecked()
        if unmark and not self._confirm_unmark_pet():
            return
        try:
            with session_scope() as session:
                ObjectService(session).update_object(
                    self._object_id,
                    name=self._name.text(),
                    description=self._description.text(),
                    notes=self._notes.toPlainText(),
                )
                pets = PetService(session)
                if self._pet_check.isChecked():
                    pets.set_pet(self._object_id, self.pet_data())
                elif unmark:
                    pets.clear_pet(self._object_id)
        except ValueError as exc:
            QMessageBox.warning(self, t("objects_edit"), str(exc))
            return
        except Exception:
            log.exception("Failed to save object %d", self._object_id)
            return
        super().accept()
