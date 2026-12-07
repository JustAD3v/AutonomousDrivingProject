import os

from PyQt6.QtWidgets import QWidget, QFormLayout, QCheckBox

from ui.widgets import (
    PathInput, seed_input, model_type_combo, set_model_type, config_path_input,
    continuous_checkbox, supports_continuous,
)


class TrainTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)

        self.model_combo = model_type_combo()
        self.continuous_chk = continuous_checkbox()
        self.config_input = config_path_input()

        # The program never picks a location. The file explorer opens in the
        # project folder, when training starts (or earlier with Browse).
        self.save_input = PathInput(
            "Save Model As", mode="save", start=os.getcwd(), placeholder="Save Folder"
        )
        self.seed_input = seed_input()
        self.parallel_chk = QCheckBox("Parallel sample collection (--parallel)")
        self.sweep_chk = QCheckBox("Sweep runs, experimental (--sweep)")
        self.model_dir_input = PathInput(
            "Select Sweep Model Folder", mode="dir", placeholder="./models"
        )

        form.addRow("Model Type:", self.model_combo)
        form.addRow(self.continuous_chk)
        form.addRow("JSON Config (--config):", self.config_input)
        form.addRow("Save Model To (--net_file):", self.save_input)
        form.addRow("Random Seed (--seed):", self.seed_input)
        form.addRow(self.parallel_chk)
        form.addRow(self.sweep_chk)
        form.addRow("Sweep Model Folder (--model_dir):", self.model_dir_input)

        self.sweep_chk.toggled.connect(self.update_enabled)
        self.model_combo.currentIndexChanged.connect(self.update_enabled)
        self.update_enabled()

    def update_enabled(self):
        # A sweep names its own model files and saves them in the folder.
        sweep = self.sweep_chk.isChecked()
        self.save_input.setEnabled(not sweep)
        self.model_dir_input.setEnabled(sweep)
        # Only the PPO models have a continuous action space.
        self.continuous_chk.setEnabled(supports_continuous(self.model_combo.currentData()))

    def apply_config(self, path, model_type):
        self.config_input.set_text(path)
        set_model_type(self.model_combo, model_type)

    def ensure_save_path(self):
        if self.sweep_chk.isChecked() or self.save_input.text():
            return True
        self.save_input.browse()
        return bool(self.save_input.text())

    def clear_save_path(self):
        self.save_input.set_text("")

    def values(self):
        model_type = self.model_combo.currentData()
        return {
            "model_type": model_type,
            # A ticked box is ignored while a model without continuous support is selected.
            "continuous": self.continuous_chk.isChecked() and supports_continuous(model_type),
            "config": self.config_input.text(),
            "net_file": self.save_input.text(),
            "seed": self.seed_input.text().strip(),
            "parallel": self.parallel_chk.isChecked(),
            "sweep": self.sweep_chk.isChecked(),
            "model_dir": self.model_dir_input.text(),
        }
