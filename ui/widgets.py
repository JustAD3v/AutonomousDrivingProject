"""Small widgets shared between the panels."""
import os

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIntValidator
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QLineEdit, QPushButton, QFileDialog, QComboBox, QCheckBox
)

# --model_type value -> name shown to the user
MODEL_NAMES = {
    "dqn": "DQN (project's implementation)",
    "sb3_dqn": "DQN (Stable-Baselines3 library)",
    "wocar_dqn": "Robust DQN (WocaR, project's implementation)",
    "ppo": "PPO (project's implementation)",
    "wocar_ppo": "Robust PPO (WocaR, project's implementation)",
    "sb3-ppo": "PPO (Stable-Baselines3 library)",
}

# Model types that support the continuous action space (--continuous).
PPO_MODEL_TYPES = ("ppo", "wocar_ppo")


class PathInput(QWidget):
    def __init__(self, title, mode="open", start="models",
                 file_filter="All Files (*)", text="", placeholder="", parent=None):
        super().__init__(parent)
        self.title = title
        self.mode = mode
        self.start = start
        self.file_filter = file_filter

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(text)
        self.edit.setPlaceholderText(placeholder)
        button = QPushButton("Browse...")
        button.clicked.connect(self.browse)
        layout.addWidget(self.edit)
        layout.addWidget(button)

    def browse(self):
        if self.mode == "dir":
            path = QFileDialog.getExistingDirectory(self, self.title, self.start)
        elif self.mode == "save":
            path, _ = QFileDialog.getSaveFileName(
                self, self.title, self.start, self.file_filter
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, self.title, self.start, self.file_filter
            )
        if path:
            self.edit.setText(path)

    def text(self):
        return self.edit.text().strip()

    def set_text(self, text):
        self.edit.setText(text)


def seed_input():
    edit = QLineEdit()
    edit.setValidator(QIntValidator(0, 999999999))
    edit.setPlaceholderText("Optional")
    return edit


def model_type_combo():
    combo = QComboBox()
    for model_type, name in MODEL_NAMES.items():
        combo.addItem(name, model_type)
        combo.setItemData(
            combo.count() - 1, f"Technical name: {model_type}", Qt.ItemDataRole.ToolTipRole
        )
    return combo


def set_model_type(combo, model_type):
    index = combo.findData(model_type)
    if index >= 0:
        combo.setCurrentIndex(index)


def supports_continuous(model_type):
    """True for the models that can use the continuous action space."""
    return model_type in PPO_MODEL_TYPES


def continuous_checkbox():
    checkbox = QCheckBox("Continuous action space, PPO only (--continuous)")
    checkbox.setToolTip(
        "Use continuous actions instead of discrete ones. Only the PPO models support it.\n"
        "Use the same setting for training and evaluation: a model trained in continuous\n"
        "mode does not load into the discrete actor, and the other way round.\n"
        "A JSON config that sets ppo_continuous also turns it on."
    )
    return checkbox


def config_path_input():
    return PathInput(
        "Select JSON Config", start=os.getcwd(), file_filter="JSON Files (*.json)",
        placeholder="Optional (program defaults)",
    )
