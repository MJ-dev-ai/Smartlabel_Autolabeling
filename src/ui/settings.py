"""설정 창에서 편집한 클래스·파라미터·단축키를 검증합니다."""

from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QListWidgetItem

from src.core.logger import logger
from src.ui.settings_ui import SettingsUI


class SettingsWindow(SettingsUI):
    def __init__(self, parent, parameters, *, item=None):
        super().__init__(parent)
        self.shortcuts = parent.shortcuts
        self.paths = parent.path_settings.copy()
        for key, path in self.paths.items():
            self.path_edits[key].setText(str(path))
        for name in parent.class_names:
            self.add_class(name)
        for key, source in (("model_size", parent.model_cmb), ("imgsz", parent.image_size_cmb)):
            for i in range(source.count()):
                self.choices[key].addItem(source.itemText(i), source.itemData(i))
        self.choices["model_size"].setEnabled(not parent.model_selection_locked)
        for key, value in (parameters | {"theme": parent.theme_mode}).items():
            if key in self.choices:
                combo = self.choices[key]
                combo.setCurrentIndex(combo.findData(value))
                continue
            self.fields[key].setValue(value * 100 if key in ("initial_ratio", "validation_ratio") else value)
        self.load_shortcuts()
        self.connect_ui()
        self.shortcut_list.setCurrentRow(0)
        self.select_parameter("라벨링" if item == "class" else "일반")

    def connect_ui(self) -> None:
        for key, button in self.path_buttons.items():
            button.clicked.connect(partial(self.choose_path, key))
        for categories, pages in ((self.parameter_list, self.parameter_pages),
                                  (self.shortcut_list, self.shortcut_pages)):
            categories.currentItemChanged.connect(partial(self.show_category, pages))
        self.add_class_btn.clicked.connect(self._edit_new_class)
        self.apply_btn.clicked.connect(self.accept)
        self.cancel_btn.clicked.connect(self.reject)

    def show_category(self, pages, item, previous):
        if item is not None and item.data(Qt.UserRole) is not None:
            pages.setCurrentIndex(item.data(Qt.UserRole))

    def select_parameter(self, title):
        item, = self.parameter_list.findItems(title, Qt.MatchExactly)
        self.parameter_list.setCurrentItem(item)

    def load_shortcuts(self) -> None:
        """등록된 액션을 범주별로 배치하고 각 입력칸에 현재 키를 표시합니다."""
        actions = self.shortcuts.actions
        page_keys = {"previous_image": "previous_page", "next_image": "next_page"}
        for key, action in actions.items():
            if key in page_keys.values():
                continue
            if key.startswith(("class_digit_", "drawing_class_")):
                group = "클래스"
            elif key.startswith(("increase_", "decrease_")) or key in ("extend_height", "delete_selected_labels", "delete_all_labels", "undo", "redo", "mark_normal"):
                group = "라벨 편집"
            elif key in ("zoom_in", "zoom_out", "fit_image"):
                group = "화면"
            elif key in ("save", "save_as", "rescan", "focus_search"):
                group = "파일"
            else:
                group = "탐색"
            keys = (key, page_keys[key]) if key in page_keys else (key,)
            slots_by_action = []
            for action_id in keys:
                slots = max(len(self.shortcuts.default_keys[action_id]), len(actions[action_id].shortcuts()),
                            1 if len(keys) == 2 else 2)
                tooltip = ("작업 영역" if action_id == key else "창 전체") if len(keys) == 2 else ""
                slots_by_action.append((action_id, slots, tooltip))
            self.add_shortcut_row(self.shortcut_forms[group], action.text(), slots_by_action)
            for action_id in keys:
                for field, sequence in zip(self.key_edits[action_id], actions[action_id].shortcuts()):
                    field.setKeySequence(sequence)

    def choose_path(self, key):
        field = self.path_edits[key]
        if key == "prompt_weights":
            selected, _ = QFileDialog.getOpenFileName(self, field.accessibleName(), field.text(), "*.pth *.pt")
        else:
            selected = QFileDialog.getExistingDirectory(self, field.accessibleName(), field.text())
        if selected:
            self.paths[key] = Path(selected)
            field.setText(selected)

    def add_class(self, name):
        item = QListWidgetItem(name)
        item.setFlags((item.flags() | Qt.ItemIsEditable) & ~Qt.ItemIsDropEnabled)
        self.class_list.addItem(item)
        return item

    def _edit_new_class(self):
        item = self.add_class("")
        self.class_list.setCurrentItem(item)
        self.class_list.editItem(item)

    def accept(self):
        self.class_names = [self.class_list.item(row).text().strip() for row in range(self.class_list.count())]
        if not all(self.class_names) or len(set(self.class_names)) != len(self.class_names):
            self.tabs.setCurrentIndex(0)
            self.select_parameter("라벨링")
            self.error_lbl.setText("클래스 이름을 비어 있지 않은 고유한 이름으로 입력하세요.")
            return
        bindings = {key: [edit.keySequence() for edit in edits if not edit.keySequence().isEmpty()]
                    for key, edits in self.key_edits.items()}
        if not self.class_names:
            self.error_lbl.setText("클래스를 하나 이상 지정하세요.")
            return
        try:
            self.shortcuts.validate_bindings(bindings)
        except ValueError as exc:
            self.tabs.setCurrentIndex(1)
            self.error_lbl.setText(str(exc))
            return
        self.parameters = {key: field.value() / 100 if key in ("initial_ratio", "validation_ratio") else field.value()
                           for key, field in self.fields.items()}
        self.parameters.update({key: combo.currentData() for key, combo in self.choices.items()})
        if self.paths["logs"] != logger.log_dir.parent:
            try:
                logger.set_directory(self.paths["logs"])
            except OSError as exc:
                self.select_parameter("경로")
                self.tabs.setCurrentIndex(0)
                self.error_lbl.setText(f"로그 폴더를 열 수 없습니다. {exc}")
                return
        self.shortcuts.apply_bindings(bindings)
        super().accept()
