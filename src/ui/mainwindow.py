"""라벨링 앱의 위젯과 동작을 연결하는 메인 창."""

import logging
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml
from PySide6.QtCore import QSettings, QSignalBlocker, QTimer
from PySide6.QtGui import QAction, QKeySequence, QStandardItem
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QLabel,
    QMessageBox, QProgressDialog, QVBoxLayout, QWidget,
)

from config import config
from src.core.dataset import Label, save_labels
from src.core.logger import get_logger
from src.core.ui_worker import FolderWorker
from src.ui.main_ui import MainUI


class MainWindow(MainUI):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.image_paths: list[Path] = []
        self.label_paths: dict[Path, Path] = {}
        self.labels: dict[Path, list[Label]] = {}
        self.current_image_index = -1
        self.modified_images: set[Path] = set()
        self.saved_labels = {}
        self.label_versions = {}
        self.undo_history = {}
        self.redo_history = {}
        self.visible_rows = []
        self.totals = Counter()
        self.project_path = None
        self.logger = get_logger()
        self.settings = QSettings(str(config.OUTPUT / "settings.ini"), QSettings.IniFormat)

        self.file_filter_cmb.addItem("정상 (빈 TXT)")
        self.connect_ui()
        self.filter_files()
        if self.settings.value("restore", False, type=bool):
            QTimer.singleShot(0, self.restore_session)

    def connect_ui(self) -> None:
        self.class_cmb.currentIndexChanged.connect(self.image_canvas.set_current_class)
        self.model_cmb.currentIndexChanged.connect(lambda _: self.model_path_le.setText(self.model_cmb.currentData() or ""))
        self.open_project_btn.clicked.connect(self.on_open_project_btn)
        self.open_image_folder_btn.clicked.connect(self.on_open_image_folder_btn)
        self.open_label_folder_btn.clicked.connect(self.on_open_label_folder_btn)
        self.prev_image_btn.clicked.connect(lambda: self.move_image(-1))
        self.next_image_btn.clicked.connect(lambda: self.move_image(1))
        self.image_canvas.label_add_requested.connect(self.update_label)
        self.image_canvas.label_delete_requested.connect(self.update_label)
        self.image_canvas.label_updated.connect(self.update_label)
        self.image_canvas.label_class_changed.connect(self.update_label)
        self.save_labels_btn.clicked.connect(self.save_changes)
        self.open_settings_btn.clicked.connect(self.show_settings)
        self.rescan_files_btn.clicked.connect(self.rescan_files)
        self.files_tv.clicked.connect(lambda index: self.show_image(index.row()))
        self.files_tv.activated.connect(lambda index: self.show_image(index.row()))
        self.file_search_le.textChanged.connect(self.filter_files)
        self.file_filter_cmb.currentIndexChanged.connect(self.filter_files)

        self.save_labels_btn.setShortcut("Ctrl+S")
        self.prev_image_btn.setShortcut("PgUp")
        self.next_image_btn.setShortcut("PgDown")
        self.rescan_files_btn.setShortcut("F5")
        self.save_labels_btn.setToolTip("변경한 모든 라벨 저장 (Ctrl+S)")
        self.prev_image_btn.setToolTip("이전 이미지 (Page Up)")
        self.next_image_btn.setToolTip("다음 이미지 (Page Down)")
        self.add_shortcut("실행 취소", "Ctrl+Z", lambda: self.restore_edit(self.undo_history, self.redo_history))
        self.add_shortcut("다시 실행", "Ctrl+Y", lambda: self.restore_edit(self.redo_history, self.undo_history))
        self.add_shortcut("정상으로 표시", "Ctrl+Return", self.mark_normal)
        self.add_shortcut("파일명 검색", "Ctrl+F", self.file_search_le.setFocus)
        self.add_shortcut("화면 맞춤", "Ctrl+0", self.image_canvas.fit_image)

    def add_shortcut(self, name, key, callback):
        action = QAction(name, self)
        action.setShortcut(QKeySequence(key))
        action.triggered.connect(callback)
        self.addAction(action)

    def log(self, level: str, msg: str, timestamp: str | None = None) -> None:
        level = level.upper()
        if level in ("WARNING", "ERROR"):
            self.work_state_lbl.setText(level)
        elif self.work_state_lbl.text() in ("WARNING", "ERROR"):
            self.work_state_lbl.setText("IDLE")
        timestamp = timestamp or datetime.now().strftime("%H:%M:%S")
        self.logger.log(logging.getLevelNamesMapping().get(level, logging.INFO), msg, stacklevel=2)
        self.log_message_lbl.setText(f"{timestamp} [{level}] {' '.join(msg.splitlines())}")
        self.log_message_lbl.setToolTip(msg)

    def update_label(self, labels: list[Label]):
        if self.current_image_index < 0:
            return
        img = self.image_paths[self.current_image_index]
        if self.labels.get(img) == labels:
            return
        history = self.undo_history.setdefault(img, [])
        history.append(self.labels.get(img))
        del history[:-100]
        self.redo_history.pop(img, None)
        self.apply_edit(img, labels)

    def apply_edit(self, img, labels):
        # None은 미라벨, 빈 리스트는 정상으로 확인한 이미지입니다.
        before = Counter(cls for _, cls, _ in self.labels.get(img, []))
        if labels is None and img not in self.label_paths:
            self.labels.pop(img, None)
        else:
            self.labels[img] = labels or []

        if self.labels.get(img) == self.saved_labels.get(img):
            self.modified_images.discard(img)
        else:
            self.modified_images.add(img)

        row = self.current_image_index
        counts = self.update_file_row(row)
        self.update_visibility(row, before, counts)
        self.update_totals()
        self.update_navigation()

    def update_visibility(self, row, before, counts):
        visible = not self.files_tv.isRowHidden(row)
        match = self.matches_filter(self.image_paths[row])
        if visible:
            self.totals.subtract(before)
        if match:
            self.totals.update(counts)
        if visible != match:
            self.files_tv.setRowHidden(row, not match)
            if match:
                self.visible_rows.insert(bisect_left(self.visible_rows, row), row)
            else:
                self.visible_rows.remove(row)

    def restore_edit(self, source, target):
        if self.current_image_index < 0:
            return
        img = self.image_paths[self.current_image_index]
        if not source.get(img):
            return
        labels = source[img][-1]
        try:
            self.image_canvas.display_image(img, labels or [])
        except (OSError, RuntimeError, ValueError) as exc:
            self.log("ERROR", str(exc))
            return
        target.setdefault(img, []).append(self.labels.get(img))
        self.apply_edit(img, source[img].pop())

    def mark_normal(self):
        if self.current_image_index < 0:
            return
        img = self.image_paths[self.current_image_index]
        if self.labels.get(img):
            self.log("WARNING", "라벨이 있는 이미지는 정상으로 표시할 수 없습니다.")
            return
        self.update_label([])
        self.log("INFO", f"{img.name} 정상 표시 · 저장하면 빈 TXT가 생성됩니다.")

    def save_changes(self) -> bool:
        if not self.modified_images:
            return True
        saved = 0
        stems = Counter(img.stem.casefold() for img in self.image_paths)
        errors = []
        for row, img in enumerate(self.image_paths):
            if img not in self.modified_images:
                continue
            path = Path(self.label_path_le.text()) / img.with_suffix(".txt").name
            try:
                if stems[img.stem.casefold()] > 1:
                    raise ValueError("같은 이름의 이미지가 여러 장이라 TXT를 구분할 수 없습니다.")
                version = path.stat().st_mtime_ns if path.exists() else None
                if version != self.label_versions.get(img):
                    raise ValueError("라벨 파일이 외부에서 변경되었습니다.")
                save_labels(img, path, self.labels[img])
                self.label_versions[img] = path.stat().st_mtime_ns
            except (OSError, ValueError) as exc:
                errors.append(f"{img.name} · {exc}")
                continue
            self.label_paths[img] = path
            self.saved_labels[img] = self.labels[img]
            self.modified_images.remove(img)
            self.update_file_row(row)
            saved += 1

        self.update_navigation()
        if errors:
            self.log("ERROR", f"{saved}장 저장, {len(errors)}장 실패 · " + "\n".join(errors))
            return False
        self.log("INFO", f"라벨 {saved}장 저장 완료")
        return True

    def confirm_changes(self) -> bool:
        if not self.modified_images:
            return True
        answer = QMessageBox.question(
            self, "미저장 라벨", f"변경한 이미지 {len(self.modified_images)}장의 라벨을 저장할까요?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save,
        )
        return answer == QMessageBox.Discard or (answer == QMessageBox.Save and self.save_changes())

    def show_image(self, idx: int):
        if not 0 <= idx < len(self.image_paths):
            return
        img = self.image_paths[idx]
        try:
            self.image_canvas.display_image(img, self.labels.get(img, []))
        except (OSError, RuntimeError, ValueError) as exc:
            self.log("ERROR", str(exc))
            self.update_navigation()
            return
        self.current_image_index = idx
        self.update_navigation()

    def move_image(self, step: int):
        idx = self.current_image_index
        if step > 0:
            pos = bisect_right(self.visible_rows, idx)
        else:
            pos = bisect_left(self.visible_rows, idx) - 1
        if 0 <= pos < len(self.visible_rows):
            self.show_image(self.visible_rows[pos])

    def update_navigation(self):
        idx = self.current_image_index
        count = len(self.image_paths)
        self.image_position_lbl.setText(f"{idx + 1} / {count}")
        self.prev_image_btn.setEnabled(bool(self.visible_rows) and idx > self.visible_rows[0])
        self.next_image_btn.setEnabled(bool(self.visible_rows) and idx < self.visible_rows[-1])
        self.save_labels_btn.setEnabled(bool(self.modified_images))
        self.rescan_files_btn.setEnabled(bool(self.image_path_le.text()))
        self.open_label_folder_btn.setEnabled(bool(count))
        self.explorer_label_folder_btn.setEnabled(bool(count))
        summary = f"이미지 {count}장" if count else "이미지 없음"
        self.image_summary_lbl.setText(f"{summary}    ·    미저장 {len(self.modified_images)}장")
        if idx >= 0 and not self.files_tv.isRowHidden(idx):
            self.files_tv.selectRow(idx)
            self.files_tv.scrollTo(self.files_model.index(idx, 0))
        else:
            self.files_tv.clearSelection()

    def update_file_row(self, row):
        img = self.image_paths[row]
        labels = self.labels.get(img, [])
        counts = Counter(cls for _, cls, _ in labels)
        name = self.files_model.item(row, 0)
        name.setText(("* " if img in self.modified_images else "") + img.name)
        state = f"라벨 {len(labels)}개" if labels else ("정상" if img in self.labels else "미라벨")
        name.setToolTip(f"{img}\n{state}")
        self.files_model.item(row, 1).setText(str(len(labels)))
        for cls in range(self.class_cmb.count()):
            self.files_model.item(row, cls + 2).setText(str(counts[cls]))
        return counts

    def update_file_explorer(self):
        self.files_model.setRowCount(0)
        columns = self.files_model.columnCount()
        for row in range(len(self.image_paths)):
            self.files_model.appendRow([QStandardItem() for _ in range(columns)])
            self.update_file_row(row)

        total_row = [QStandardItem("합계")] + [QStandardItem() for _ in range(columns - 1)]
        for item in total_row:
            item.setSelectable(False)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.files_model.appendRow(total_row)
        self.filter_files()

    def filter_files(self):
        # 행 번호는 원본 이미지 인덱스와 일치하도록 유지합니다.
        self.file_query = self.file_search_le.text().strip().casefold()
        self.filter_mode = self.file_filter_cmb.currentIndex()
        self.visible_rows = []
        self.totals.clear()
        for row, img in enumerate(self.image_paths):
            match = self.matches_filter(img)
            self.files_tv.setRowHidden(row, not match)
            if match:
                self.visible_rows.append(row)
                self.totals.update(cls for _, cls, _ in self.labels.get(img, []))
        self.update_totals()
        self.update_navigation()

    def matches_filter(self, img):
        if self.file_query not in img.name.casefold():
            return False
        labels = self.labels.get(img, [])
        if self.filter_mode == 1:
            return bool(labels)
        if self.filter_mode == 2:
            return img not in self.labels
        if self.filter_mode == 3:
            return img in self.labels and not labels
        if self.filter_mode >= 4:
            return any(cls == self.filter_mode - 4 for _, cls, _ in labels)
        return True

    def update_totals(self):
        row = len(self.image_paths)
        total = self.totals.total()
        if self.files_model.rowCount() > row:
            self.files_model.item(row, 1).setText(str(total))
            for cls in range(self.class_cmb.count()):
                self.files_model.item(row, cls + 2).setText(str(self.totals[cls]))
        self.file_totals_lbl.setText(f"표시 {len(self.visible_rows)} / {row}장    표시 라벨 {total}개")

    def on_open_project_btn(self) -> None:
        project_yml, _ = QFileDialog.getOpenFileName(
            self, "프로젝트 열기", str(config.PROJECTS), "YAML Files (*.yml *.yaml)"
        )
        if project_yml:
            self.load_project(Path(project_yml))

    def load_project(self, path: Path):
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                project = yaml.safe_load(f) or {}
            project_name = project.get("project", "")
            num_classes = project.get("num_classes", 0)
            classes = project.get("classes", {})
            if not isinstance(project_name, str) or not project_name.strip() or not classes:
                raise ValueError("프로젝트 이름과 클래스를 확인하세요.")
            if type(num_classes) is not int or num_classes <= 0:
                raise ValueError("클래스 개수를 확인하세요.")
            class_names = [classes[i] for i in range(num_classes)]
            if not all(isinstance(name, str) and name.strip() for name in class_names):
                raise ValueError("클래스 이름을 확인하세요.")
        except (OSError, yaml.YAMLError, AttributeError, ValueError, KeyError, IndexError, TypeError) as exc:
            self.log("ERROR", f"프로젝트 로드 실패 · {exc}")
            return

        self.project_path = path
        self.model_path_le.clear()
        self.project_name_lbl.setText(project_name)
        self.project_name_lbl.setToolTip(str(path))
        self.class_cmb.clear()
        for class_id, name in enumerate(class_names):
            self.class_cmb.addItem(f"{class_id}: {name}")

        current_filter = self.file_filter_cmb.currentText()
        with QSignalBlocker(self.file_filter_cmb):
            self.file_filter_cmb.clear()
            self.file_filter_cmb.addItems(["전체 이미지", "라벨 있음", "라벨 없음", "정상 (빈 TXT)", *class_names])
            self.file_filter_cmb.setCurrentText(current_filter)
        self.files_model.setColumnCount(2 + num_classes)
        self.files_model.setHorizontalHeaderLabels(["이미지명", "합계", *class_names])
        self.update_file_explorer()
        self.image_canvas.set_classes(class_names)
        self.class_cmb.setCurrentIndex(0)
        self.class_info_lbl.setText(f"총 {num_classes}개 · {', '.join(class_names)}")

        params = project.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        self.training_params = params.get("training") or {}
        self.retraining_params = params.get("retraining") or {}
        self.auto_labeling_params = params.get("auto_labeling") or {}
        self.tiling_params = params.get("tiling") or {}

        self.model_cmb.clear()
        models = self.training_params.get("model") if isinstance(self.training_params, dict) else None
        if isinstance(models, dict):
            for name, weight in models.items():
                self.model_cmb.addItem(str(name), str(weight or ""))

        for key, spin in (("confidence", self.confidence_dsb), ("iou", self.iou_dsb)):
            value = self.auto_labeling_params.get(key) if isinstance(self.auto_labeling_params, dict) else None
            spin.setValue(max(0.0, min(1.0, value)) if type(value) in (int, float) else spin.minimum())
        self.log("INFO", "프로젝트 로드 완료")

    def on_open_image_folder_btn(self):
        folder = QFileDialog.getExistingDirectory(
            self, "이미지 폴더 선택", self.image_path_le.text() or str(config.ROOT)
        )
        if folder:
            self.load_folder(Path(folder), Path(folder))

    def on_open_label_folder_btn(self):
        if not self.image_paths:
            return
        folder = QFileDialog.getExistingDirectory(self, "라벨 폴더 선택", self.label_path_le.text())
        if folder:
            self.load_folder(Path(self.image_path_le.text()), Path(folder), labels_only=True)

    def rescan_files(self):
        if self.image_path_le.text():
            self.load_folder(Path(self.image_path_le.text()), Path(self.label_path_le.text()))

    def load_folder(self, image_dir, label_dir, labels_only=False, selected=None):
        if not self.confirm_changes():
            return
        if selected is None and self.current_image_index >= 0:
            selected = self.image_paths[self.current_image_index]

        worker = FolderWorker(image_dir, label_dir, self.image_paths if labels_only else None)
        progress = QProgressDialog("이미지 및 라벨 읽는 중…", "취소", 0, 100, self)
        progress.setWindowTitle("파일 탐색기")
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        worker.progress.connect(progress.setValue)
        worker.finished.connect(progress.accept)
        progress.rejected.connect(progress.cancel)
        progress.canceled.connect(worker.requestInterruption)
        self.work_state_lbl.setText("LOADING")
        worker.start()
        accepted = progress.exec()
        canceled = not accepted or progress.wasCanceled()
        if canceled:
            worker.requestInterruption()
        worker.wait()
        progress.deleteLater()
        self.work_state_lbl.setText("IDLE")
        if canceled:
            return
        if worker.error:
            self.log("ERROR", f"폴더 로드 실패 · {worker.error}")
            return

        self.image_paths = worker.images
        self.label_paths = worker.paths
        self.labels = worker.labels
        self.label_versions = worker.versions
        # 편집 시 전체 박스 목록을 교체하므로 저장 기준은 얕은 복사로 유지합니다.
        self.saved_labels = self.labels.copy()
        self.modified_images.clear()
        self.undo_history.clear()
        self.redo_history.clear()
        self.current_image_index = -1
        self.image_canvas.clear_image()
        self.image_path_le.setText(str(image_dir))
        self.label_path_le.setText(str(label_dir))
        with QSignalBlocker(self.file_search_le), QSignalBlocker(self.file_filter_cmb):
            self.file_search_le.clear()
            self.file_filter_cmb.setCurrentIndex(0)
        self.update_file_explorer()
        if not self.image_paths:
            self.log("WARNING", "선택한 폴더에 이미지가 없습니다.")
            return
        self.log("INFO", f"이미지 {len(self.image_paths)}장 · 라벨 파일 {len(self.label_paths)}개 로드 완료")
        self.show_image(self.image_paths.index(selected) if selected in self.image_paths else 0)

    def show_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("라벨링 설정")
        layout = QVBoxLayout(dialog)
        restore = QCheckBox("시작할 때 마지막 프로젝트, 폴더와 이미지 복원")
        restore.setChecked(self.settings.value("restore", False, type=bool))
        layout.addWidget(restore)
        layout.addWidget(QLabel(
            "Ctrl+S   변경한 라벨 저장\n"
            "Ctrl+Z / Ctrl+Y   현재 이미지 실행 취소 / 다시 실행\n"
            "Ctrl+Enter   박스 없는 이미지를 정상으로 표시\n"
            "Page Up / Page Down   이전 / 다음 이미지\n"
            "Ctrl+F   파일명 검색      F5   재검색\n"
            "Ctrl+0   화면 맞춤      F11   전체 화면"
        ))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            self.settings.setValue("restore", restore.isChecked())
            if not restore.isChecked():
                self.settings.remove("session")
        dialog.deleteLater()

    def restore_session(self):
        project = self.settings.value("session/project", "")
        if project:
            self.load_project(Path(project))
        folder = self.settings.value("session/images", "")
        if folder:
            labels = self.settings.value("session/labels", folder)
            selected = self.settings.value("session/selected", "")
            self.load_folder(Path(folder), Path(labels), selected=Path(selected))

    def closeEvent(self, event):
        if not self.confirm_changes():
            event.ignore()
            return
        if self.settings.value("restore", False, type=bool):
            self.settings.setValue("session/project", str(self.project_path or ""))
            self.settings.setValue("session/images", self.image_path_le.text())
            self.settings.setValue("session/labels", self.label_path_le.text())
            selected = self.image_paths[self.current_image_index] if self.current_image_index >= 0 else ""
            self.settings.setValue("session/selected", str(selected))
            self.settings.sync()
        super().closeEvent(event)
