"""라벨링 앱의 위젯과 동작을 연결하는 메인 창."""

import json
import logging
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from math import ceil, isclose
from pathlib import Path

import yaml
from PySide6.QtCore import QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QAction, QKeyEvent, QKeySequence, QStandardItem
from PySide6.QtWidgets import (
    QFileDialog, QMessageBox, QProgressDialog, QWidget,
)

from config import config
from src.core.autolabel_pipeline import AutolabelSequence, Prediction
from src.core.label_io import Label, save_labels
from src.core.logger import logger
from src.core.ui_worker import FolderWorker
from src.model.rtdetr.build_config import RTDETRConfig
from src.ui.main_ui import MainUI


@dataclass(frozen=True)
class ReviewLabel:
    """검수 중 편집하는 라벨과 생성 모델의 원래 confidence입니다."""

    label: Label
    confidence: float | None


class MainWindow(MainUI):
    step_requested = Signal(AutolabelSequence)
    inputs_changed = Signal()
    review_submitted = Signal()
    review_changed = Signal(int, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.dataset_version = 0
        self.bank_image_count = 0
        self.image_paths: list[Path] = []
        self.label_paths: dict[Path, Path] = {}
        self.labels: dict[Path, list[Label]] = {}
        self.current_image_index = -1
        self.modified_images: set[Path] = set()
        self.saved_labels = {}
        self.undo_history = {}
        self.redo_history = {}
        self.visible_rows = []
        self.totals = Counter()
        self.reference_count = 0
        self.predictions: dict[int, list[Prediction]] = {}
        self.prediction_count = 0
        self.reviewing = False
        self.review_labels: dict[Path, list[ReviewLabel]] = {}
        self.review_candidates: dict[Path, dict[int, Prediction]] = {}
        self.review_thresholds: dict[Path, float] = {}
        self.review_status: dict[Path, str] = {}
        self.review_rows: list[int] = []
        self.review_undo = {}
        self.review_redo = {}
        self.trained_model_path: Path | None = None
        self.project_path: Path | None = None
        self.available_steps: frozenset[AutolabelSequence] = frozenset()

        self.file_filter_cmb.addItem("정상 (빈 TXT)")
        self.connect_ui()
        self.set_input_controls_enabled(True)
        self.setup_training_ui()
        self.filter_files()
        self.start_review_btn.setText("검수 시작")
        self.start_review_btn.setToolTip("후보가 있는 이미지를 편집하고 이미지별로 승인 또는 거절합니다.")
        self.on_open_project_btn(_project_yml=config.DEFAULT_PROJECT)

    def connect_ui(self) -> None:
        """UI의 Signal 및 ImageCanvas의 Signal을 연결합니다."""
        self.class_cmb.currentIndexChanged.connect(self.image_canvas.set_current_class)
        self.confidence_slider.valueChanged.connect(lambda: self.review("confidence"))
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
        self.generate_initial_labels_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.PROMPT_GENERATE))
        self.start_auto_labeling_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.MODEL_GENERATE))
        self.start_review_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.REVIEW))
        self.review_approve_btn.clicked.connect(lambda: self.review("approve"))
        self.review_reject_btn.clicked.connect(lambda: self.review("reject"))
        self.review_finish_btn.clicked.connect(lambda: self.review("finish"))
        self.start_retrain_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.TRAIN))
        self.cancel_pipeline_action = QAction("파이프라인 취소", self)
        self.cancel_pipeline_action.triggered.connect(lambda: self.step_requested.emit(AutolabelSequence.FINISH))
        self.auto_labeling_frm.setContextMenuPolicy(Qt.ActionsContextMenu)
        self.auto_labeling_frm.addAction(self.cancel_pipeline_action)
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
        """키와 콜백 함수를 입력받아 단축키를 기능과 연결합니다."""
        action = QAction(name, self)
        action.setShortcut(QKeySequence(key))
        action.triggered.connect(callback)
        self.addAction(action)

    def log(self, level: str, msg: str, timestamp: str | None = None) -> None:
        """src/core/logger.py에서 선언한 로그 및 앱 하단 로그 바에 앱 로그를 기록합니다.

        Args:
            level (str): INFO, WARNING, ERROR 등 Python 로그 등급입니다.
            msg (str): 출력할 로그 메시지입니다.
            timestamp (str): datetime.now().strftime("%H:%M:%S") 형태로 입력합니다.
                             입력이 없을 경우 현재 시간을 기록합니다.
        """
        level = level.upper()
        if level in ("WARNING", "ERROR"):
            self.work_state_lbl.setText(level)
        elif self.work_state_lbl.text() in ("WARNING", "ERROR"):
            self.work_state_lbl.setText("IDLE")
        timestamp = timestamp or datetime.now().strftime("%H:%M:%S")
        logger.log(logging.getLevelNamesMapping().get(level, logging.INFO), msg, stacklevel=2)
        self.log_message_lbl.setText(f"{timestamp} [{level}] {' '.join(msg.splitlines())}")
        self.log_message_lbl.setToolTip(msg)

    def update_label(self, labels: list[Label]):
        if self.current_image_index < 0:
            return
        img = self.image_paths[self.current_image_index]
        if self.reviewing:
            if not self.review_wgt.isEnabled():
                return
            if [record.label for record in self.review_labels[img]] != labels:
                history = self.review_undo.setdefault(img, [])
                history.append(self.review_labels[img])
                del history[:-100]
                self.review_redo.pop(img, None)
                confidence = {record.label[0]: record.confidence for record in self.review_labels[img]}
                self.review_labels[img] = [ReviewLabel(label, confidence.get(label[0])) for label in labels]
                if self.review_status.pop(img, None) == "승인":
                    self.review_changed.emit(self.current_image_index, None)
                self.review("confidence")
                self.update_navigation()
            return
        if self.labels.get(img) == labels:
            return
        history = self.undo_history.setdefault(img, [])
        history.append(self.labels.get(img))
        del history[:-100]
        self.redo_history.pop(img, None)

        before = Counter(cls for _, cls, _ in self.labels.get(img, []))
        self.labels[img] = labels
        if labels == self.saved_labels.get(img):
            self.modified_images.discard(img)
        else:
            self.modified_images.add(img)

        row = self.current_image_index
        self.reference_count += len(self.labels.get(img, [])) - before.total()
        counts = self.update_file_row(row)
        self.update_visibility(row, before, counts)
        self.update_totals()
        self.update_navigation()
        self.inputs_changed.emit()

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
        if self.reviewing:
            if not self.review_wgt.isEnabled():
                return
            source, target = ((self.review_undo, self.review_redo) if source is self.undo_history
                              else (self.review_redo, self.review_undo))
            if source.get(img):
                labels = source[img][-1]
                self.image_canvas.display_image(img, [record.label for record in labels])
                target.setdefault(img, []).append(self.review_labels[img])
                self.review_labels[img] = source[img].pop()
                if self.review_status.pop(img, None) == "승인":
                    self.review_changed.emit(self.current_image_index, None)
                self.review("confidence")
                self.update_navigation()
            return
        if not source.get(img):
            return
        labels = source[img][-1]
        try:
            self.image_canvas.display_image(img, labels or [])
        except (OSError, RuntimeError, ValueError) as exc:
            self.log("ERROR", str(exc))
            return
        target.setdefault(img, []).append(self.labels.get(img))
        source[img].pop()

        before = Counter(cls for _, cls, _ in self.labels.get(img, []))
        # None은 미라벨, 빈 리스트는 정상으로 확인한 이미지입니다.
        if labels is None and img not in self.label_paths:
            self.labels.pop(img, None)
        else:
            self.labels[img] = labels or []

        if self.labels.get(img) == self.saved_labels.get(img):
            self.modified_images.discard(img)
        else:
            self.modified_images.add(img)

        row = self.current_image_index
        self.reference_count += len(self.labels.get(img, [])) - before.total()
        counts = self.update_file_row(row)
        self.update_visibility(row, before, counts)
        self.update_totals()
        self.update_navigation()
        self.inputs_changed.emit()

    def mark_normal(self):
        if self.reviewing:
            return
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
        image_root = Path(self.image_path_le.text())
        stems = Counter(str(img.relative_to(image_root).with_suffix('')).casefold()
                        for img in self.image_paths)
        errors = []
        for row, img in enumerate(self.image_paths):
            if img not in self.modified_images:
                continue
            relative = img.relative_to(image_root)
            path = Path(self.label_path_le.text()) / relative.with_suffix(".txt")
            try:
                if stems[str(relative.with_suffix('')).casefold()] > 1:
                    raise ValueError("같은 폴더에 확장자만 다른 동명 이미지가 있어 TXT를 구분할 수 없습니다.")
                save_labels(img, path, self.labels[img])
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
        if self.reviewing and img not in self.review_labels:
            return
        try:
            self.image_canvas.display_image(
                img, [record.label for record in self.review_labels[img]] if self.reviewing else self.labels.get(img, []),
            )
            if not self.reviewing and img not in self.labels:
                self.image_canvas.display_predictions(self.predictions.get(idx, []))
        except (OSError, RuntimeError, ValueError) as exc:
            self.log("ERROR", str(exc))
            self.update_navigation()
            return
        self.current_image_index = idx
        if self.reviewing:
            self.review("confidence")
        self.update_navigation()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """위/아래 방향키를 기존 이미지 이동 동작에 연결합니다."""
        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_Up:
                if self.prev_image_btn.isEnabled():
                    self.move_image(-1)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Down:
                if self.next_image_btn.isEnabled():
                    self.move_image(1)
                event.accept()
                return
        super().keyPressEvent(event)

    def move_image(self, step: int):
        if self.reviewing:
            if not self.review_wgt.isEnabled():
                return
            pos = self.review_rows.index(self.current_image_index) + step
            if 0 <= pos < len(self.review_rows):
                self.show_image(self.review_rows[pos])
            return
        idx = self.current_image_index
        if step > 0:
            pos = bisect_right(self.visible_rows, idx)
        else:
            pos = bisect_left(self.visible_rows, idx) - 1
        if 0 <= pos < len(self.visible_rows):
            self.show_image(self.visible_rows[pos])

    def update_navigation(self):
        idx = self.current_image_index
        if self.reviewing:
            pos = self.review_rows.index(idx)
            counts = Counter(self.review_status.values())
            status = self.review_status.get(self.image_paths[idx], "미검수")
            self.review_status_lbl.setText(
                f"검수 {pos + 1} / {len(self.review_rows)} · {status}  |  "
                f"승인 {counts['승인']} · 거절 {counts['거절']} · "
                f"미검수 {len(self.review_rows) - len(self.review_status)}"
            )
            self.image_position_lbl.setText(f"{pos + 1} / {len(self.review_rows)}")
            self.prev_image_btn.setEnabled(pos > 0)
            self.next_image_btn.setEnabled(pos < len(self.review_rows) - 1)
            path = self.image_paths[idx]
            threshold = self.review_thresholds.get(path, 0.)
            has_visible = any(r.confidence is None or r.confidence >= threshold for r in self.review_labels[path])
            self.review_approve_btn.setText("승인" if has_visible else "정상으로 승인")
            if self.files_model.rowCount() > idx:
                before = Counter({cls: int(self.files_model.item(idx, cls + 2).text() or 0)
                                  for cls in range(self.class_cmb.count())})
                self.totals.subtract(before)
                self.totals.update(self.update_file_row(idx))
                self.update_totals()
                self.files_tv.selectRow(idx)
                self.files_tv.scrollTo(self.files_model.index(idx, 0))
            return
        count = len(self.image_paths)
        self.image_position_lbl.setText(f"{idx + 1} / {count}")
        self.prev_image_btn.setEnabled(bool(self.visible_rows) and idx > self.visible_rows[0])
        self.next_image_btn.setEnabled(bool(self.visible_rows) and idx < self.visible_rows[-1])
        self.save_labels_btn.setEnabled(bool(self.modified_images))
        self.update_labeling_panel()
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
        if self.reviewing:
            threshold = self.review_thresholds.get(img, self.confidence_slider.value() / 100)
            labels = [record.label for record in self.review_labels.get(img, [])
                      if record.confidence is None or record.confidence >= threshold]
        counts = Counter(cls for _, cls, _ in labels)
        name = self.files_model.item(row, 0)
        root = self.image_path_le.text()
        display_path = str(img.relative_to(Path(root))) if root else img.name
        name.setText(("* " if img in self.modified_images else "") + display_path)
        state = f"라벨 {len(labels)}개" if labels else ("정상" if img in self.labels else "미라벨")
        if self.reviewing:
            state = f"{self.review_status.get(img, '미검수')} · 표시 후보 {len(labels)}개"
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
            match = img in self.review_labels if self.reviewing else self.matches_filter(img)
            self.files_tv.setRowHidden(row, not match)
            if match:
                self.visible_rows.append(row)
                self.totals.update(self.update_file_row(row))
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
        self.file_totals_lbl.setText(
            f"검수 이미지 {len(self.review_rows)}장    표시 후보 {total}개" if self.reviewing else
            f"표시 {len(self.visible_rows)} / {row}장    표시 라벨 {total}개"
        )

    def on_open_project_btn(self, _project_yml: Path | None = None) -> None:
        """프로젝트와 선택지를 검증한 뒤 화면에 적용한다."""
        if not _project_yml:
            selected, _ = QFileDialog.getOpenFileName(
                self, "프로젝트 열기", str(config.PROJECTS), "YAML Files (*.yml *.yaml)"
            )
            if not selected:
                return
            _project_yml = Path(selected)
        project_yml = Path(_project_yml)
        try:
            project_name, class_names, combos = config.load_project(project_yml)
            if combos or not self.training_mode_cmb.count():
                self.setup_project_combos(combos)
        except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
            self.log("ERROR", f"프로젝트 로드 실패 · {exc}")
            return

        num_classes = len(class_names)
        self.project_path = project_yml.resolve()
        self.class_names = class_names
        self.project_name_lbl.setText(project_name)
        self.project_name_lbl.setToolTip(str(project_yml))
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
        self.step_requested.emit(AutolabelSequence.IDLE)
        self.update_file_explorer()
        self.image_canvas.set_classes(class_names)
        self.class_cmb.setCurrentIndex(0)
        summary = ", ".join(class_names[:3])
        if num_classes > 3:
            summary += f" 외 {num_classes - 3}개"
        self.class_info_lbl.setText(f"총 {num_classes}개 · {summary}")
        self.class_info_lbl.setToolTip("\n".join(class_names))

        self.find_trained_model()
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

    def load_folder(self, image_dir, label_dir, labels_only=False):
        if not self.confirm_changes():
            return
        selected = self.image_paths[self.current_image_index] if self.current_image_index >= 0 else None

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
        self.reference_count = sum(map(len, self.labels.values()))
        # 편집 시 전체 박스 목록을 교체하므로 저장 기준은 얕은 복사로 유지합니다.
        self.saved_labels = self.labels.copy()
        self.modified_images.clear()
        self.undo_history.clear()
        self.redo_history.clear()
        self.current_image_index = -1
        self.image_canvas.clear_image()
        self.image_path_le.setText(str(image_dir))
        self.label_path_le.setText(str(label_dir))
        self.set_input_controls_enabled(True)
        self.step_requested.emit(AutolabelSequence.IDLE)
        with QSignalBlocker(self.file_search_le), QSignalBlocker(self.file_filter_cmb):
            self.file_search_le.clear()
            self.file_filter_cmb.setCurrentIndex(0)
        self.update_file_explorer()
        if not self.image_paths:
            self.log("WARNING", "선택한 폴더에 이미지가 없습니다.")
            return
        self.log("INFO", f"이미지 {len(self.image_paths)}장 · 라벨 파일 {len(self.label_paths)}개 로드 완료")
        self.show_image(self.image_paths.index(selected) if selected in self.image_paths else 0)

    def set_input_controls_enabled(self, enabled: bool) -> None:
        self.filter_frm.setEnabled(enabled)
        for widget in (self.auto_settings_frm, self.open_project_btn,
                       self.open_image_folder_btn, self.explorer_image_folder_btn):
            widget.setEnabled(enabled)
        self.rescan_files_btn.setEnabled(enabled and bool(self.image_path_le.text()))
        self.open_label_folder_btn.setEnabled(enabled and bool(self.image_paths))
        self.explorer_label_folder_btn.setEnabled(enabled and bool(self.image_paths))

    @Slot(int, int)
    def update_progress(self, current: int, total: int) -> None:
        percent = current * 100 // total if total else 0
        self.auto_pgb.setValue(percent)
        self.auto_progress_lbl.setText(f"{percent}%")
        self.processed_images_lbl.setText(f"{current} / {total}")

    def set_predictions(self, predictions: list[Prediction], image_idx: int = -1) -> None:
        """이미지별 후보를 누적하고 확정 라벨을 변경하지 않은 채 캔버스에 표시합니다."""
        if image_idx < 0:
            self.predictions.clear()
            self.prediction_count = 0
            self.image_canvas.display_predictions([])
        else:
            self.prediction_count -= len(self.predictions.pop(image_idx, []))
            if predictions:
                self.predictions[image_idx] = predictions
            self.prediction_count += len(predictions)
            if image_idx == self.current_image_index:
                self.image_canvas.display_predictions(predictions)
        count = f"{self.prediction_count:,}개"
        self.generated_labels_lbl.setText(count)
        self.pending_labels_lbl.setText(count)
        self.review_hint_lbl.setText(f"검수 대기 {count}")

    def review(self, action: str) -> None:
        """현재 이미지의 후보 상태를 원본과 비교하고 승인 라벨만 App에 전달합니다.

        이동은 좌측 상단 좌표, 크기는 너비·높이로 비교하며 숨긴 후보는 pending입니다.
        """
        if action == "start":
            if self.reviewing:
                return
            self.review_labels = {}
            self.review_candidates = {}
            for prediction in chain.from_iterable(self.predictions.values()):
                path = self.image_paths[prediction.image_idx]
                boxes = self.review_labels.setdefault(path, [])
                prediction.state = "pending"
                self.review_candidates.setdefault(path, {})[len(boxes)] = prediction
                boxes.append(ReviewLabel(
                    (len(boxes), prediction.class_id, prediction.bbox), prediction.confidence,
                ))
            self.review_rows = [i for i, path in enumerate(self.image_paths) if path in self.review_labels]
            if not self.review_rows:
                self.log("INFO", "검수할 후보가 없습니다.")
                return
            self.review_status.clear()
            self.review_thresholds.clear()
            self.review_undo.clear()
            self.review_redo.clear()
            self.reviewing = True
            self.work_state_lbl.setText("REVIEW")
            self.auto_labeling_frm.setEnabled(False)
            self.auto_settings_frm.setEnabled(False)
            self.filter_frm.setEnabled(True)
            self.iou_slider.setEnabled(False)
            self.explorer_frm.setEnabled(True)
            self.review_filter_index = self.file_filter_cmb.currentIndex()
            with QSignalBlocker(self.file_filter_cmb):
                self.file_filter_cmb.addItem("검수 이미지")
                self.file_filter_cmb.setCurrentIndex(self.file_filter_cmb.count() - 1)
            for widget in (self.file_filter_cmb, self.file_search_le, self.rescan_files_btn,
                           self.explorer_image_folder_btn, self.explorer_label_folder_btn):
                widget.setEnabled(False)
            self.files_model.setHeaderData(1, Qt.Horizontal, "후보 라벨 수")
            for i in range(self._file_controls.count()):
                self._file_controls.itemAt(i).widget().setEnabled(False)
            self.open_settings_btn.setEnabled(False)
            self.cancel_pipeline_action.setEnabled(False)
            self.review_wgt.show()
            self.show_image(self.review_rows[0])
            self.update_file_explorer()
            return
        if not self.reviewing or not self.review_wgt.isEnabled():
            return
        if action == "confidence":
            path = self.image_paths[self.current_image_index]
            threshold = self.confidence_slider.value() / 100
            previous = self.review_thresholds.get(path, threshold)
            visible = {r.label[0]: r.confidence is None or r.confidence >= threshold
                       for r in self.review_labels[path]}
            if any((r.confidence is None or r.confidence >= previous) != visible[r.label[0]]
                   for r in self.review_labels[path]):
                if self.review_status.pop(path, None) == "승인":
                    self.review_changed.emit(self.current_image_index, None)
            self.review_thresholds[path] = threshold
            self.image_canvas.set_label_visibility(visible)
            # 원본 후보는 삭제해도 보관하며, 현재 편집 결과로 상태를 다시 판정합니다.
            candidates = self.review_candidates[path]
            current = {record.label[0]: record.label for record in self.review_labels[path]}
            for record in self.review_labels[path]:
                label_id, class_id, bbox = record.label
                if label_id not in candidates:
                    candidates[label_id] = Prediction(self.current_image_index, class_id, bbox, None)
            status = self.review_status.get(path)
            for label_id, candidate in candidates.items():
                label = current.get(label_id)
                candidate.state = "pending"
                if candidate.confidence is None:
                    if label is not None:
                        candidate.class_id, candidate.bbox = label[1:]
                        candidate.state = "rejected" if status == "거절" else "added"
                    continue
                if label is None:
                    candidate.state = "rejected"
                elif candidate.confidence < threshold:
                    continue
                elif status == "거절":
                    candidate.state = "rejected"
                else:
                    changed = [not isclose(a, b, rel_tol=0, abs_tol=1e-4)
                               for a, b in zip(candidate.bbox, label[2])]
                    states = []
                    if any(changed[:2]):
                        states.append("moved")
                    if any(changed[2:]):
                        states.append("resized")
                    if candidate.class_id != label[1]:
                        states.append("class_changed")
                    candidate.state = "_".join(states) or ("approved" if status == "승인" else "pending")
            # 이미지 재표시/실행 취소 후에도 삭제된 후보의 ID를 새 박스에 재사용하지 않습니다.
            self.image_canvas.reserve_label_ids(candidates)
            self.update_navigation()
            return
        if action == "finish":
            self.review_submitted.emit()
            return
        pos = self.review_rows.index(self.current_image_index)
        if action in ("approve", "reject"):
            path = self.image_paths[self.current_image_index]
            self.review_status[path] = "승인" if action == "approve" else "거절"
            self.review("confidence")
            approved = ([record.label for record in self.review_labels[path]
                         if record.confidence is None
                         or record.confidence >= self.review_thresholds[path]]
                        if action == "approve" else None)
            self.review_changed.emit(self.current_image_index, approved)
            remaining = self.review_rows[pos + 1:] + self.review_rows[:pos]
            idx = next((i for i in remaining if self.image_paths[i] not in self.review_status),
                       self.current_image_index)
            self.show_image(idx)

    def review_csv_rows(self, root: Path) -> dict[str, list[dict]]:
        """검수 화면의 확정 결과를 독립적인 CSV 행으로 전달합니다."""
        reviewed = {image.resolve().relative_to(root).as_posix(): image
                    for image in self.review_status}
        rows = {}
        for relative, image in reviewed.items():
            current = {record.label[0]: record.label for record in self.review_labels[image]}
            records = []
            for box_id, candidate in self.review_candidates[image].items():
                label = current.get(box_id)
                # 추가 후 취소한 박스는 검출 후보도, 최종 추가 라벨도 아닙니다.
                if candidate.confidence is None and label is None:
                    continue
                row = dict(image_path=relative, box_id=box_id,
                           class_id=label[1] if label is not None else candidate.class_id,
                           confidence=candidate.confidence, state=candidate.state)
                if candidate.confidence is not None:
                    row.update(zip(("original_x", "original_y", "original_w", "original_h"), candidate.bbox))
                if label is not None:
                    row.update(zip(("final_x", "final_y", "final_w", "final_h"), label[2]))
                records.append(row)
            rows[relative] = records or [{"image_path": relative}]
        return rows

    @Slot(int, int)
    def apply_review(self, accepted_count: int, version: int) -> None:
        """검수 회차를 마치고 파일 라벨을 표시하는 일반 화면으로 복귀합니다."""
        self.reviewing = False
        self.review_wgt.hide()
        self.review_labels.clear()
        self.review_candidates.clear()
        self.review_thresholds.clear()
        self.review_status.clear()
        self.review_rows.clear()
        self.review_undo.clear()
        self.review_redo.clear()
        self.controls_wgt.setEnabled(True)
        self.auto_labeling_frm.setEnabled(True)
        self.iou_slider.setEnabled(True)
        self.explorer_frm.setEnabled(True)
        with QSignalBlocker(self.file_filter_cmb):
            self.file_filter_cmb.removeItem(self.file_filter_cmb.count() - 1)
            self.file_filter_cmb.setCurrentIndex(self.review_filter_index)
        self.file_filter_cmb.setEnabled(True)
        self.file_search_le.setEnabled(True)
        self.files_model.setHeaderData(1, Qt.Horizontal, "합계")
        self.set_input_controls_enabled(True)
        for i in range(self._file_controls.count()):
            self._file_controls.itemAt(i).widget().setEnabled(True)
        self.open_settings_btn.setEnabled(True)
        self.set_predictions([])
        self.update_file_explorer()
        self.show_image(self.current_image_index)
        self.log("INFO", f"V{version} 검수 완료 · 승인 {accepted_count}장 · Bank {self.bank_image_count}장")

    @Slot(object)
    def show_training_result(self, info: dict) -> None:
        self.log("INFO", f"V{info['dataset_version']} mAP {info['score']:.4f} · "
                         f"선택 {Path(info['weights']).name} ({info['best_score']:.4f})")

    def find_trained_model(self) -> None:
        """현재 데이터셋 버전을 유지하며 프로젝트와 클래스가 일치하는 모델을 찾는다."""
        self.trained_model_path = None
        folder = self.model_path_le.text().strip()
        if self.project_path and folder:
            records = [*Path(folder).glob("run_*/detector.json"),
                       *Path(folder).glob("run_*/run_*/detector.json")]
            for record in sorted(records, reverse=True):
                try:
                    info = json.loads(record.read_text(encoding="utf-8"))
                    if (info["project"] != str(self.project_path)
                            or info["classes"] != self.class_names
                            or info["size"] not in ("S", "M", "L")):
                        continue
                    if "weights" in info:
                        path = Path(folder) / info["weights"]
                        if not path.resolve().is_relative_to(Path(folder).resolve()):
                            continue
                        candidates = [path]
                    else:
                        versions = []
                        for path in record.parent.glob("best_v*.pth"):
                            version = path.stem.removeprefix("best_v")
                            if version.isdecimal():
                                versions.append((int(version), path))
                        candidates = [path for _, path in sorted(versions, reverse=True)]
                        candidates.extend(record.parent / name for name in
                                          ("best.pth", "best_stg2.pth", "best_stg1.pth", "last.pth"))
                    for path in candidates:
                        if path.is_file() and path.stat().st_size:
                            self.trained_model_path = path
                            self.trained_size = info["size"]
                            break
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                if self.trained_model_path:
                    break
        self.update_labeling_panel()

    def update_labeling_panel(self) -> None:
        """전체 데이터 기준으로 참조 박스 수와 학습 상태를 표시한다."""
        if self.reviewing:
            return
        step = AutolabelSequence
        enabled = self.available_steps
        detector = self.trained_model_path is not None
        self.generation_model_lbl.setText(f"RT-DETRv4-{self.trained_size}" if detector else "PET-DINO")
        self.generation_model_lbl.setToolTip(
            str(self.trained_model_path) if detector else "직접 그린 박스를 예시로 사용합니다."
        )
        action = self.start_auto_labeling_btn if detector else self.generate_initial_labels_btn
        self._generation.setCurrentWidget(action)
        self.generate_initial_labels_btn.setText("초기 라벨 후보 생성")
        self.review_hint_lbl.setText(f"검수 대기 {self.pending_labels_lbl.text()}")
        self.training_hint_lbl.setText(f"V{self.dataset_version} · 누적 {self.bank_image_count:,}장 · 확정 {len(self.labels):,}장")
        remaining = len(self.image_paths) - self.bank_image_count
        if not self.project_path:
            hint = "프로젝트를 열어주세요."
        elif not self.image_paths:
            hint = "이미지 폴더를 열어주세요."
        elif not self.reference_count:
            hint = "결함에 예시 박스를 먼저 그려주세요."
        elif not remaining:
            hint = "미라벨 이미지가 없습니다."
        else:
            hint = f"미라벨 이미지 {remaining:,}장"
            total = len(self.image_paths)
            limit = (ceil(total * config.AUTOLABEL_ROUND_RATIO) if detector else
                     max(0, ceil(total * config.INITIAL_LABEL_RATIO) - self.bank_image_count))
            hint += (f" · 기본 {config.AUTOLABEL_ROUND_RATIO * 100:g}%"
                     f" (최대 {min(remaining, limit)}장) · 시작 시 변경 가능" if detector else
                     f" · 이번 회차 최대 {min(remaining, limit)}장")
            if not detector:
                hint += f" · 초기 확정 목표 {ceil(total * config.INITIAL_LABEL_RATIO)}장"
        self.generation_hint_lbl.setText(hint)
        self.cancel_pipeline_action.setEnabled(step.FINISH in enabled)
        self.generate_initial_labels_btn.setEnabled(remaining > 0 and not detector and step.PROMPT_GENERATE in enabled)
        self.start_auto_labeling_btn.setEnabled(remaining > 0 and detector and step.MODEL_GENERATE in enabled)
        self.start_review_btn.setEnabled(step.REVIEW in enabled)
        previous = self.checkpoint_cmb.currentData() == "previous"
        self.start_retrain_btn.setText("검출 모델 재학습" if previous else "검출 모델 학습")
        self.start_retrain_btn.setEnabled(step.TRAIN in enabled)
        self.start_retrain_btn.setToolTip("검수를 마친 데이터셋으로 학습합니다.")

    def setup_training_ui(self) -> None:
        """학습 설정 화면의 기본값과 선택 동작을 준비한다."""
        self.confidence_slider.setValue(50)
        self.confidence_slider.setToolTip("RT-DETR 후보의 최소 신뢰도입니다. PET-DINO 초기 후보는 별도의 10% 기준을 사용합니다.")
        self.iou_slider.setValue(45)
        self.model_path_le.setText(str(config.WEIGHTS))
        self.training_mode_cmb.currentIndexChanged.connect(self.select_training_mode)
        self.model_path_le.editingFinished.connect(self.find_trained_model)
        self.browse_model_folder_btn.clicked.connect(self.find_trained_model)
        self.checkpoint_cmb.currentIndexChanged.connect(self.update_labeling_panel)
        self.image_size_cmb.setToolTip("해상도가 높을수록 GPU 메모리 사용량이 늘어납니다.")

    def setup_project_combos(self, combos: dict) -> None:
        """선택지와 모드 파일을 먼저 검증하여 실패한 프로젝트가 기존 UI를 바꾸지 않게 한다."""
        widgets = {
            "model": self.model_cmb,
            "training_mode": self.training_mode_cmb,
            "checkpoint": self.checkpoint_cmb,
            "image_size": self.image_size_cmb,
        }
        if combos.keys() - widgets.keys():
            raise ValueError("프로젝트의 combos 항목을 확인하세요.")
        if widgets.keys() - combos.keys():
            # 기존 프로젝트에 없는 항목은 기본 프로젝트의 선택지를 사용한다.
            combos = config.load_project(config.DEFAULT_PROJECT)[2] | combos

        choices = config.project_choices(combos)
        modes = {}
        errors = {}
        for mode in choices["training_mode"]:
            try:
                size = {"fast": "S", "accurate": "L"}.get(
                    mode.lower(), combos["model"]["default"]
                )
                if size not in choices["model"]:
                    raise ValueError(f"{mode}에 필요한 {size} 모델 선택지가 없습니다.")
                modes[mode] = RTDETRConfig.from_selection(mode, size, combos["image_size"]["default"])
            except (OSError, yaml.YAMLError, ValueError) as exc:
                errors[mode] = str(exc)
        default = combos["training_mode"]["default"]
        if default in errors:
            raise ValueError(errors[default])

        self.training_modes = modes
        for key, combo in widgets.items():
            with QSignalBlocker(combo):
                combo.clear()
                for value, text in choices[key].items():
                    combo.addItem(text, value)
                    if key == "training_mode" and value in errors:
                        item = combo.model().item(combo.count() - 1)
                        item.setEnabled(False)
                        item.setToolTip(errors[value])
                combo.setCurrentIndex(combo.findData(combos[key]["default"]))
        self.select_training_mode()

    def select_training_mode(self) -> None:
        """Fast는 S, Accurate는 L로 맞추고 Default는 모델을 직접 선택합니다."""
        mode = self.training_mode_cmb.currentData()
        if mode is None:
            return
        size = {"fast": "S", "accurate": "L"}.get(mode.lower())
        if size is not None:
            self.model_cmb.setCurrentIndex(self.model_cmb.findData(size))
        self.model_cmb.setEnabled(size is None)
        cfg = self.training_modes[mode]
        self.training_mode_cmb.setToolTip(
            f"목표 {config.TRAIN_TARGET_STEPS}회 업데이트 · 최대 {config.TRAIN_MAX_EPOCHS} epochs · 배치 {cfg.train.loader.batch_size}"
        )

    def closeEvent(self, event):
        if self.reviewing:
            self.log("WARNING", "검수 완료 후 종료하세요. 승인한 이미지만 반영됩니다.")
            event.ignore()
            return
        if not self.confirm_changes():
            event.ignore()
            return
        self.step_requested.emit(AutolabelSequence.FINISH)
        super().closeEvent(event)
