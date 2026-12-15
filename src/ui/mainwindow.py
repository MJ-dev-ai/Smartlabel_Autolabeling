"""라벨링 앱의 위젯과 동작을 연결하는 메인 창."""

import json
import logging
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path

import yaml
from PySide6.QtCore import QProcess, QSignalBlocker
from PySide6.QtGui import QAction, QKeySequence, QStandardItem
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QLabel,
    QMessageBox, QProgressDialog, QVBoxLayout, QWidget,
)

from config import config
from src.core.label_io import Label, save_labels
from src.core.logger import logger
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
        self.undo_history = {}
        self.redo_history = {}
        self.visible_rows = []
        self.totals = Counter()
        self.reference_count = 0
        self.trained_model_path: Path | None = None
        self.project_path: Path | None = None

        self.file_filter_cmb.addItem("정상 (빈 TXT)")
        self.connect_ui()
        self.setup_training()
        self.filter_files()
        self.on_open_project_btn(_project_yml=config.DEFAULT_PROJECT)

    def connect_ui(self) -> None:
        """UI의 Signal 및 ImageCanvas의 Signal을 연결합니다."""
        self.class_cmb.currentIndexChanged.connect(self.image_canvas.set_current_class)
        self.start_retrain_btn.clicked.connect(self.start_training)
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
        self.update_labeling_panel()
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
        with QSignalBlocker(self.file_search_le), QSignalBlocker(self.file_filter_cmb):
            self.file_search_le.clear()
            self.file_filter_cmb.setCurrentIndex(0)
        self.update_file_explorer()
        if not self.image_paths:
            self.log("WARNING", "선택한 폴더에 이미지가 없습니다.")
            return
        self.log("INFO", f"이미지 {len(self.image_paths)}장 · 라벨 파일 {len(self.label_paths)}개 로드 완료")
        self.show_image(self.image_paths.index(selected) if selected in self.image_paths else 0)

    def find_trained_model(self) -> None:
        """저장 폴더에서 현재 프로젝트와 클래스가 일치하는 최근 완료 모델을 찾는다."""
        self.trained_model_path = None
        folder = self.model_path_le.text().strip()
        if self.project_path and folder:
            for record in sorted(Path(folder).glob("run_*/detector.json"), reverse=True):
                try:
                    info = json.loads(record.read_text(encoding="utf-8"))
                    if (info["project"] != str(self.project_path)
                            or info["classes"] != self.class_names
                            or info["size"] not in ("S", "M", "L")):
                        continue
                    for name in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
                        path = record.parent / name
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
        detector = self.trained_model_path is not None
        self.generation_model_lbl.setText(f"RT-DETRv4-{self.trained_size}" if detector else "PET-DINO")
        self.generation_model_lbl.setToolTip(
            str(self.trained_model_path) if detector else "직접 그린 박스를 예시로 사용합니다."
        )
        action = self.start_auto_labeling_btn if detector else self.generate_initial_labels_btn
        self._generation.setCurrentWidget(action)
        self.generate_initial_labels_btn.setText(f"초기 라벨 후보 생성 (참조 {self.reference_count:,}개)")
        self.review_hint_lbl.setText(f"검수 대기 {self.pending_labels_lbl.text()}")
        self.training_hint_lbl.setText(f"이미지 {len(self.labels):,}장  ·  라벨 {self.reference_count:,}개")
        remaining = len(self.image_paths) - len(self.labels)
        if not self.image_paths:
            hint = "이미지 폴더를 열어주세요."
        elif not detector and not self.reference_count:
            hint = "결함에 예시 박스를 먼저 그려주세요."
        elif not remaining:
            hint = "미라벨 이미지가 없습니다."
        else:
            hint = f"미라벨 이미지 {remaining:,}장"
        self.generation_hint_lbl.setText(hint)
        running = self.train_process.state() != QProcess.NotRunning
        action.setEnabled(not running and remaining > 0 and (detector or self.reference_count > 0))
        if not running:
            previous = self.checkpoint_cmb.currentData() == "previous"
            self.start_retrain_btn.setText("검출 모델 재학습" if previous else "검출 모델 학습")
            self.start_retrain_btn.setEnabled(
                bool(self.project_path and len(self.labels) >= 2 and self.reference_count)
            )

    def setup_training(self) -> None:
        """프로젝트 YAML과 독립된 학습 설정과 실행 프로세스를 준비한다."""
        self.train_process = QProcess(self)
        self.train_process.setWorkingDirectory(str(config.ROOT))
        self.train_process.setProcessChannelMode(QProcess.MergedChannels)
        self.train_process.readyReadStandardOutput.connect(self.read_training_log)
        self.train_process.finished.connect(self.training_finished)
        self.train_process.errorOccurred.connect(self.training_error)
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
                params = config.load_training_defaults(mode)
                if choices["model"].keys() - params["weights"].keys():
                    raise ValueError(f"{mode}의 모델별 가중치 설정을 확인하세요.")
                modes[mode] = params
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
        """선택한 모드의 학습 설정을 다음 학습 작업에 적용한다."""
        mode = self.training_mode_cmb.currentData()
        self.training_params = self.training_modes[mode]
        p = self.training_params
        self.training_mode_cmb.setToolTip(
            f"{p['epochs']} epochs · 최대 배치 크기 {p['batch_size']}"
        )

    def start_training(self) -> None:
        """라벨 스냅샷을 고정하고 별도 프로세스에서 학습하거나 실행을 중단한다."""
        process = self.train_process
        if process.state() != QProcess.NotRunning:
            if QMessageBox.question(self, "학습 중지", "진행 중인 학습을 중지할까요?") == QMessageBox.Yes:
                self.training_cancelled = True
                process.kill()
            return
        if not self.class_cmb.count() or len(self.labels) < 2 or not any(self.labels.values()):
            self.log("WARNING", "프로젝트와 라벨이 있는 이미지 2장 이상, 결함 박스가 필요합니다.")
            return
        if self.modified_images:
            self.log("WARNING", "변경한 라벨을 Ctrl+S로 저장한 뒤 학습을 시작하세요.")
            return
        folder = self.model_path_le.text().strip()
        if not folder:
            self.log("WARNING", "모델 저장 폴더를 선택하세요.")
            return
        size = self.model_cmb.currentData()
        source = self.checkpoint_cmb.currentData()
        checkpoint = None
        if source == "pretrained":
            checkpoint = config.ROOT / self.training_params["weights"][size]
        elif source in ("previous", "custom"):
            previous = source == "previous"
            selected, _ = QFileDialog.getOpenFileName(
                self, f"RT-DETRv4-{size} 시작 가중치 선택",
                folder if previous else str(config.MODEL),
                "학습 결과 (best_stg*.pth last.pth checkpoint*.pth)" if previous else "PyTorch (*.pth)"
            )
            if not selected:
                return
            checkpoint = Path(selected)
            if previous:
                try:
                    record = (checkpoint.parent / "job.json").read_text(encoding="utf-8")
                    prior = json.loads(record)
                    if prior["params"].get("model_size", "S") != size or prior["classes"] != self.class_names:
                        raise ValueError("이전 학습의 모델 크기와 클래스 구성을 확인하세요.")
                except (OSError, KeyError, AttributeError, TypeError, ValueError) as exc:
                    self.log("ERROR", f"이전 학습 정보 확인 실패 · {exc}")
                    return
        if checkpoint is not None and not checkpoint.is_file():
            self.log("ERROR", f"가중치 파일이 없습니다. {checkpoint}")
            return

        python = Path(sys.executable)
        if find_spec("torch") is None:
            python = Path(self.training_params.get("fallback_python", "")).expanduser()
            if not python.is_file():
                self.log("ERROR", "PyTorch가 설치된 환경에서 실행하세요.")
                return
        self.train_run = Path(folder).resolve() / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        job = {
            "project": str(self.project_path),
            "mode": self.training_mode_cmb.currentData(),
            "params": dict(self.training_params, model_size=size, imgsz=self.image_size_cmb.currentData()),
            "checkpoint_source": source,
            "checkpoint": str(checkpoint) if checkpoint is not None else None,
            "classes": self.class_names,
            "folder": str(self.image_paths[0].parent.resolve()),
            "images": {img.name: boxes for img, boxes in self.labels.items()},
        }
        try:
            self.train_run.mkdir(parents=True)
            with (self.train_run / "job.json").open("w", encoding="utf-8") as file:
                json.dump(job, file, ensure_ascii=False)
        except OSError as exc:
            self.log("ERROR", f"학습 폴더 생성 실패 · {exc}")
            return
        self.training_cancelled = False
        self.training_message = ""
        self.start_retrain_btn.setText("학습 중지")
        self._generation.currentWidget().setEnabled(False)
        self.work_state_lbl.setText("TRAINING")
        self.log("INFO", f"{job['mode']} 학습 준비 · {self.train_run}")
        process.start(
            str(python),
            ["-X", "utf8", "-u", "-m", "src.train.train_rtdetr", str(self.train_run)],
        )

    def read_training_log(self) -> None:
        """완성된 출력 줄에서 학습 진행률과 오류를 확인한다."""
        while self.train_process.canReadLine():
            line = bytes(self.train_process.readLine()).decode("utf-8", "replace").strip()
            if line:
                self.training_message = line
            if line.startswith("Training progress:"):
                self.log("INFO", line)

    def training_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.FailedToStart:
            self.update_labeling_panel()
            self.log("ERROR", self.train_process.errorString())

    def training_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self.read_training_log()
        self.find_trained_model()
        self.work_state_lbl.setText("IDLE")
        if self.training_cancelled:
            self.log("WARNING", "학습을 중지했습니다.")
        elif code or status != QProcess.NormalExit:
            self.log("ERROR", f"학습 실패 · {self.training_message}")
        else:
            self.log("INFO", f"학습 완료 · {self.train_run}")


    def show_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("라벨링 설정")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(
            "Ctrl+S   변경한 라벨 저장\n"
            "Ctrl+Z / Ctrl+Y   현재 이미지 실행 취소 / 다시 실행\n"
            "Ctrl+Enter   박스 없는 이미지를 정상으로 표시\n"
            "Page Up / Page Down   이전 / 다음 이미지\n"
            "Ctrl+F   파일명 검색      F5   재검색\n"
            "Ctrl+0   화면 맞춤      F11   전체 화면"
        ))
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()
        dialog.deleteLater()

    def closeEvent(self, event):
        if self.train_process.state() != QProcess.NotRunning:
            self.log("WARNING", "학습 중에는 학습을 먼저 중지한 뒤 종료하세요.")
            event.ignore()
            return
        if not self.confirm_changes():
            event.ignore()
            return
        super().closeEvent(event)
