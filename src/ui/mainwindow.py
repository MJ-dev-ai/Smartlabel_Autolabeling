"""라벨링 앱의 위젯과 동작을 연결하는 메인 창."""

import json
import logging
import pickle
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from html import escape
from itertools import chain
from math import ceil, isclose
from pathlib import Path

import torch
import yaml
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence, QShortcut, QStandardItem
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QMessageBox, QProgressDialog, QWidget,
)

from config import config
from src.core.dataset_bank import DatasetRecords
from src.core.autolabel_pipeline import AutolabelSequence, Prediction
from src.core.image_effects import ImageEffectSettings
from src.core.label_io import (
    Label,
    export_coco_json,
    export_mot,
    export_pascal_voc,
    export_yolo,
    load_labels,
    move_image_files,
    save_labels,
)
from src.core.logger import logger
from src.core.ui_worker import FolderWorker
from src.core.build_config import PROJECT_PARAMETERS, PROJECT_PATHS, RTDETRConfig, load_project, read_project, update_combos
from src.ui.main_ui import MainUI
from src.ui.workspace_shortcuts import WorkspaceShortcuts
from src.ui.settings import SettingsWindow


@dataclass(frozen=True)
class ReviewLabel:
    """검수 중 편집하는 라벨과 생성 모델의 원래 confidence입니다."""

    label: Label
    confidence: float | None


# ---------------------------------------------------------------------------
# 메인 창
# ---------------------------------------------------------------------------
class MainWindow(MainUI):
    step_requested = Signal(AutolabelSequence)
    inputs_changed = Signal()
    review_submitted = Signal()
    review_region_requested = Signal(QRectF)
    review_mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """라벨·검수·파일 목록 상태를 초기화하고 화면 동작을 연결한 뒤 기본 프로젝트를 엽니다."""
        super().__init__(parent)
        self.fullscreen_sc = QShortcut("F11", self, activated=self._toggle_fullscreen)
        self.escape_sc = QShortcut("Esc", self, activated=self._restore_window)

        self.dataset_version = 0
        self.bank_image_count = 0
        self.image_paths: list[Path] = []
        self.label_paths: dict[Path, Path] = {}
        self.labels: dict[Path, list[Label]] = {}
        self.track_ids: dict[Path, dict[int, int]] = {}
        self.current_image_index = -1
        self.modified_images: set[Path] = set()
        self.auto_labeled_images: set[Path] = set()
        self.final_review = False
        self.saved_labels = {}
        self.undo_history = {}
        self.redo_history = {}
        self.image_indices: list[int] = []
        self.current_position = 0
        self.totals = Counter()
        self.reference_count = 0
        self.predictions: dict[int, list[Prediction]] = {}
        self.prediction_count = 0
        self.prediction_source: str | None = None
        self.reviewing = False
        self.review_mode = "normal"
        self.anomaly_folder: Path | None = None
        self.anomaly_preview: Path | None = None
        self.grid_order = "column"
        self.grid_size = self.grid_size_spin.value()
        self.current_grid = 0
        self.current_label_id: int | None = None
        self.review_labels: dict[Path, list[ReviewLabel]] = {}
        self.review_candidates: dict[Path, dict[int, Prediction]] = {}
        self.review_thresholds: dict[Path, float] = {}
        self.review_status: dict[Path, str] = {}
        self.review_undo = {}
        self.review_redo = {}
        self.trained_model_path: Path | None = None
        self.model_selection_locked = False
        self.project_path: Path | None = None
        self.class_names: list[str] = []
        self.model_configs: dict[str, RTDETRConfig] = {}
        self.available_steps: frozenset[AutolabelSequence] = frozenset()
        self.path_settings = PROJECT_PATHS.copy()
        self.parameter_overrides = {}
        self._generation_confidence = 50
        self.image_effect_settings = ImageEffectSettings()
        self.file_filter_cmb.addItem("정상 (빈 TXT)")
        self.connect_ui()
        self._class_key_buffer = ""
        self._class_key_timer = QTimer(self)
        self._class_key_timer.setSingleShot(True)
        self._class_key_timer.setInterval(400)
        self._class_key_timer.timeout.connect(self._commit_class_key_buffer)
        self.shortcuts = WorkspaceShortcuts(
            self, (self.image_canvas, self.files_tv), (self.fullscreen_sc.key(), self.escape_sc.key()),
            navigation_widgets=(self.anomaly_panel.source_view, self.anomaly_panel.target_view),
            review_mode_buttons=tuple(self.review_mode_buttons.values()),
            review_controls=(self.grid_size_spin, self.open_settings_btn, self.class_settings_btn),
        )
        self.grid_size_spin.installEventFilter(self.shortcuts)
        self.grid_size_spin.lineEdit().installEventFilter(self.shortcuts)
        self.shortcuts.window_requested.connect(self.on_window_requested)
        self.shortcuts.navigation_requested.connect(self.on_navigation_requested)
        self.shortcuts.canvas_requested.connect(self.on_canvas_requested)
        self.shortcuts.class_requested.connect(self.on_class_requested)
        self.set_input_controls_enabled(True)
        self.confidence_slider.setValue(50)
        self.confidence_slider.setToolTip("RT-DETR 후보의 최소 신뢰도입니다. PET-DINO 초기 후보는 설정 창의 최소 신뢰도를 사용합니다.")
        self.iou_slider.setValue(45)
        self.model_path_le.setText(str(self.path_settings["runs"]))
        self.model_cmb.currentIndexChanged.connect(self.on_model_size_changed)
        self.browse_weights_btn.clicked.connect(self.choose_detector_weights)
        self.image_size_cmb.setToolTip("해상도가 높을수록 GPU 메모리 사용량이 늘어납니다.")
        self.filter_files()
        self.start_review_btn.setText("검수 시작")
        self.start_review_btn.setToolTip("후보가 있는 이미지를 편집하고 이미지별로 승인 또는 거절합니다.")
        self.on_open_project_btn(_project_yml=config.DEFAULT_PROJECT)

    def connect_ui(self) -> None:
        """버튼·단축키·파일 목록·캔버스 편집 시그널을 해당 작업을 처리하는 함수에 연결합니다."""
        self.image_canvas.pointer_moved.connect(self._show_pointer)
        self.review_mode_buttons = {
            "grid": self.grid_mode_btn, "label": self.label_mode_btn,
            "anomaly": self.anomaly_mode_btn,
        }
        for mode, button in self.review_mode_buttons.items():
            button.clicked.connect(lambda checked=False, mode=mode: self.set_mode(mode))
        self.anomaly_panel.folder_requested.connect(self.choose_anomaly_folder)
        self.anomaly_panel.image_selected.connect(self.show_anomaly_image)
        self.exit_review_mode_btn.clicked.connect(lambda: self.set_mode("normal"))
        self.class_cmb.currentIndexChanged.connect(
            lambda row: self.image_canvas.set_drawing_class(self.class_cmb.itemData(row) if row >= 0 else -1)
        )
        self.confidence_slider.valueChanged.connect(lambda: self.review("confidence"))
        self.open_project_btn.clicked.connect(self.on_open_project_btn)
        self.open_image_folder_btn.clicked.connect(self.on_open_image_folder_btn)
        self.open_label_folder_btn.clicked.connect(self.on_open_label_folder_btn)
        self.prev_image_btn.clicked.connect(
            lambda: self.show_image(self.image_indices[self.current_position - 1])
        )
        self.next_image_btn.clicked.connect(self.on_next_image_clicked)
        self.image_canvas.label_add_requested.connect(self.update_image_labels)
        self.image_canvas.label_delete_requested.connect(self.update_image_labels)
        self.image_canvas.label_updated.connect(self.update_image_labels)
        self.image_canvas.label_class_changed.connect(self.update_image_labels)
        editor = self.image_canvas
        overview = self.review_canvas
        editor.selection_changed.connect(overview.set_overview_selection)
        editor.selection_changed.connect(self.update_image_info)
        for signal in (editor.label_add_requested, editor.label_delete_requested,
                       editor.label_updated, editor.label_class_changed, editor.labels_changed):
            signal.connect(self.sync_overview_labels)
        self.review_region_requested.connect(overview.highlight_review_region)
        self.review_region_requested.connect(editor.fit_region)
        self.grid_size_spin.valueChanged.connect(self.set_grid_size)
        for canvas in (editor, overview):
            canvas.grid_size = self.grid_size
            self.review_mode_changed.connect(canvas.set_review_mode)
        self.review_canvas.grid_selected.connect(
            lambda point: self.move_review_region(self._point_to_grid(point))
        )

        self.contrast_slider.valueChanged.connect(self._sync_contrast_slider)
        self.contrast_spin.valueChanged.connect(self._sync_contrast_spin)
        self.brightness_slider.valueChanged.connect(self._sync_brightness_slider)
        self.brightness_spin.valueChanged.connect(self._sync_brightness_spin)
        self.clahe_slider.valueChanged.connect(self._sync_clahe_slider)
        self.clahe_spin.valueChanged.connect(self._sync_clahe_spin)
        for widget in (
            self.blur_x_chk, self.blur_x_spin,
            self.blur_y_chk, self.blur_y_spin,
            self.contrast_slider, self.contrast_spin,
            self.brightness_slider, self.brightness_spin,
            self.clahe_slider, self.clahe_spin, self.clahe_tile_spin,
            self.defect_enhance_chk, self.defect_kernel_spin,
            self.defect_filter_chk, self.mask_threshold_spin, self.mask_min_size_spin, self.cnr_filter_chk,
            self.cnr_mode_cmb, self.cnr_sensitivity_spin, self.cnr_margin_spin,
        ):
            if hasattr(widget, "toggled"):
                widget.toggled.connect(self.update_image_effect_settings)
            if hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self.update_image_effect_settings)
            if hasattr(widget, "currentIndexChanged"):
                widget.currentIndexChanged.connect(self.update_image_effect_settings)
        self.save_labels_btn.clicked.connect(self.save_changes)
        self.save_as_btn.clicked.connect(self.save_as)
        self.generate_initial_labels_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.PROMPT_GENERATE))
        self.start_auto_labeling_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.MODEL_GENERATE))
        self.finish_labeling_btn.clicked.connect(lambda: self.step_requested.emit(AutolabelSequence.FULL_LABELING))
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
        self.export_btn.clicked.connect(self.export_labels)

        # 세팅 창
        self.open_settings_btn.clicked.connect(lambda: self.open_settings())
        self.class_settings_btn.clicked.connect(lambda: self.open_settings("class"))

        # 눈금 버튼
        self.mm_ruler_btn.toggled.connect(self.image_canvas.set_ruler_visible)

    def log(self, level: str, msg: str, timestamp: str | None = None) -> None:
        """src/core/logger.py에서 선언한 로그 및 앱 하단 로그 바에 앱 로그를 기록합니다.

        Args:
            level (str): INFO, WARNING, ERROR 등 Python 로그 등급입니다.
            msg (str): 출력할 로그 메시지입니다.
            timestamp (str): datetime.now().strftime("%H:%M:%S") 형태로 입력합니다.
                             입력이 없을 경우 현재 시간을 기록합니다.
        """
        level = level.upper()
        timestamp = timestamp or datetime.now().strftime("%H:%M:%S")
        logger.log(logging.getLevelNamesMapping().get(level, logging.INFO), msg, stacklevel=2)
        self.log_message_lbl.setText(f"{timestamp} [{level}] {' '.join(msg.splitlines())}")
        self.log_message_lbl.setToolTip(msg)

    # ---------------------------------------------------------------------------
    # 프로젝트와 학습 설정
    # ---------------------------------------------------------------------------
    def on_open_project_btn(self, _project_yml: Path | None = None) -> None:
        """프로젝트 YAML을 선택하거나 전달받아 클래스·학습 선택지·모델 표시를 새 프로젝트에 맞게 바꿉니다."""
        if not _project_yml:
            selected, _ = QFileDialog.getOpenFileName(
                self, "프로젝트 열기", str(self.path_settings["projects"]), "YAML Files (*.yml *.yaml)"
            )
            if not selected:
                return
            _project_yml = Path(selected)
        project_yml = Path(_project_yml)
        try:
            project_name, class_names, combos, effects, settings = read_project(project_yml)
            parameters = PROJECT_PARAMETERS | settings.get("parameters", {})
            mm_per_pixel = parameters.get("mm_per_pixel")
            if mm_per_pixel is not None and (
                type(mm_per_pixel) not in (float, int) or not 0 < mm_per_pixel < float("inf")
            ):
                raise ValueError("labeling.mm_per_pixel은 양의 유한한 숫자여야 합니다.")
            limits = dict(inside_margin=(0, 100), outside_margin=(0, 100), zoom_factor=(1.01, 3),
                          grid_default=(1, 12), view_margin=(0, 512), review_margin=(0, 4096),
                          user_view_margin=(0, 512), user_confidence=(0, 1))
            for key, (low, high) in limits.items():
                value = parameters[key]
                types = (int, float) if isinstance(PROJECT_PARAMETERS[key], float) else (int,)
                if type(value) not in types or not low <= value <= high:
                    raise ValueError(f"settings.parameters.{key} 값을 확인하세요.")
            if type(parameters["interpolate"]) is not bool or parameters["grid_order"] not in ("row", "column"):
                raise ValueError("보간 또는 그리드 순서 설정을 확인하세요.")
            paths = PROJECT_PATHS.copy()
            for key, value in settings.get("paths", {}).items():
                if key in paths:
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"settings.paths.{key} 경로를 확인하세요.")
                    paths[key] = (project_yml.parent / value).resolve()
            shortcuts = settings.get("shortcuts", {}).copy()
            for old, new in (("delete_selected", "delete_selected_labels"),
                             ("delete_image_labels", "delete_all_labels"),
                             ("detete_image_labels", "delete_all_labels")):
                if old in shortcuts:
                    shortcuts.setdefault(new, shortcuts[old])
            bindings = {}
            for key, default in self.shortcuts.default_keys.items():
                values = shortcuts.get(key, default)
                if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
                    raise ValueError(f"settings.shortcuts.{key} 형식을 확인하세요.")
                bindings[key] = [QKeySequence.fromString(v, QKeySequence.PortableText) for v in values]
            self.shortcuts.validate_bindings(bindings)
            if combos or not self.model_cmb.count():
                self.setup_project_combos(combos)
            if paths["logs"] != logger.log_dir.parent:
                logger.set_directory(paths["logs"])
        except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
            self.log("ERROR", f"프로젝트 로드 실패 · {exc}")
            return

        self.shortcuts.apply_bindings(bindings)
        self.path_settings = paths
        self.model_path_le.setText(str(paths["runs"]))
        self.apply_workspace_parameters(parameters, reset_grid=True)
        self.image_canvas.mm_per_pixel = mm_per_pixel
        self.mm_ruler_btn.setEnabled(mm_per_pixel is not None)
        self.image_canvas.viewport().update()
        self.project_path = project_yml.resolve()
        self.apply_project_effects(effects)
        self.project_name_lbl.setText(project_name)
        self.project_name_lbl.setToolTip(str(project_yml))
        self.update_project_classes(class_names)
        self.step_requested.emit(AutolabelSequence.IDLE)
        self.select_trained_model()
        self.log("INFO", "프로젝트 로드 완료")

    def update_project_classes(self, class_names: list[str], selected: int = 0) -> None:
        """목록의 행 번호를 클래스 ID로 사용해 이름과 선택지를 갱신합니다."""
        self.class_names = class_names
        num_classes = len(class_names)
        self.class_cmb.clear()
        for class_id, name in enumerate(class_names):
            self.class_cmb.addItem(f"{class_id}: {name}", class_id)
        self.class_cmb.setCurrentIndex(selected)

        current_filter = self.file_filter_cmb.currentIndex()
        with QSignalBlocker(self.file_filter_cmb):
            self.file_filter_cmb.clear()
            self.file_filter_cmb.addItems(["전체 이미지", "라벨 있음", "라벨 없음", "정상 (빈 TXT)", *class_names])
            self.file_filter_cmb.setCurrentIndex(current_filter if 0 <= current_filter < self.file_filter_cmb.count() else 0)
        self.files_model.setColumnCount(2 + num_classes)
        self.files_model.setHorizontalHeaderLabels(["이미지명", "합계", *class_names])
        self.update_file_explorer()
        self.image_canvas.set_class_names(class_names)
        self.review_canvas.set_class_names(class_names)
        self.update_image_info()
        summary = ", ".join(class_names[:3])
        if num_classes > 3:
            summary += f" 외 {num_classes - 3}개"
        self.class_info_lbl.setText(f"클래스 {num_classes}개 · {summary}")
        self.class_info_lbl.setToolTip("\n".join(class_names))

    def _show_pointer(self, point: QPointF) -> None:
        """캔버스 포인터의 이미지 좌표를 상태 표시줄에 표시합니다."""
        if self.empty_image_lbl.isHidden() and self.image_canvas.sceneRect().contains(point):
            rgb = self.image_canvas.pointer_rgb
            color = "—" if rgb is None else f"{rgb[0]}, {rgb[1]}, {rgb[2]}"
            self.cursor_position_lbl.setText(
                f"X: {int(point.x())}    Y: {int(point.y())}    RGB: {color}"
            )

    def setup_project_combos(self, combos: dict) -> None:
        """프로젝트의 검출 모델 크기와 해상도를 구성합니다."""
        widgets = {"model": self.model_cmb, "image_size": self.image_size_cmb}
        combos = {k: v for k, v in combos.items() if k not in ("checkpoint", "training_mode")}
        if combos.keys() - widgets.keys():
            raise ValueError("프로젝트의 combos 항목을 확인하세요.")
        if "image_size" not in combos:
            combos = load_project(config.DEFAULT_PROJECT)[2] | combos
        combos.setdefault("model", {
            "default": "M",
            "options": {size: f"RT-DETRv4-{size}" for size in ("S", "M", "L")},
        })
        choices = update_combos(combos)
        model_choices = {
            name.removeprefix("RT-DETRv4-"): text for name, text in choices["model"].items()
        }
        if len(model_choices) != len(choices["model"]) or model_choices.keys() - {"S", "M", "L"}:
            raise ValueError("combos.model에는 RT-DETRv4-S, M, L 크기를 한 번씩만 지정하세요.")
        choices["model"] = model_choices
        self.model_configs = {
            size: RTDETRConfig.from_selection(model_size=size, imgsz=combos["image_size"]["default"])
            for size in choices["model"]
        }
        for key, combo in widgets.items():
            with QSignalBlocker(combo):
                combo.clear()
                for value, text in choices[key].items():
                    combo.addItem(text, value)
                default = combos[key]["default"]
                if key == "model":
                    default = default.removeprefix("RT-DETRv4-")
                combo.setCurrentIndex(combo.findData(default))
        self.on_model_size_changed()

    def on_model_size_changed(self) -> None:
        """크기를 직접 선택하면 해당 모델의 기본 가중치로 돌아갑니다."""
        self.trained_model_path = None
        self.trained_size = None
        self.refresh_model_selection()

    def choose_detector_weights(self) -> None:
        """프로젝트 클래스와 모델 구조가 일치하는 학습 체크포인트를 선택합니다."""
        name, _ = QFileDialog.getOpenFileName(
            self, "학습 모델 불러오기", str(self.path_settings["runs"]), "RT-DETRv4 (*.pth *.pt)"
        )
        if not name:
            return
        path = Path(name)
        try:
            state = torch.load(str(path), weights_only=True, map_location="cpu", mmap=True)
            cfg = state["config"]
            if cfg["classes"] != self.class_names:
                raise ValueError("모델의 클래스 이름 또는 순서가 프로젝트와 다릅니다.")
            backbone = cfg["student"]["backbone"]["name"]
            size = next((key for key, model in self.model_configs.items()
                         if model.student.backbone["name"] == backbone), None)
            if size is None or not state["model"] or "ema" not in state:
                raise ValueError("지원하는 RT-DETRv4 학습 체크포인트를 선택하세요.")
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            QMessageBox.warning(self, "학습 모델 불러오기", str(exc))
            return
        with QSignalBlocker(self.model_cmb):
            self.model_cmb.setCurrentIndex(self.model_cmb.findData(size))
        self.trained_size = size
        self.trained_model_path = path
        self.refresh_model_selection()
        self.inputs_changed.emit()

    def refresh_model_selection(self) -> None:
        size = self.model_cmb.currentData()
        if size is None:
            return
        path = self.trained_model_path or self.path_settings["models"] / f"RTv4-{size}-hgnet.pth"
        self.detector_weights_le.setText(path.name)
        self.detector_weights_le.setToolTip(str(path))
        self.update_labeling_panel()
        cfg = self.model_configs[size]
        steps = self.parameter_overrides.get("target_steps", config.TRAIN_TARGET_STEPS)
        epochs = self.parameter_overrides.get("max_epochs", config.TRAIN_MAX_EPOCHS)
        batch = self.parameter_overrides.get("batch_size", cfg.train.loader.batch_size)
        self.model_cmb.setToolTip(
            f"목표 {steps}회 업데이트 · 최대 {epochs} epochs · 배치 {batch}"
        )

    def apply_workspace_parameters(self, settings: dict, *, reset_grid: bool = False) -> None:
        previous_grid = self.parameter_overrides.get("grid_default", PROJECT_PARAMETERS["grid_default"])
        previous_order = self.grid_order
        self.grid_order = settings["grid_order"]
        for key, default in PROJECT_PARAMETERS.items():
            if settings[key] == default or key == "grid_order":
                self.parameter_overrides.pop(key, None)
            else:
                self.parameter_overrides[key] = settings[key]
        for canvas in (self.image_canvas, self.review_canvas):
            canvas.set_interaction_settings(settings["inside_margin"], settings["outside_margin"],
                                            settings["zoom_factor"], settings["interpolate"])
        self.image_canvas.set_view_margin(settings["view_margin"])
        if reset_grid or settings["grid_default"] != previous_grid:
            self.grid_size_spin.setValue(settings["grid_default"])
        if self.review_mode == "grid" and self.grid_order != previous_order:
            self.move_review_region(self.current_grid)
        elif self.review_mode == "label":
            self.move_review_label(0)

    def open_settings(self, item: str | None = None) -> None:
        """프로젝트 작업 설정과 현재 세션의 모델 파라미터를 편집합니다."""
        cfg = self.model_configs.get(self.model_cmb.currentData())
        if cfg is None:
            cfg = RTDETRConfig.from_selection()
        base = dict(
            **PROJECT_PARAMETERS, prompt_margin=0, imgsz=self.image_size_cmb.currentData(),
            model_size=self.model_cmb.currentData(),
            initial_ratio=config.INITIAL_LABEL_RATIO, prompt_confidence=config.PET_DINO_CONFIDENCE,
            validation_ratio=cfg.runtime.validation_ratio, batch_size=cfg.train.loader.batch_size,
            lr=cfg.optimizer["lr"], backbone_lr=next(g["lr"] for g in cfg.common.optimizer_groups if "lr" in g),
            retrain_ratio=config.RETRAIN_LR_RATIO, target_steps=config.TRAIN_TARGET_STEPS,
            max_epochs=config.TRAIN_MAX_EPOCHS, validation_freq=cfg.runtime.validation_freq,
            checkpoint_freq=cfg.runtime.checkpoint_freq,
        )
        dialog = SettingsWindow(self, base | self.parameter_overrides | {"grid_order": self.grid_order}, item=item)
        try:
            if dialog.exec():
                self.apply_settings(dialog, base)
        finally:
            dialog.deleteLater()

    def apply_settings(self, dialog: SettingsWindow, base: dict) -> None:
        """확정한 경로, 클래스, 작업 및 모델 설정을 메인 창에 반영합니다."""
        runs_changed = self.path_settings["runs"] != dialog.paths["runs"]
        self.path_settings.update(dialog.paths)
        if runs_changed:
            self.model_path_le.setText(str(self.path_settings["runs"]))
            if not self.model_selection_locked:
                self.select_trained_model()
        settings = dialog.parameters.copy()
        self.set_theme(settings.pop("theme"))
        model_index = self.model_cmb.findData(settings.pop("model_size"))
        if model_index >= 0 and not self.model_selection_locked:
            self.model_cmb.setCurrentIndex(model_index)
        resolution = self.image_size_cmb.findData(settings.pop("imgsz"))
        if resolution >= 0:
            self.image_size_cmb.setCurrentIndex(resolution)
        self.parameter_overrides.update({key: value for key, value in settings.items()
                                         if key not in PROJECT_PARAMETERS and value != base[key]})
        for key in settings:
            if key not in PROJECT_PARAMETERS and settings[key] == base[key]:
                self.parameter_overrides.pop(key, None)
        self.apply_workspace_parameters(settings)
        if self.class_names != dialog.class_names:
            self.update_project_classes(dialog.class_names, self.class_cmb.currentData() or 0)
            self.set_predictions([], -1)
            self.select_trained_model()
            self.step_requested.emit(AutolabelSequence.IDLE)
            self.inputs_changed.emit()
        self.refresh_model_selection()

    # ---------------------------------------------------------------------------
    # 이미지 표시 효과
    # ---------------------------------------------------------------------------
    def apply_project_effects(self, effects: dict) -> None:
        """프로젝트 YAML의 effects 설정을 화질 보정 UI와 상태 객체에 반영합니다."""
        blur = effects.get("blur", {})
        clahe = effects.get("clahe", {})
        directional_edge = effects.get("directional_edge", {})
        bbox_mask = effects.get("bbox_mask", {})
        cnr = effects.get("cnr", {})
        sections = (blur, clahe, directional_edge, bbox_mask, cnr)
        if not all(isinstance(section, dict) for section in sections):
            raise ValueError("effects 하위 설정은 매핑이어야 합니다.")

        widgets = (
            self.blur_x_chk, self.blur_x_spin, self.blur_y_chk, self.blur_y_spin,
            self.contrast_slider, self.contrast_spin,
            self.brightness_slider, self.brightness_spin,
            self.clahe_slider, self.clahe_spin, self.clahe_tile_spin,
            self.defect_enhance_chk, self.defect_kernel_spin,
            self.defect_filter_chk, self.mask_threshold_spin, self.mask_min_size_spin,
            self.cnr_filter_chk, self.cnr_mode_cmb,
            self.cnr_sensitivity_spin, self.cnr_margin_spin,
        )
        for widget in widgets:
            widget.blockSignals(True)
        try:
            contrast = float(effects.get("contrast", 1.0))
            brightness = int(effects.get("brightness", 0))
            clahe_clip = float(clahe.get("enabled", False)) * float(
                clahe.get("clip", 0.0)
            )
            self.blur_x_chk.setChecked(bool(blur.get("x_enabled", False)))
            self.blur_x_spin.setValue(int(blur.get("x", self.blur_x_spin.value())))
            self.blur_y_chk.setChecked(bool(blur.get("y_enabled", False)))
            self.blur_y_spin.setValue(int(blur.get("y", self.blur_y_spin.value())))
            self.contrast_spin.setValue(contrast)
            self.contrast_slider.setValue(round(contrast * 100))
            self.brightness_spin.setValue(brightness)
            self.brightness_slider.setValue(brightness)
            self.clahe_spin.setValue(clahe_clip)
            self.clahe_slider.setValue(round(clahe_clip * 10))
            self.clahe_tile_spin.setValue(int(clahe.get("clahe_tile", 8)))
            self.defect_enhance_chk.setChecked(bool(directional_edge.get("enabled", False)))
            self.defect_kernel_spin.setValue(int(directional_edge.get("kernel", 3)))
            self.defect_filter_chk.setChecked(bool(bbox_mask.get("enabled", False)))
            self.mask_threshold_spin.setValue(int(bbox_mask.get("threshold", 24)))
            self.mask_min_size_spin.setValue(int(bbox_mask.get("min_size", 3)))
            self.mask_threshold_spin.setEnabled(self.defect_filter_chk.isChecked())
            self.mask_min_size_spin.setEnabled(self.defect_filter_chk.isChecked())
            self.cnr_filter_chk.setChecked(bool(cnr.get("enabled", False)))
            self.cnr_mode_cmb.setCurrentIndex(
                0 if cnr.get("mode", "colormap") == "colormap" else 1
            )
            self.cnr_sensitivity_spin.setValue(float(cnr.get("sensitivity", 1.0)))
            self.cnr_margin_spin.setValue(int(cnr.get("margin", 5)))
        finally:
            for widget in widgets:
                widget.blockSignals(False)

        self.blur_x_spin.setEnabled(self.blur_x_chk.isChecked())
        self.blur_y_spin.setEnabled(self.blur_y_chk.isChecked())
        self.cnr_mode_cmb.setEnabled(self.cnr_filter_chk.isChecked())
        self.cnr_sensitivity_spin.setEnabled(self.cnr_filter_chk.isChecked())
        self.cnr_margin_spin.setEnabled(
            self.cnr_filter_chk.isChecked() and self.cnr_mode_cmb.currentIndex() == 1
        )
        self.image_effect_settings = ImageEffectSettings(
            blur_x=self.blur_x_spin.value() if self.blur_x_chk.isChecked() else 0,
            blur_y=self.blur_y_spin.value() if self.blur_y_chk.isChecked() else 0,
            contrast=self.contrast_spin.value(),
            brightness=self.brightness_spin.value(),
            clahe_clip=self.clahe_spin.value(),
            clahe_tile=self.clahe_tile_spin.value(),
            defect_enhance=self.defect_enhance_chk.isChecked(),
            defect_kernel_size=self.defect_kernel_spin.value(),
            defect_filter=self.defect_filter_chk.isChecked(),
            defect_filter_threshold=self.mask_threshold_spin.value(),
            defect_filter_min_size=self.mask_min_size_spin.value(),
            cnr_pixel=self.cnr_filter_chk.isChecked(),
            cnr_mode=self.cnr_mode_cmb.currentData() or (
                "colormap" if self.cnr_mode_cmb.currentIndex() == 0 else "threshold"
            ),
            cnr_sensitivity=self.cnr_sensitivity_spin.value(),
            cnr_margin=self.cnr_margin_spin.value(),
        )
        self.image_canvas.set_image_effect_settings(self.image_effect_settings)

    def update_image_effect_settings(self, *_args) -> None:
        """현재 이미지 효과 UI 값을 캔버스의 표시 설정에 반영합니다."""
        self.blur_x_spin.setEnabled(self.blur_x_chk.isChecked())
        self.blur_y_spin.setEnabled(self.blur_y_chk.isChecked())
        self.cnr_mode_cmb.setEnabled(self.cnr_filter_chk.isChecked())
        self.cnr_sensitivity_spin.setEnabled(self.cnr_filter_chk.isChecked())
        self.cnr_margin_spin.setEnabled(
            self.cnr_filter_chk.isChecked()
            and self.cnr_mode_cmb.currentIndex() == 1
        )

        self.image_effect_settings = ImageEffectSettings(
            blur_x=self.blur_x_spin.value() if self.blur_x_chk.isChecked() else 0,
            blur_y=self.blur_y_spin.value() if self.blur_y_chk.isChecked() else 0,
            contrast=self.contrast_spin.value(),
            brightness=self.brightness_spin.value(),
            clahe_clip=self.clahe_spin.value(),
            clahe_tile=self.clahe_tile_spin.value(),
            defect_enhance=self.defect_enhance_chk.isChecked(),
            defect_kernel_size=self.defect_kernel_spin.value(),
            defect_filter=self.defect_filter_chk.isChecked(),
            defect_filter_threshold=self.mask_threshold_spin.value(),
            defect_filter_min_size=self.mask_min_size_spin.value(),
            cnr_pixel=self.cnr_filter_chk.isChecked(),
            cnr_mode=self.cnr_mode_cmb.currentData() or (
                "colormap" if self.cnr_mode_cmb.currentIndex() == 0 else "threshold"
            ),
            cnr_sensitivity=self.cnr_sensitivity_spin.value(),
            cnr_margin=self.cnr_margin_spin.value(),
        )
        self.image_canvas.set_image_effect_settings(self.image_effect_settings)

    def _sync_contrast_slider(self, value: int) -> None:
        with QSignalBlocker(self.contrast_spin):
            self.contrast_spin.setValue(value / 100.0)

    def _sync_contrast_spin(self, value: float) -> None:
        with QSignalBlocker(self.contrast_slider):
            self.contrast_slider.setValue(round(value * 100))

    def _sync_brightness_slider(self, value: int) -> None:
        with QSignalBlocker(self.brightness_spin):
            self.brightness_spin.setValue(value)

    def _sync_brightness_spin(self, value: int) -> None:
        with QSignalBlocker(self.brightness_slider):
            self.brightness_slider.setValue(value)

    def _sync_clahe_slider(self, value: int) -> None:
        with QSignalBlocker(self.clahe_spin):
            self.clahe_spin.setValue(value / 10.0)

    def _sync_clahe_spin(self, value: float) -> None:
        with QSignalBlocker(self.clahe_slider):
            self.clahe_slider.setValue(round(value * 10))

    # ---------------------------------------------------------------------------
    # 이미지·라벨 폴더
    # ---------------------------------------------------------------------------
    def on_open_image_folder_btn(self):
        """이미지 폴더 선택 창을 열고 현재 형식의 라벨을 함께 불러옵니다."""
        image_path = self.image_path_le.text()
        start_path = Path(image_path).parent if image_path else self.path_settings["images"]
        folder = QFileDialog.getExistingDirectory(self, "이미지 폴더 선택", str(start_path))
        if folder:
            self.load_folder(Path(folder), Path(folder), label_format=self.export_format_cmb.currentText())

    def on_open_label_folder_btn(self):
        """현재 형식에 맞는 라벨 폴더 또는 파일을 선택해 이미지를 갱신합니다."""
        if not self.image_paths:
            return
        image_dir = Path(self.image_path_le.text())
        start_path = Path(self.label_path_le.text()).parent
        label_format = self.export_format_cmb.currentText()
        if "COCO" in label_format or "MOT" in label_format:
            label_file, _ = QFileDialog.getOpenFileName(
                self,
                "라벨 파일 선택",
                str(start_path),
                "JSON/TXT Files (*.json *.txt)",
            )
            if label_file:
                self.load_folder(
                    image_dir,
                    Path(label_file),
                    labels_only=True,
                    label_format=label_format,
                )
            return

        folder = QFileDialog.getExistingDirectory(self, "라벨 폴더 선택", str(start_path))
        if folder:
            self.load_folder(
                image_dir,
                Path(folder),
                labels_only=True,
                label_format=label_format,
            )

    def rescan_files(self):
        """현재 이미지·라벨 폴더를 다시 읽어 파일 목록과 라벨을 갱신합니다."""
        if self.image_path_le.text():
            self.load_folder(
                Path(self.image_path_le.text()),
                Path(self.label_path_le.text()),
                label_format=self.export_format_cmb.currentText(),
            )

    def load_folder(self, image_dir, label_dir, labels_only=False, label_format=None):
        """이미지와 선택 형식의 라벨을 읽어 현재 작업 데이터와 파일 목록을 교체합니다.

        미저장 변경 처리 후 별도 스레드에서 읽고 진행 창을 표시합니다.
        읽기에 성공한 경우에만 라벨·편집 이력을 교체하고 파이프라인 초기화를 요청합니다."""
        if not self.confirm_changes():
            return
        selected = self.image_paths[self.current_image_index] if self.current_image_index >= 0 else None

        label_format = label_format or self.export_format_cmb.currentText()
        class_names = [f"{i}: {name}" for i, name in enumerate(self.class_names)]
        worker = FolderWorker(
            image_dir,
            label_dir,
            self.image_paths if labels_only else None,
            label_format=label_format,
            class_names=class_names,
        )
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

        if self.image_path_le.text() != str(image_dir):
            self.anomaly_folder = None
        self.anomaly_preview = None
        self.image_paths = worker.images
        for canvas in (self.image_canvas, self.review_canvas):
            canvas.clear_image()
            canvas.image_paths = self.image_paths
        self.image_info_lbl.clear()
        self.autolabel_status_lbl.setText(
            "참조 라벨을 준비해 주세요." if self.image_paths else "이미지 폴더를 열어주세요."
        )
        self.label_paths = worker.paths
        self.labels = worker.labels
        self.track_ids = worker.track_ids
        self.reference_count = sum(map(len, self.labels.values()))
        # 편집 시 전체 박스 목록을 교체하므로 저장 기준은 얕은 복사로 유지합니다.
        self.saved_labels = self.labels.copy()
        self.modified_images.clear()
        self.auto_labeled_images.clear()
        self.final_review = False
        self.undo_history.clear()
        self.redo_history.clear()
        self.current_image_index = -1
        self.image_path_le.setText(str(image_dir))
        self.label_path_le.setText(str(label_dir))
        self.set_input_controls_enabled(True)
        self.step_requested.emit(AutolabelSequence.IDLE)
        self.inputs_changed.emit()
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
        """프로젝트·폴더 선택, 후보 필터, 학습 설정과 재검색 조작의 사용 가능 여부를 바꿉니다."""
        self.open_settings_btn.setEnabled(enabled and not self.reviewing)
        self.class_settings_btn.setEnabled(enabled and not self.reviewing)
        self.candidate_filter_wgt.setEnabled(enabled)
        for widget in (self.training_settings_wgt, self.open_project_btn,
                       self.open_image_folder_btn, self.explorer_image_folder_btn):
            widget.setEnabled(enabled)
        self.rescan_files_btn.setEnabled(enabled and bool(self.image_path_le.text()))
        self.open_label_folder_btn.setEnabled(enabled and bool(self.image_paths))
        self.explorer_label_folder_btn.setEnabled(enabled and bool(self.image_paths))
        self.export_format_cmb.setEnabled(enabled)
        self.export_btn.setEnabled(enabled)

    # ---------------------------------------------------------------------------
    # 파일 목록과 필터
    # ---------------------------------------------------------------------------
    def update_file_explorer(self):
        """현재 이미지 목록으로 파일 표와 합계 행을 다시 만들고 검색·필터 조건을 적용합니다."""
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

    def update_file_row(self, row):
        """파일 목록의 한 행에 라벨 수·미저장 표시·상태 설명을 쓰고 클래스별 라벨 수를 반환합니다."""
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
        if img in self.auto_labeled_images:
            state = f"자동 라벨 {len(labels)}개" if labels else "자동 검출 없음"
        if self.reviewing:
            state = f"{self.review_status.get(img, '미검수')} · 표시 후보 {len(labels)}개"
        name.setToolTip(f"{img}\n{state}")
        self.files_model.item(row, 1).setText(str(len(labels)))
        for cls in range(self.class_cmb.count()):
            self.files_model.item(row, cls + 2).setText(str(counts[cls]))
        return counts

    def update_file_row_visibility(self, row, before, counts):
        """필터 조건에 맞춰 행 표시 여부와 표시된 라벨의 합계를 갱신합니다."""
        visible = not self.files_tv.isRowHidden(row)
        match = self.matches_filter(self.image_paths[row])
        if visible:
            self.totals.subtract(before)
        if match:
            self.totals.update(counts)
        if visible != match:
            self.files_tv.setRowHidden(row, not match)
            if match:
                self.image_indices.insert(bisect_left(self.image_indices, row), row)
            else:
                self.image_indices.remove(row)

    def filter_files(self):
        # 행 번호는 원본 이미지 인덱스와 일치하도록 유지합니다.
        """검색어와 필터 조건에 맞는 이미지 행만 표시하고 표시 목록과 라벨 합계를 다시 계산합니다."""
        self.file_query = self.file_search_le.text().strip().casefold()
        self.filter_mode = self.file_filter_cmb.currentIndex()
        self.image_indices = []
        self.totals.clear()
        for row, img in enumerate(self.image_paths):
            match = img in self.review_labels if self.reviewing else self.matches_filter(img)
            self.files_tv.setRowHidden(row, not match)
            if match:
                self.image_indices.append(row)
                self.totals.update(self.update_file_row(row))
        self.update_totals()
        if self.review_mode == "anomaly":
            self.refresh_anomaly_panel()
        if not self.reviewing and self.review_mode != "normal" and self.current_image_index not in self.image_indices:
            if self.image_indices:
                self.show_image(self.image_indices[0])
                return
            self.current_image_index = -1
            self.current_grid = 0
            self.current_label_id = None
            self.image_canvas.clear_image()
            self.review_canvas.clear_image()
            self.image_info_lbl.clear()
        self.update_navigation()

    def matches_filter(self, img):
        """이미지 이름과 라벨 상태가 현재 검색어·필터 조건에 맞는지 반환합니다."""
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
        """표시 중인 이미지의 클래스별 라벨 수를 합계 행과 파일 목록 요약에 표시합니다."""
        row = len(self.image_paths)
        total = self.totals.total()
        if self.files_model.rowCount() > row:
            self.files_model.item(row, 1).setText(str(total))
            for cls in range(self.class_cmb.count()):
                self.files_model.item(row, cls + 2).setText(str(self.totals[cls]))
        self.file_totals_lbl.setText(
            f"검수 이미지 {len(self.image_indices)}장    표시 후보 {total}개" if self.reviewing else
            f"표시 {len(self.image_indices)} / {row}장    표시 라벨 {total}개"
        )

    # ---------------------------------------------------------------------------
    # 이미지 표시와 탐색
    # ---------------------------------------------------------------------------
    def show_image(self, idx: int, *, review_label_id: int | None = None, refresh: bool = False):
        """이미지를 전환합니다. 검수 전환 시 refresh로 같은 이미지의 라벨도 갱신합니다."""
        if not 0 <= idx < len(self.image_paths) or (idx == self.current_image_index and not refresh and self.anomaly_preview is None):
            return
        img = self.image_paths[idx]
        if self.reviewing and img not in self.review_labels:
            return
        try:
            labels = ([record.label for record in self.review_labels[img]]
                      if self.reviewing else self.labels.get(img, []))
            self.image_canvas.display_image(
                idx, labels, fit_to_view=True,
                candidate_ids=self.review_candidates[img] if self.reviewing else (),
            )
            self.image_canvas.display_predictions(self._predictions_for_image(idx))
        except (OSError, RuntimeError, ValueError) as exc:
            self.log("ERROR", str(exc))
            self.update_navigation()
            return
        if idx != self.current_image_index:
            self.current_grid = 0
            self.current_label_id = review_label_id
        self.current_image_index = idx
        self.update_image_info(len(labels))
        if not self.review_canvas.isHidden():
            self.show_review_overview()
        if self.reviewing:
            threshold = self.review_thresholds[img]
            with QSignalBlocker(self.confidence_slider):
                self.confidence_slider.setValue(round(threshold * 100))
            self.confidence_value_lbl.setText(f"{threshold:.2f}")
            self.review("confidence")
        else:
            self.update_navigation()

    @Slot()
    def update_image_info(self, box_count: int | None = None) -> None:
        """이미지 정보와 선택 라벨의 원본 픽셀 중심·크기를 표시합니다."""
        idx = self.current_image_index
        if box_count is not None and 0 <= idx < len(self.image_paths):
            self.image_info_lbl.setText(
                f'<span style="font-size: 12pt">{escape(self.image_paths[idx].name)}</span>'
                f'<br><b style="font-size: 16pt">Boxes {box_count}</b>'
            )
        count = len(self.image_canvas.selected_label_ids)
        summary = f"선택 라벨 {count}개"
        center_text, size_text = "Center: —", "Size: —"
        if count == 1:
            _, class_id, (x, y, w, h) = self.image_canvas.get_labels(selected_only=True)[0]
            name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(class_id)
            summary += f" · {name}"
            center_text = f"Center: {x + w / 2:.0f}, {y + h / 2:.0f} px"
            size_text = f"Size: {w:.0f} × {h:.0f} px"
        self.selected_label_info_lbl.setText(summary)
        self.selected_label_center_lbl.setText(center_text)
        self.selected_label_size_lbl.setText(size_text)

    def update_navigation(self):
        """현재 이미지 번호, 이동·저장 버튼, 미저장 수와 검수 완료·승인·거절 수를 갱신합니다."""
        idx = self.current_image_index
        indices = self.image_indices
        pos = bisect_left(indices, idx)
        self.current_position = pos
        present = pos < len(indices) and indices[pos] == idx
        self.image_position_lbl.setText(f"{pos + 1 if present else 0} / {len(indices)}")
        self.prev_image_btn.setEnabled(pos > 0)
        self.next_image_btn.setEnabled(pos + int(present) < len(indices))
        if self.reviewing:
            if not present:
                return
            counts = Counter(self.review_status.values())
            status = self.review_status.get(self.image_paths[idx], "미검수")
            self.review_status_lbl.setText(
                f"현재 {pos + 1} / {len(self.image_indices)} · {status}  |  "
                f"검수 완료 {len(self.review_status)} / {len(self.image_indices)} · "
                f"승인 {counts['승인']} · 거절 {counts['거절']} · "
                f"미검수 {len(self.image_indices) - len(self.review_status)}"
            )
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
        self.save_labels_btn.setEnabled(bool(self.modified_images))
        self.save_as_btn.setEnabled(bool(self.labels))
        self.update_labeling_panel()
        summary = f"이미지 {count}장" if count else "이미지 없음"
        self.image_summary_lbl.setText(f"{summary}    ·    미저장 {len(self.modified_images)}장")
        if idx >= 0 and not self.files_tv.isRowHidden(idx):
            self.files_tv.selectRow(idx)
            self.files_tv.scrollTo(self.files_model.index(idx, 0))
        else:
            self.files_tv.clearSelection()

    def on_next_image_clicked(self) -> None:
        pos = self.current_position
        # 필터가 현재 이미지를 숨긴 경우 pos는 바로 다음 이미지의 위치입니다.
        if self.image_indices[pos] == self.current_image_index:
            pos += 1
        self.show_image(self.image_indices[pos])

    # ---------------------------------------------------------------------------
    # 단축키 동작
    # ---------------------------------------------------------------------------
    @Slot(str)
    def on_window_requested(self, command: str) -> None:
        if self.anomaly_preview and command in ("undo", "redo", "mark_normal"):
            return
        match command:
            case "save":
                self.save_labels_btn.click()
            case "save_as":
                self.save_as_btn.click()
            case "rescan":
                self.rescan_files_btn.click()
            case "undo":
                self.restore_edit(self.undo_history, self.redo_history)
            case "redo":
                self.restore_edit(self.redo_history, self.undo_history)
            case "mark_normal":
                self.mark_normal()
            case "focus_search":
                self.file_search_le.setFocus()
            case "fit_image":
                self.fit_image_btn.click()

    @Slot(str, int)
    def on_navigation_requested(self, target: str, value: int) -> None:
        if target == "horizontal":
            if self.review_mode == "anomaly":
                self.move_anomaly_images(to_target=value > 0)
            else:
                self.on_canvas_requested("zoom" if value > 0 else "fit_region", value)
            return
        if target == "image":
            (self.next_image_btn if value > 0 else self.prev_image_btn).click()
            return
        if self.reviewing and not self.review_wgt.isEnabled():
            return
        if target == "endpoint":
            if self.image_indices:
                self.show_image(self.image_indices[value])
        elif target == "by_mode":
            if self.review_mode == "anomaly":
                (self.next_image_btn if value > 0 else self.prev_image_btn).click()
            elif self.review_mode == "grid":
                index = self.current_grid + value
                count = self.grid_size ** 2
                if not 0 <= index < count:
                    previous = self.current_image_index
                    (self.next_image_btn if value > 0 else self.prev_image_btn).click()
                    if self.current_image_index == previous:
                        return
                    index = 0 if value > 0 else count - 1
                self.move_review_region(index)
            elif self.review_mode == "label":
                self.move_review_label(value)
            else:
                self.select_relative_label(value)

    @Slot(str, int)
    def on_canvas_requested(self, operation: str, value: int) -> None:
        if self.review_mode == "anomaly" and operation not in ("zoom", "fit_region"):
            return
        canvas = self.display_canvas
        match operation:
            case "fit_region":
                if canvas.isEnabled():
                    canvas.fit_region(canvas.fit_rect)
            case "zoom":
                if value > 0:
                    canvas.zoom_in()
                else:
                    canvas.zoom_out()
            case "extend_height":
                canvas.extend_selected_to_image_height()
            case "delete_selected_labels":
                canvas.delete_labels(canvas.selected_label_ids)
            case "delete_all_labels":
                if not canvas.isEnabled() or canvas.is_overview:
                    return
                label_ids = [label_id for label_id, _, _ in canvas.get_labels()]
                if label_ids and QMessageBox.question(
                    self, "라벨 전체 삭제", f"현재 이미지의 라벨 박스 {len(label_ids)}개를 모두 삭제할까요?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                ) == QMessageBox.Yes:
                    canvas.delete_labels(label_ids)
            case "width" | "height":
                canvas.resize_selected_labels(value, vertical=operation == "height")

    @Slot(str, int)
    def on_class_requested(self, target: str, value: int) -> None:
        if self.review_mode == "anomaly":
            return
        if target == "digit":
            self._handle_class_digit(value)
        elif target == "drawing" and self.class_cmb.isEnabled() and 0 <= value < self.class_cmb.count():
            self.class_cmb.setCurrentIndex(self.class_cmb.findData(value))

    def _handle_class_digit(self, digit: int) -> None:
        """숫자 키를 한 자리 또는 두 자리 클래스 ID로 조합합니다."""
        max_class_id = min(30, self.class_cmb.count() - 1)
        if max_class_id < 0:
            return

        if self._class_key_buffer:
            candidate = int(self._class_key_buffer + str(digit))
            previous = int(self._class_key_buffer)
            self._class_key_buffer = ""
            self._class_key_timer.stop()

            if candidate <= max_class_id:
                self.image_canvas.change_selected_label_classes(candidate)
            elif previous <= max_class_id:
                self.image_canvas.change_selected_label_classes(previous)
            return

        can_start_two_digit = any(
            10 <= class_id <= max_class_id
            and str(class_id).startswith(str(digit))
            for class_id in range(10, max_class_id + 1)
        )
        if can_start_two_digit:
            self._class_key_buffer = str(digit)
            self._class_key_timer.start()
        elif digit <= max_class_id:
            self.image_canvas.change_selected_label_classes(digit)

    def _commit_class_key_buffer(self) -> None:
        """두 번째 숫자가 없으면 대기 중인 한 자리 클래스 ID를 적용합니다."""
        if not self._class_key_buffer:
            return

        class_id = int(self._class_key_buffer)
        self._class_key_buffer = ""
        self._class_key_timer.stop()
        if 0 <= class_id < self.class_cmb.count():
            self.image_canvas.change_selected_label_classes(class_id)

    # ---------------------------------------------------------------------------
    # 검수 화면과 영역 이동
    # ---------------------------------------------------------------------------
    @Slot(str)
    def set_mode(self, mode: str) -> None:
        """검수 모드와 선택 버튼을 맞추고 캔버스에 전달할 모드를 알립니다."""
        if mode == "normal":
            group = self.review_mode_group
            checked = group.checkedButton()
            if checked is not None:
                group.setExclusive(False)
                checked.setChecked(False)
                group.setExclusive(True)
        else:
            self.review_mode_buttons[mode].setChecked(True)
        if self.anomaly_preview is not None:
            self.update_image_info(len(self.image_canvas.get_labels()))
        self.exit_review_mode_btn.setEnabled(mode != "normal")
        self.review_mode = mode
        self.review_mode_changed.emit(mode)
        self.anomaly_preview = None
        self.review_canvas.image_paths = self.image_paths
        self.review_canvas.setVisible(mode != "normal")
        self.image_canvas.setVisible(mode != "anomaly")
        self.mm_ruler_btn.setVisible(mode != "anomaly" and 0 <= self.current_image_index < len(self.image_paths))
        self.anomaly_panel.setVisible(mode == "anomaly")
        self.canvas_wgt.layout().activate()
        self.image_canvas.fit_rect = self.image_canvas._image_item.boundingRect()
        if mode in ("grid", "label"):
            self.current_grid = 0
            self.current_label_id = None
            self.show_review_overview()
        elif mode == "anomaly":
            self.refresh_anomaly_panel()
            self.show_review_overview()
            self.anomaly_panel.source_view.setFocus()
        elif mode == "normal":
            self.image_canvas.fit_region(self.image_canvas.fit_rect)
            self.image_canvas.setFocus()

    @Slot(int)
    def set_grid_size(self, size: int) -> None:
        """검수 격자를 갱신하고 그리드 검수 중이면 첫 칸을 표시합니다."""
        self.grid_size = size
        self.review_canvas.grid_size = self.image_canvas.grid_size = size
        if self.review_mode == "grid":
            self.move_review_region(0)

    def show_review_overview(self) -> None:
        """현재 이미지와 라벨을 전체뷰에 맞추고 검수 영역을 표시합니다."""
        self.anomaly_preview = None
        self.review_canvas.image_paths = self.image_paths
        if not 0 <= self.current_image_index < len(self.image_paths):
            self.review_canvas.clear_image()
            self.image_info_lbl.clear()
            return
        self.update_image_info(len(self.image_canvas.get_labels()))
        if self.review_mode == "anomaly":
            self.anomaly_panel.highlight_source(self.image_paths[self.current_image_index])
        labels = self.image_canvas.get_labels()
        self.review_canvas.display_image(
            self.current_image_index, labels, fit_to_view=True
        )
        self.review_canvas.display_predictions(self._predictions_for_image(self.current_image_index))
        if self.review_mode == "grid":
            self.move_review_region(self.current_grid)
        elif self.review_mode == "label":
            self.move_review_label(0)

    @Slot(list)
    def sync_overview_labels(self, labels: list[Label]) -> None:
        """편집한 박스 수를 표시하고 검수 캔버스가 열려 있으면 라벨을 동기화합니다."""
        self.update_image_info(len(labels))
        if not self.review_canvas.isHidden():
            self.review_canvas.display_labels(labels)

    def select_relative_label(self, step: int) -> None:
        """표시 중인 이전·다음 라벨을 선택하고 목록 끝에서는 이미지 한 장을 이동합니다."""
        canvas = self.image_canvas
        ids = canvas.visible_label_ids()
        current = canvas.first_selected_label_id
        pos = ids.index(current) + step if current in ids else (0 if step > 0 else len(ids) - 1)
        if 0 <= pos < len(ids):
            canvas.select_label(ids[pos])
            return

        previous = self.current_image_index
        (self.next_image_btn if step > 0 else self.prev_image_btn).click()
        if self.current_image_index != previous:
            ids = canvas.visible_label_ids()
            if ids:
                canvas.select_label(ids[0 if step > 0 else -1])

    def _point_to_grid(self, point: QPointF) -> int:
        """이미지 좌표에 해당하는 칸 번호를 반환합니다. 이미지 밖이면 -1입니다."""
        bounds = self.review_canvas._image_item.boundingRect()
        width, height = int(bounds.width()), int(bounds.height())
        if not (0 <= point.x() < width and 0 <= point.y() < height):
            return -1
        n = self.grid_size
        # 그리드 선을 정수 픽셀로 내림한 위치부터 다음 칸입니다.
        col = ((int(point.x()) + 1) * n - 1) // width
        row = ((int(point.y()) + 1) * n - 1) // height
        return row * n + col if self.grid_order == "row" else col * n + row

    def move_review_region(self, index: int) -> None:
        """0부터 시작하는 칸 번호로 현재 이미지의 그리드 영역을 확대합니다."""
        image_item = self.image_canvas._image_item
        if self.current_image_index < 0 or image_item.pixmap().isNull():
            return

        n = self.grid_size
        if not 0 <= index < n * n:
            return
        self.current_grid = index
        col, row = divmod(index, n)
        if self.grid_order == "row":
            col, row = row, col
        bounds = image_item.boundingRect()
        width, height = int(bounds.width()), int(bounds.height())
        x, y = col * width // n, row * height // n
        region = QRectF(x, y, (col + 1) * width // n - x, (row + 1) * height // n - y)
        if not region.isEmpty():
            self.review_region_requested.emit(region)

    def move_review_label(self, step: int) -> None:
        """검수 순서에 따라 라벨을 이동하고 해당 영역을 확대합니다."""
        image_item = self.image_canvas._image_item
        if self.current_image_index < 0 or image_item.pixmap().isNull():
            return

        rows = self.image_indices
        pos = bisect_left(rows, self.current_image_index)
        if step < 0 and (pos == len(rows) or rows[pos] != self.current_image_index):
            pos -= 1
        while 0 <= pos < len(rows):
            idx = rows[pos]
            path = self.image_paths[idx]
            if self.reviewing:
                threshold = self.review_thresholds.get(path, 0.0)
                labels = [r.label for r in self.review_labels[path]
                          if r.confidence is None or r.confidence >= threshold]
            else:
                labels = self.labels.get(path, [])
            labels = sorted(labels, key=lambda label: (label[2][1], label[2][0], label[0]))
            ids = [label[0] for label in labels]
            target = 0 if step >= 0 else len(ids) - 1
            if idx == self.current_image_index and self.current_label_id in ids:
                target = ids.index(self.current_label_id) + step
            if 0 <= target < len(ids):
                label_id, _, bbox = labels[target]
                if idx != self.current_image_index:
                    self.show_image(idx, review_label_id=label_id)
                    return
                self.current_label_id = label_id
                margin = self.parameter_overrides.get("review_margin", 150)
                region = QRectF(*bbox).adjusted(-margin, -margin, margin, margin)
                region = region.intersected(image_item.boundingRect())
                if not region.isEmpty():
                    self.review_region_requested.emit(region)
                return
            if step == 0:
                self.image_canvas.fit_region(image_item.boundingRect())
                return
            pos += step

    # ---------------------------------------------------------------------------
    # 이상데이터 선별
    # ---------------------------------------------------------------------------
    def choose_anomaly_folder(self) -> None:
        start = self.anomaly_folder or self.image_path_le.text()
        folder = QFileDialog.getExistingDirectory(self, "이상데이터 폴더 선택", str(start))
        if not folder:
            return
        target = Path(folder).resolve()
        if self.image_path_le.text():
            root = Path(self.image_path_le.text()).resolve()
            if root.is_relative_to(target) or target.is_relative_to(root):
                self.log("WARNING", "작업 폴더와 겹치지 않는 이상데이터 폴더를 선택하세요.")
                return
        self.anomaly_folder = target
        self.refresh_anomaly_panel()
        self.show_review_overview()

    def refresh_anomaly_panel(self) -> None:
        panel = self.anomaly_panel
        panel.source_view.model().set_paths([self.image_paths[i] for i in self.image_indices])
        targets = []
        if self.anomaly_folder:
            targets = sorted(path for depth in range(config.IMAGE_SCAN_DEPTH + 1)
                             for path in self.anomaly_folder.glob("*/" * depth + "*")
                             if path.suffix.lower() in config.IMAGE_EXTENSIONS and path.is_file())
        panel.target_view.model().set_paths(targets)
        panel.target_view.setToolTip(str(self.anomaly_folder or "이상데이터 폴더를 선택하세요."))

    def show_anomaly_image(self, path: Path, from_target: bool) -> None:
        """작업 이미지는 기존 탐색을 사용하고 대상 폴더 이미지는 전체뷰에서 미리 봅니다."""
        if not from_target:
            self.show_image(self.image_paths.index(path))
            return
        canvas = self.review_canvas
        paths = self.anomaly_panel.target_view.model().paths
        canvas.image_paths = paths
        try:
            canvas.display_image(paths.index(path), [], fit_to_view=True)
        except (OSError, ValueError, RuntimeError) as exc:
            self.show_review_overview()
            self.log("ERROR", str(exc))
            return
        self.anomaly_preview = path
        self.image_info_lbl.setText(escape(path.name))

    def move_anomaly_images(self, *, to_target: bool) -> None:
        """선택한 이미지와 개별 라벨 파일을 반대편 폴더로 옮기고 작업 목록을 갱신합니다."""
        if self.reviewing or not self.open_image_folder_btn.isEnabled() or not self.image_path_le.text():
            return
        paths = self.anomaly_panel.selected_paths(from_target=not to_target)
        if not paths:
            return
        if self.anomaly_folder is None:
            self.choose_anomaly_folder()
            if self.anomaly_folder is None:
                return
        root = Path(self.image_path_le.text())
        label_root = Path(self.label_path_le.text())
        fmt = self.export_format_cmb.currentText()
        if "MOT" in fmt or "COCO" in fmt or label_root.is_file():
            self.log("WARNING", "폴더 이동은 이미지별 라벨 파일을 사용하는 데이터에서 지원합니다.")
            return
        if not self.save_changes():
            return
        old_index = self.current_image_index
        source_root, dest_root = (root, self.anomaly_folder) if to_target else (self.anomaly_folder, root)
        source_labels, dest_labels = (label_root, self.anomaly_folder) if to_target else (self.anomaly_folder, label_root)
        moved = []
        names = [f"{i}: {name}" for i, name in enumerate(self.class_names)]
        for path in paths:
            relative = path.relative_to(source_root)
            target = dest_root / relative
            try:
                # 확장자만 다른 동명 이미지끼리 하나의 라벨 파일을 공유할 수 있습니다.
                for image in (path, target):
                    if image.parent.exists() and any(
                        p != path and p.stem.casefold() == image.stem.casefold()
                        and p.suffix.lower() in config.IMAGE_EXTENSIONS for p in image.parent.iterdir()
                    ):
                        raise ValueError(f"같은 이름의 이미지가 있습니다. {image.name}")
                if not to_target:
                    labels, files, _ = load_labels([path], source_labels, fmt, source_root, names)
                move_image_files(path, target, source_labels / relative, dest_labels / relative)
            except (OSError, ValueError) as exc:
                self.log("ERROR", str(exc))
                break
            moved.append(target)
            if to_target:
                self.image_paths.remove(path)
                for mapping in (self.labels, self.saved_labels, self.label_paths, self.track_ids,
                                self.undo_history, self.redo_history):
                    mapping.pop(path, None)
                self.auto_labeled_images.discard(path)
            else:
                self.image_paths.insert(bisect_left(self.image_paths, target), target)
                if path in labels:
                    self.labels[target] = self.saved_labels[target] = labels[path]
                    self.label_paths[target] = (dest_labels / relative).with_suffix(files[path].suffix)
        if not moved:
            return
        self.reference_count = sum(len(labels) for img, labels in self.labels.items()
                                   if img not in self.auto_labeled_images)
        self.anomaly_preview = None
        self.current_image_index = -1
        self.review_canvas.image_paths = self.image_paths
        self.set_predictions([], -1)
        self.update_file_explorer()
        if self.image_indices:
            pos = bisect_left(self.image_indices, max(old_index, 0))
            idx = self.image_indices[min(pos, len(self.image_indices) - 1)]
            if not to_target and self.image_paths.index(moved[-1]) in self.image_indices:
                idx = self.image_paths.index(moved[-1])
            self.show_image(idx)
        self.step_requested.emit(AutolabelSequence.IDLE)
        self.inputs_changed.emit()
        self.log("INFO", f"이미지 {len(moved)}장 이동 · {dest_root}")

    # ---------------------------------------------------------------------------
    # 라벨 편집과 실행 취소
    # ---------------------------------------------------------------------------
    def update_image_labels(self, labels: list[Label]):
        """현재 이미지의 전체 라벨을 교체하고 편집 이력·표시·승인 상태를 갱신합니다."""
        if self.current_image_index < 0 or not self.image_canvas.isEnabled():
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
                self.review_status.pop(img, None)
                self.review("confidence")
                self.image_canvas.display_image()
            return
        if self.labels.get(img) == labels and img not in self.auto_labeled_images:
            return
        history = self.undo_history.setdefault(img, [])
        history.append((self.labels.get(img), img in self.auto_labeled_images))
        del history[:-100]
        self.redo_history.pop(img, None)

        before = Counter(cls for _, cls, _ in self.labels.get(img, []))
        self.labels[img] = labels
        self._display_predictions([])
        self.image_canvas.display_image()
        if labels == self.saved_labels.get(img):
            self.modified_images.discard(img)
        else:
            self.modified_images.add(img)

        row = self.current_image_index
        self.reference_count += len(self.labels.get(img, [])) - (
            0 if img in self.auto_labeled_images else before.total()
        )
        self.auto_labeled_images.discard(img)
        counts = self.update_file_row(row)
        self.update_file_row_visibility(row, before, counts)
        self.update_totals()
        self.update_navigation()
        self.inputs_changed.emit()

    def restore_edit(self, source, target):
        """실행 취소 또는 다시 실행 이력에서 현재 이미지의 라벨을 복원하고 승인 상태와 화면을 갱신합니다."""
        if self.current_image_index < 0 or not self.image_canvas.isEnabled():
            return
        img = self.image_paths[self.current_image_index]
        if self.reviewing:
            if not self.review_wgt.isEnabled():
                return
            source, target = ((self.review_undo, self.review_redo) if source is self.undo_history
                              else (self.review_redo, self.review_undo))
            if source.get(img):
                labels = source[img][-1]
                restored_labels = [record.label for record in labels]
                self.image_canvas.display_image(labels=restored_labels, candidate_ids=self.review_candidates[img])
                target.setdefault(img, []).append(self.review_labels[img])
                self.review_labels[img] = source[img].pop()
                self.review_status.pop(img, None)
                self.review("confidence")
            return
        if not source.get(img):
            return
        labels, automatic = source[img][-1]
        self.image_canvas.display_image(labels=labels or [])
        target.setdefault(img, []).append((self.labels.get(img), img in self.auto_labeled_images))
        source[img].pop()

        before = Counter(cls for _, cls, _ in self.labels.get(img, []))
        # None은 미라벨, 빈 리스트는 정상으로 확인한 이미지입니다.
        if labels is None and img not in self.label_paths:
            self.labels.pop(img, None)
        else:
            self.labels[img] = labels or []

        self._display_predictions(self._predictions_for_image(self.current_image_index))
        if self.labels.get(img) == self.saved_labels.get(img):
            self.modified_images.discard(img)
        else:
            self.modified_images.add(img)

        row = self.current_image_index
        self.reference_count += (0 if automatic else len(self.labels.get(img, []))) - (
            0 if img in self.auto_labeled_images else before.total()
        )
        if automatic:
            self.auto_labeled_images.add(img)
        else:
            self.auto_labeled_images.discard(img)
        counts = self.update_file_row(row)
        self.update_file_row_visibility(row, before, counts)
        self.update_totals()
        self.update_navigation()
        self.inputs_changed.emit()

    def mark_normal(self):
        """박스가 없는 현재 이미지를 정상 라벨로 표시합니다. 저장하면 빈 YOLO TXT가 생성됩니다."""
        if self.reviewing:
            return
        if self.current_image_index < 0 or not self.image_canvas.isEnabled():
            return
        img = self.image_paths[self.current_image_index]
        if self.labels.get(img):
            self.log("WARNING", "라벨이 있는 이미지는 정상으로 표시할 수 없습니다.")
            return
        self.update_image_labels([])
        self.log("INFO", f"{img.name} 정상 표시 · 저장하면 빈 TXT가 생성됩니다.")

    # ---------------------------------------------------------------------------
    # 오토라벨링 진행과 후보 표시
    # ---------------------------------------------------------------------------
    def update_labeling_panel(self) -> None:
        """프로젝트·모델·실행 가능 단계에 맞춰 오토라벨링 버튼과 안내 문구를 갱신합니다."""
        self.browse_weights_btn.setEnabled(not self.model_selection_locked)
        self.model_cmb.setEnabled(not self.model_selection_locked)
        if self.reviewing:
            return
        step = AutolabelSequence
        enabled = self.available_steps
        detector = self.trained_model_path is not None
        self.generate_initial_labels_btn.setText("1. 초기 라벨 후보 생성")
        self.start_review_btn.setText("2. 검수 시작")
        self.start_auto_labeling_btn.setText("4. 오토라벨링 시작")
        initial_ratio = self.parameter_overrides.get("initial_ratio", config.INITIAL_LABEL_RATIO)
        self.generate_initial_labels_btn.setToolTip(
            f"PET-DINO · 초기 확정 목표 {ceil(len(self.image_paths) * initial_ratio)}장 · 생성 후 잠금"
        )
        remaining = len(self.image_paths) - self.bank_image_count
        if not self.project_path:
            hint = "프로젝트를 열어주세요."
        elif not self.image_paths:
            hint = "이미지 폴더를 열어주세요."
        elif not detector:
            hint = "검출 모델을 학습한 뒤 시작하세요."
        elif not remaining:
            hint = "미라벨 이미지가 없습니다."
        else:
            limit = ceil(len(self.image_paths) * config.AUTOLABEL_ROUND_RATIO)
            hint = (f"미라벨 이미지 {remaining:,}장 · 기본 {config.AUTOLABEL_ROUND_RATIO * 100:g}%"
                    f" (최대 {min(remaining, limit)}장) · 시작 시 변경 가능")
        self.start_auto_labeling_btn.setToolTip(hint)
        self.cancel_pipeline_action.setEnabled(step.FINISH in enabled)
        self.generate_initial_labels_btn.setEnabled(
            bool(self.image_paths) and self.reference_count > 0 and step.PROMPT_GENERATE in enabled
        )
        self.start_auto_labeling_btn.setEnabled(remaining > 0 and detector and step.MODEL_GENERATE in enabled)
        self.finish_labeling_btn.setEnabled(
            bool(self.project_path and self.image_paths) and detector and step.FULL_LABELING in enabled
        )
        self.start_review_btn.setEnabled(step.REVIEW in enabled)
        previous = detector and self.trained_size == self.model_cmb.currentData()
        self.start_retrain_btn.setText("3. 검출 모델 재학습" if previous else "3. 검출 모델 학습")
        self.start_retrain_btn.setEnabled(
            step.TRAIN in enabled and (
                step.PROMPT_GENERATE not in enabled
                or sum(path not in self.auto_labeled_images for path in self.labels) >= 2
            )
        )
        self.start_retrain_btn.setToolTip("검수를 마친 데이터셋으로 학습합니다.")

    @Slot(int, int)
    def update_progress(self, current: int, total: int) -> None:
        """처리한 수와 전체 수를 진행률 백분율·진행 막대·처리 개수 표시에 반영합니다."""
        percent = current * 100 // total if total else 0
        self.auto_pgb.setValue(percent)
        self.auto_progress_lbl.setText(f"{percent}%")
        self.processed_images_lbl.setText(f"{current} / {total}")

    @Slot(object, int)
    def set_predictions(self, predictions: list[Prediction], image_idx: int = -1) -> None:
        """지정한 이미지의 검수 후보와 후보 수를 갱신합니다. 음수 인덱스는 전체 후보를 비우며, 현재 이미지이면 캔버스도 갱신합니다."""
        if image_idx < 0:
            self.predictions.clear()
            self.prediction_count = 0
            self._display_predictions([])
        else:
            self.prediction_count -= len(self.predictions.pop(image_idx, []))
            if predictions or self.final_review:
                self.predictions[image_idx] = predictions
            self.prediction_count += len(predictions)
            if image_idx == self.current_image_index and self.image_paths[image_idx] not in self.labels:
                self._display_predictions(self._predictions_for_image(image_idx))
        count = f"{self.prediction_count:,}개"
        self.generated_labels_lbl.setText(count)
        self.pending_labels_lbl.setText(count)

    def _display_predictions(self, predictions: list[Prediction]) -> None:
        self.image_canvas.display_predictions(predictions)
        if not self.review_canvas.isHidden():
            self.review_canvas.display_predictions(predictions)

    def _predictions_for_image(self, idx: int) -> list[Prediction]:
        if self.reviewing or self.image_paths[idx] in self.labels:
            return []
        return self.predictions.get(idx, [])

    # ---------------------------------------------------------------------------
    # 후보 검수와 결과 반영
    # ---------------------------------------------------------------------------
    def review(self, action: str) -> None:
        """검수 시작·필터 변경·승인·거절·완료 요청을 처리합니다. 이미지별 검수 상태는 완료 요청까지 창에 보관합니다.

        이동은 좌측 상단 좌표, 크기는 너비·높이로 비교하며 숨긴 후보는 pending입니다.
        """
        if action == "start":
            if self.reviewing:
                return
            self.review_labels = {self.image_paths[i]: [] for i in self.predictions}
            self.review_candidates = {path: {} for path in self.review_labels}
            for prediction in chain.from_iterable(self.predictions.values()):
                path = self.image_paths[prediction.image_idx]
                boxes = self.review_labels.setdefault(path, [])
                prediction.state = "pending"
                self.review_candidates.setdefault(path, {})[len(boxes)] = prediction
                boxes.append(ReviewLabel(
                    (len(boxes), prediction.class_id, prediction.bbox), prediction.confidence,
                ))
            review_indices = [i for i, path in enumerate(self.image_paths) if path in self.review_labels]
            if not review_indices:
                self.log("INFO", "검수할 후보가 없습니다.")
                return
            self._generation_confidence = self.confidence_slider.value()
            threshold = self.parameter_overrides.get("user_confidence", 0.5)
            self.image_canvas.set_view_margin(self.parameter_overrides.get("user_view_margin", 32))
            self.review_thresholds = {path: threshold for path in self.review_labels}
            self.image_indices = review_indices
            self.reviewing = True
            self.autolabel_status_lbl.setText(f"후보 검수 중 · 대상 {len(self.image_indices):,}장")
            self.current_grid = 0
            self.current_label_id = None
            self.work_state_lbl.setText("REVIEW")
            self.auto_labeling_frm.setEnabled(False)
            self.training_settings_wgt.setEnabled(False)
            self.candidate_filter_wgt.setEnabled(True)
            self.iou_slider.setEnabled(False)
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
            self.class_settings_btn.setEnabled(False)
            self.open_settings_btn.setEnabled(False)
            self.cancel_pipeline_action.setEnabled(False)
            self.review_wgt.show()
            self.show_image(self.image_indices[0], refresh=True)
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
                self.review_status.pop(path, None)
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
            self.update_navigation()
            return
        if action == "finish":
            if self.final_review and len(self.review_status) < len(self.image_indices):
                self.log("WARNING", "전체 검수의 모든 이미지를 승인 또는 거절한 뒤 완료하세요.")
                return
            self.review_submitted.emit()
            return
        pos = self.image_indices.index(self.current_image_index)
        if action in ("approve", "reject"):
            path = self.image_paths[self.current_image_index]
            self.review_status[path] = "승인" if action == "approve" else "거절"
            self.review("confidence")
            remaining = self.image_indices[pos + 1:] + self.image_indices[:pos]
            idx = next((i for i in remaining if self.image_paths[i] not in self.review_status),
                       self.current_image_index)
            self.show_image(idx)

    def dataset_records(self, *, review: bool = False) -> DatasetRecords:
        """이미지 순서와 확정 여부를 보존해 일반 라벨 또는 검수 결과를 복사합니다."""
        if not review:
            return {
                path: ("승인", self.labels[path].copy())
                if path in self.labels and path not in self.auto_labeled_images else ("미검수", [])
                for path in self.image_paths
            }
        return {
            path: (self.review_status.get(path, "미검수"), [
                record.label for record in records
                if record.confidence is None or record.confidence >= self.review_thresholds[path]
            ])
            for path, records in self.review_labels.items()
        }

    def build_review_csv_rows(self, root: Path) -> dict[str, list[dict]]:
        """승인·거절한 이미지의 후보와 최종 박스를 비교해 CSV에 기록할 행을 만듭니다."""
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
    def finish_review(self, accepted_count: int, version: int) -> None:
        """검수 화면의 후보·편집 이력을 비우고 일반 모드의 라벨과 조작 버튼을 복원합니다."""
        self.reviewing = False
        self.final_review = False
        self.review_wgt.hide()
        self.confidence_slider.setValue(self._generation_confidence)
        self.image_canvas.set_view_margin(self.parameter_overrides.get("view_margin", 32))
        self.review_labels.clear()
        self.review_candidates.clear()
        self.review_thresholds.clear()
        self.review_status.clear()
        self.review_undo.clear()
        self.review_redo.clear()
        self.auto_labeling_frm.setEnabled(True)
        self.iou_slider.setEnabled(True)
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
        self.show_image(self.current_image_index, refresh=True)
        self.log("INFO", f"V{version} 검수 완료 · 승인 {accepted_count}장 · Bank {self.bank_image_count}장")

    @Slot(int, object, str)
    def apply_full_labels(self, row: int, labels: list[Label], state: str) -> None:
        """전체 라벨링 결과를 일반 모드의 미저장 라벨로 반영합니다."""
        img = self.image_paths[row]
        if state == "confirmed" and img not in self.auto_labeled_images and self.labels.get(img) == labels:
            return
        before = Counter(cls for _, cls, _ in self.labels.get(img, []))
        if img not in self.auto_labeled_images:
            self.reference_count -= before.total()
        self.labels[img] = labels
        if state == "confirmed":
            self.auto_labeled_images.discard(img)
            self.reference_count += len(labels)
        else:
            self.auto_labeled_images.add(img)
        if labels == self.saved_labels.get(img):
            self.modified_images.discard(img)
        else:
            self.modified_images.add(img)
        self.undo_history.pop(img, None)
        self.redo_history.pop(img, None)
        if not self.reviewing:
            counts = self.update_file_row(row)
            self.update_file_row_visibility(row, before, counts)
            self.update_totals()
            self.update_navigation()
            if row == self.current_image_index:
                self.image_canvas.display_image(labels=labels)
                self._display_predictions([])

    @Slot(object)
    def show_full_labeling_result(self, result: dict) -> None:
        """전체 라벨링 완료·실패 시 확정 유지·자동 검출·무검출 이미지 수를 로그에 표시합니다."""
        status = {"completed": "완료", "failed": "실패"}[result["status"]]
        self.log("INFO", f"전체 라벨링 {status} · 처리 {result['processed']}장 · "
                 f"확정 유지 {result['confirmed']}장 · 자동 라벨 {result['auto_labeled']}장 · "
                 f"자동 검출 없음 {result['auto_empty']}장 · 결과는 저장 버튼으로 저장하세요.")

    # ---------------------------------------------------------------------------
    # 학습 결과와 모델 선택
    # ---------------------------------------------------------------------------
    @Slot(object)
    def show_training_result(self, info: dict) -> None:
        """완료한 회차의 모델을 선택하고 세션을 초기화할 때까지 고정합니다."""
        self.trained_model_path = self.path_settings["runs"] / info["weights"]
        self.trained_size = info["size"]
        self.model_selection_locked = True
        self.refresh_model_selection()
        self.log("INFO", f"V{info['dataset_version']} mAP {info['score']:.4f} · "
                         f"선택 {Path(info['weights']).name} ({info['best_score']:.4f})")

    def select_trained_model(self) -> None:
        """최근 실행부터 프로젝트·클래스가 일치하는 가중치를 찾아 선택하고 모델 표시를 갱신합니다."""
        self.trained_model_path = None
        folder = self.path_settings["runs"]
        if self.project_path:
            records = [*folder.glob("run_*/detector.json"),
                       *folder.glob("run_*/run_*/detector.json")]
            for record in sorted(records, reverse=True):
                try:
                    info = json.loads(record.read_text(encoding="utf-8"))
                    if (info["project"] != str(self.project_path)
                            or info["classes"] != self.class_names
                            or info["size"] not in self.model_configs):
                        continue
                    if "weights" in info:
                        path = folder / info["weights"]
                        if not path.resolve().is_relative_to(folder.resolve()):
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
        if self.trained_model_path:
            with QSignalBlocker(self.model_cmb):
                self.model_cmb.setCurrentIndex(self.model_cmb.findData(self.trained_size))
        self.refresh_model_selection()

    # ---------------------------------------------------------------------------
    # 저장·내보내기와 종료
    # ---------------------------------------------------------------------------
    def save_changes(self, destination: Path | None = None) -> bool:
        """변경분을 저장합니다. 다른 폴더 지정 시 전체 라벨 저장 후 저장 위치를 전환합니다."""
        targets = self.labels.keys() if destination is not None else self.modified_images
        if not targets:
            return True
        image_root = Path(self.image_path_le.text())
        output = destination if destination is not None else Path(self.label_path_le.text())
        stems = Counter(str(img.relative_to(image_root).with_suffix('')).casefold()
                        for img in self.image_paths)
        errors, saved = [], []
        for row, img in enumerate(self.image_paths):
            if img not in targets:
                continue
            relative = img.relative_to(image_root)
            path = output / relative.with_suffix(".txt")
            try:
                if stems[str(relative.with_suffix('')).casefold()] > 1:
                    raise ValueError("같은 폴더에 확장자만 다른 동명 이미지가 있어 TXT를 구분할 수 없습니다.")
                save_labels(img, path, self.labels[img])
            except (OSError, ValueError) as exc:
                errors.append(f"{img.name} · {exc}")
                continue
            saved.append((row, img, path))

        # 다른 이름으로 저장 실패 시 기존 저장 위치와 미저장 상태를 유지합니다.
        if destination is None or not errors:
            if destination is not None:
                self.label_path_le.setText(str(destination))
                self.label_paths.clear()
                self.saved_labels.clear()
            for row, img, path in saved:
                self.label_paths[img] = path
                self.saved_labels[img] = self.labels[img]
                self.modified_images.discard(img)
                self.update_file_row(row)
        self.update_navigation()
        if errors:
            self.log("ERROR", f"{len(saved)}장 저장, {len(errors)}장 실패 · " + "\n".join(errors))
            return False
        self.log("INFO", f"라벨 {len(saved)}장 저장 완료 · {output}")
        return True

    @Slot()
    def save_as(self) -> None:
        """저장 폴더 선택 창을 열고 선택한 폴더에 현재 라벨 전체를 저장합니다."""
        folder = QFileDialog.getExistingDirectory(self, "라벨 저장 폴더 선택", self.label_path_le.text())
        if folder:
            self.save_changes(Path(folder))

    def export_labels(self):
        export_mode = self.export_format_cmb.currentText()
        export_folder = QFileDialog.getExistingDirectory(self, "내보낼 폴더 선택", str(self.path_settings["exports"]))
        if not export_folder:
            return

        image_root = Path(self.image_path_le.text())
        match export_mode:
            case "YOLO (TXT)":
                export_yolo(export_folder, image_root, self.image_paths, self.labels)
            case "Pascal VOC (XML)":
                class_names = [f"{i}: {name}" for i, name in enumerate(self.class_names)]
                export_pascal_voc(export_folder, image_root, self.image_paths, self.labels, class_names)
            case "COCO (JSON)":
                class_names = [f"{i}: {name}" for i, name in enumerate(self.class_names)]
                export_coco_json(export_folder, image_root, self.image_paths, self.labels, class_names, self.dataset_version)
            case "MOT Challenge (TXT)":
                export_mot(export_folder, self.image_paths, self.labels, self.track_ids)
            case _:
                self.log(level="WARNING", msg=f"지원하지 않는 export 형식: {export_mode}")

    def confirm_changes(self) -> bool:
        """미저장 라벨이 있으면 저장·버리기·취소를 묻고, 다음 작업을 진행해도 되는지 반환합니다."""
        if not self.modified_images:
            return True
        answer = QMessageBox.question(
            self, "미저장 라벨", f"변경한 이미지 {len(self.modified_images)}장의 라벨을 저장할까요?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save,
        )
        return answer == QMessageBox.Discard or (answer == QMessageBox.Save and self.save_changes())

                

    def closeEvent(self, event):
        """검수 중에는 창 닫기를 막고, 일반 모드에서는 미저장 변경 확인 후 파이프라인 종료를 요청합니다."""
        if self.reviewing:
            # 검수 중에도 X 버튼으로 작업을 중단할 수 있도록 허용합니다.
            # 저장하지 않은 검수 결과는 폐기되며 QApplication 종료 경로에서 작업 스레드를 정리합니다.
            event.accept()
            QApplication.quit()
            return
        if not self.confirm_changes():
            event.ignore()
            return
        self.step_requested.emit(AutolabelSequence.FINISH)
        super().closeEvent(event)
