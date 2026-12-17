"""재사용 가능한 라벨링 화면. 실행: python -m src.ui.main_ui"""

import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QShortcut, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedLayout,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from config.config import ICONS
from src.ui.image_canvas import ImageCanvas


class StatusLabel(QLabel):
    """상태 문자열 앞에 해당 상태의 색상을 표시합니다."""

    COLORS = {
        "IDLE": "#ffffff",
        "WARNING": "#ff4747",
        "ERROR": "#ff4747",
        "TRAINING": "#5badff",
        "REVIEWING": "#ffbe48",
        "AUTO_LABELING": "#46d7a0",
    }

    def __init__(self):
        super().__init__()
        self.setProperty("kind", "status")
        self.setTextFormat(Qt.PlainText)
        self.setContentsMargins(16, 0, 0, 0)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setText("IDLE")

    def setText(self, text: str) -> None:
        color = self.COLORS.get(text.strip().upper(), "#bcbcbc")
        self.setStyleSheet(f"color: {color};")
        super().setText(text)

    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(self.palette().windowText())
            painter.drawEllipse(0, (self.height() - 9) // 2, 9, 9)


def label(text, kind=""):
    obj = QLabel(text)
    obj.setProperty("kind", kind)
    obj.setTextFormat(Qt.PlainText)
    return obj


def button(text: str, accent: bool = False, *, icon: str = "") -> QPushButton:
    obj = QPushButton(text)
    obj.setProperty("accent", accent)
    if icon:
        obj.setIcon(QIcon(str(ICONS / f"{icon}.svg")))
        obj.setIconSize(QSize(18, 18))
    return obj


def row(layout, *widgets):
    line = QHBoxLayout()
    line.setSpacing(6)
    for widget in widgets:
        if widget is None:
            line.addStretch()
        else:
            line.addWidget(widget)
    layout.addLayout(line)
    return line


def section(title):
    panel = QFrame()
    panel.setProperty("panel", True)
    outer = QVBoxLayout(panel)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    header = QPushButton("▼  " + title)
    header.setProperty("section", True)
    header.setCheckable(True)
    header.setChecked(True)
    outer.addWidget(header)
    body = QWidget()
    outer.addWidget(body)
    header.toggled.connect(body.setVisible)
    header.toggled.connect(lambda on: header.setText(("▼  " if on else "▶  ") + title))
    layout = QVBoxLayout(body)
    layout.setContentsMargins(8, 10, 8, 10)
    layout.setSpacing(8)
    return panel, header, body, layout


class MainUI(QWidget):
    """독립 실행 또는 setCentralWidget(MainUI())로 사용하는 라벨링 화면."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("mainWgt")
        available = self.screen().availableGeometry()
        self.resize(
            min(1500, available.width() - 32), min(900, available.height() - 64)
        )
        self.image_canvas = ImageCanvas(self)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 4)
        root.setSpacing(10)
        self.app_logo_lbl = QLabel()
        self.app_logo_lbl.setAccessibleName("로고 영역")
        self.app_logo_lbl.setFixedHeight(28)
        self.app_logo_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        root.addWidget(self.app_logo_lbl)

        self.open_project_btn = button("프로젝트 열기", icon="project")
        self.open_image_folder_btn = button("이미지 폴더", icon="images")
        self.open_label_folder_btn = button("라벨 폴더", icon="labels")
        for control in (self.open_image_folder_btn, self.open_label_folder_btn):
            control.setMinimumWidth(98)
        self.prev_image_btn = button("이전", icon="previous")
        self.next_image_btn = button("다음", icon="next")
        self.image_position_lbl = label("0 / 0")
        self.image_position_lbl.setAlignment(Qt.AlignCenter)
        self.image_position_lbl.setMinimumWidth(78)
        self.zoom_level_lbl = label("100%")
        self.zoom_level_lbl.setAlignment(Qt.AlignCenter)
        self.zoom_level_lbl.setMinimumWidth(56)
        self.work_state_lbl = StatusLabel()
        self.work_state_lbl.setMinimumWidth(58)
        self.save_labels_btn = button("저장", accent=True, icon="save")
        self.zoom_out_btn = button("", icon="zoom_out")
        self.zoom_in_btn = button("", icon="zoom_in")
        self.fit_image_btn = button("Fit", icon="fit")
        self.open_settings_btn = button("", icon="settings")
        for control, name in (
            (self.zoom_out_btn, "축소"),
            (self.zoom_in_btn, "확대"),
            (self.open_settings_btn, "설정"),
        ):
            control.setFixedWidth(36)
            control.setToolTip(name)
            control.setAccessibleName(name)
            control.setStyleSheet("padding: 0;")
        for control in (
            self.prev_image_btn,
            self.next_image_btn,
            self.save_labels_btn,
            self.fit_image_btn,
        ):
            control.setMinimumWidth(64)
        self._was_maximized = False
        self.fullscreen_sc = QShortcut("F11", self, activated=self._toggle_fullscreen)
        self.escape_sc = QShortcut("Esc", self, activated=self._restore_window)
        self.zoom_out_btn.clicked.connect(lambda: self.image_canvas.zoom_by(1 / 1.15))
        self.zoom_in_btn.clicked.connect(lambda: self.image_canvas.zoom_by(1.15))
        self.fit_image_btn.clicked.connect(self.image_canvas.fit_image)
        top = QHBoxLayout()
        top.setSpacing(12)
        root.addLayout(top)
        self._file_controls = row(
            top,
            self.open_project_btn,
            self.open_image_folder_btn,
            self.open_label_folder_btn,
            self.save_labels_btn,
        )
        top.addSpacing(0)
        self._nav_gap = top.itemAt(1).spacerItem()
        self._navigation = row(top, self.prev_image_btn, self.image_position_lbl, self.next_image_btn)
        top.addStretch()
        row(
            top,
            self.zoom_out_btn,
            self.zoom_level_lbl,
            self.zoom_in_btn,
            self.fit_image_btn,
            self.open_settings_btn,
        )
        self._top = top
        self.top_divider_frm = QFrame()
        self.top_divider_frm.setFixedHeight(1)
        root.addWidget(self.top_divider_frm)
        self.main_spl = QSplitter(Qt.Horizontal)
        root.addWidget(self.main_spl, 1)
        self._build_controls()
        self.canvas_wgt = QWidget()
        canvas_layout = QVBoxLayout(self.canvas_wgt)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.addWidget(self.image_canvas, 1)
        self.review_wgt = QWidget()
        review_layout = QVBoxLayout(self.review_wgt)
        self.review_status_lbl = QLabel()
        self.review_status_lbl.setAlignment(Qt.AlignCenter)
        review_layout.addWidget(self.review_status_lbl)
        review_buttons = QHBoxLayout()
        review_buttons.addStretch()
        self.review_approve_btn = QPushButton("승인")
        self.review_reject_btn = QPushButton("거절")
        for review_button in (self.review_approve_btn, self.review_reject_btn):
            review_buttons.addWidget(review_button)
        review_buttons.addStretch()
        review_layout.addLayout(review_buttons)
        self.review_finish_btn = QPushButton("검수 완료")
        review_layout.addWidget(self.review_finish_btn, alignment=Qt.AlignHCenter)
        canvas_layout.addWidget(self.review_wgt)
        self.review_wgt.hide()
        self.main_spl.addWidget(self.canvas_wgt)
        self.empty_image_lbl = label("이미지 폴더를 열어 시작하세요", "muted")
        self.empty_image_lbl.setAlignment(Qt.AlignCenter)
        self.empty_image_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
        QVBoxLayout(self.image_canvas.viewport()).addWidget(self.empty_image_lbl)
        self.image_canvas.image_size_changed.connect(self._show_image_size)
        self._build_explorer()
        self.main_spl.setHandleWidth(4)
        self.main_spl.setCollapsible(1, False)
        self.main_spl.setStretchFactor(1, 1)
        self.main_spl.setSizes([286, 800, 412])
        self.canvas_wgt.installEventFilter(self)
        self._build_status_bar(root)
        self.image_canvas.zoom_changed.connect(self._show_zoom)
        self.image_canvas.pointer_moved.connect(self._show_pointer)

        self._set_object_names()
        theme = Path(__file__).with_name("smartlabel.qss")
        self.setStyleSheet(
            theme.read_text(encoding="utf-8").replace("ICON_DIR", ICONS.as_posix())
        )

    def _set_object_names(self) -> None:
        """공개 UI 속성의 snake_case 이름을 Qt의 camelCase 이름으로 변환합니다."""
        ui_types = (QWidget, QShortcut, QStandardItemModel)
        for name, obj in vars(self).items():
            if name.startswith("_") or not isinstance(obj, ui_types):
                continue
            first, *rest = name.split("_")
            obj.setObjectName(first + "".join(word.capitalize() for word in rest))

    def eventFilter(self, watched, event):
        if watched is self.canvas_wgt and event.type() in (QEvent.Move, QEvent.Resize):
            center = self.canvas_wgt.x() + self.canvas_wgt.width() // 2
            gap = (
                center
                - self._file_controls.sizeHint().width()
                - self._navigation.sizeHint().width() // 2
                - self._top.spacing()
            )
            self._nav_gap.changeSize(max(0, gap), 0, QSizePolicy.Preferred)
            self._top.invalidate()
        return super().eventFilter(watched, event)

    def _toggle_fullscreen(self) -> None:
        window = self.window()
        if window.isFullScreen():
            self._restore_window()
            return
        self._was_maximized = window.isMaximized()
        window.showFullScreen()

    def _restore_window(self) -> None:
        window = self.window()
        if window.isFullScreen() and self._was_maximized:
            window.showMaximized()
        elif window.isFullScreen() or window.isMaximized():
            window.showNormal()

    def _show_image_size(self, rect) -> None:
        self.empty_image_lbl.setVisible(rect.isEmpty())
        self.image_size_lbl.setText(
            "— × —" if rect.isEmpty() else f"{rect.width():.0f} × {rect.height():.0f}"
        )

    def _show_zoom(self, scale: float) -> None:
        self.zoom_level_lbl.setText(f"{scale:.0%}")
        self.zoom_status_lbl.setText(f"Zoom: {scale:.0%}")

    def _show_pointer(self, point) -> None:
        if self.empty_image_lbl.isHidden() and self.image_canvas.sceneRect().contains(point):
            self.cursor_position_lbl.setText(f"X: {int(point.x())}    Y: {int(point.y())}")
        else:
            self.cursor_position_lbl.setText("X: —    Y: —")

    def _build_status_bar(self, root: QVBoxLayout) -> None:
        self.status_bar_frm = QFrame()
        root.addWidget(self.status_bar_frm)
        bar = QHBoxLayout(self.status_bar_frm)
        bar.setContentsMargins(8, 6, 8, 6)
        bar.setSpacing(12)
        self.log_message_lbl = label("프로젝트 YAML 또는 이미지 폴더를 열어주세요.")
        self.log_message_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.log_message_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.project_name_lbl = label("프로젝트 미선택", "title")
        self.project_name_lbl.setMinimumWidth(0)
        self.project_name_lbl.setMaximumWidth(260)
        self.image_summary_lbl = label("이미지 없음    ·    미저장 0장")
        self.image_summary_lbl.setMinimumWidth(0)
        self.image_summary_lbl.setMaximumWidth(380)
        self.cursor_position_lbl = label("X: —    Y: —", "muted")
        self.image_size_lbl = label("— × —", "muted")
        self.zoom_status_lbl = label("Zoom: 100%")
        bar.addWidget(self.work_state_lbl)
        self.status_divider_frms = []
        for widget in (
            self.log_message_lbl,
            self.project_name_lbl,
            self.image_summary_lbl,
            self.image_size_lbl,
            self.cursor_position_lbl,
            self.zoom_status_lbl,
        ):
            divider = QFrame()
            divider.setFrameShape(QFrame.VLine)
            divider.setFixedWidth(1)
            divider.setObjectName(f"statusDivider{len(self.status_divider_frms) + 1}Frm")
            divider.setProperty("statusDivider", True)
            self.status_divider_frms.append(divider)
            bar.addWidget(divider)
            bar.addWidget(widget, 1 if widget is self.log_message_lbl else 0)

    def _build_controls(self) -> None:
        self.controls_wgt = QWidget()
        self.controls_wgt.setMinimumWidth(250)
        self.main_spl.addWidget(self.controls_wgt)
        column = QVBoxLayout(self.controls_wgt)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(8)
        self.controls_sa = QScrollArea()
        self.controls_sa.setWidgetResizable(True)
        self.controls_sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        column.addWidget(self.controls_sa, 1)
        self.controls_content_wgt = QWidget()
        self.controls_sa.setWidget(self.controls_content_wgt)
        stack = QVBoxLayout(self.controls_content_wgt)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(10)
        (
            self.auto_labeling_frm,
            self.toggle_auto_labeling_btn,
            self.auto_labeling_body_wgt,
            form,
        ) = section("오토라벨링")
        stack.addWidget(self.auto_labeling_frm)
        form.setSpacing(6)
        self.generation_model_lbl = label("PET-DINO", "title")
        row(form, label("후보 생성 모델", "muted"), None, self.generation_model_lbl)
        self.generation_hint_lbl = label("이미지 폴더를 열어주세요.", "muted")
        self.generation_hint_lbl.setWordWrap(True)
        self.generate_initial_labels_btn = button("초기 라벨 후보 생성 (참조 0개)", accent=True)
        self.start_auto_labeling_btn = button("오토라벨링 시작", accent=True)
        self._generation = QStackedLayout()
        self._generation.addWidget(self.generate_initial_labels_btn)
        self._generation.addWidget(self.start_auto_labeling_btn)
        form.addLayout(self._generation)
        form.addWidget(self.generation_hint_lbl)
        self.generate_initial_labels_btn.setEnabled(False)
        self.start_auto_labeling_btn.setEnabled(False)
        form.addSpacing(5)
        self.start_review_btn = button("라벨 검수")
        self.start_review_btn.setEnabled(False)
        self.start_review_btn.setToolTip("생성된 후보를 검수하고 라벨을 확정합니다.")
        form.addWidget(self.start_review_btn)
        self.review_hint_lbl = label("검수 대기 0개", "muted")
        form.addWidget(self.review_hint_lbl)
        form.addSpacing(5)
        self.start_retrain_btn = button("검출 모델 학습")
        self.start_retrain_btn.setToolTip("저장된 라벨로 검출 모델을 학습하고 가중치를 저장합니다.")
        form.addWidget(self.start_retrain_btn)
        self.training_hint_lbl = label("이미지 0장  ·  라벨 0개", "muted")
        form.addWidget(self.training_hint_lbl)

        (
            self.filter_frm,
            self.toggle_filter_btn,
            self.filter_body_wgt,
            form,
        ) = section("라벨 후보 필터")
        stack.addWidget(self.filter_frm)
        form.setSpacing(4)
        self.confidence_lbl = label("Confidence")
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_value_lbl = label("미설정")
        self.iou_lbl = label("IoU")
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_value_lbl = label("미설정")
        for title, slider, display in (
            (self.confidence_lbl, self.confidence_slider, self.confidence_value_lbl),
            (self.iou_lbl, self.iou_slider, self.iou_value_lbl),
        ):
            title.setMinimumWidth(self.confidence_lbl.sizeHint().width())
            slider.setAccessibleName(title.text())
            slider.setRange(0, 100)
            display.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            display.setMinimumWidth(display.sizeHint().width())
            slider.valueChanged.connect(
                lambda value, target=display: target.setText(f"{value / 100:.2f}")
            )
            row(form, title, slider, display).setStretch(1, 1)

        (
            self.auto_settings_frm,
            self.toggle_auto_settings_btn,
            self.auto_settings_body_wgt,
            form,
        ) = section("학습 설정")
        stack.addWidget(self.auto_settings_frm)
        form.setSpacing(6)
        self.model_lbl = label("검출 모델")
        self.model_cmb = QComboBox()
        self.training_mode_cmb = QComboBox()
        self.checkpoint_cmb = QComboBox()
        self.image_size_cmb = QComboBox()
        fields = (
            (self.model_lbl, self.model_cmb),
            (label("학습 모드"), self.training_mode_cmb),
            (label("시작 가중치"), self.checkpoint_cmb),
            (label("입력 해상도"), self.image_size_cmb),
        )
        width = max(title.sizeHint().width() for title, _ in fields)
        for title, combo in fields:
            title.setFixedWidth(width)
            combo.setAccessibleName(title.text())
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            row(form, title, combo).setStretch(1, 1)
        self.model_path_lbl = label("모델 저장 경로", "muted")
        form.addWidget(self.model_path_lbl)
        self.model_path_le = QLineEdit()
        self.model_path_le.setAccessibleName("모델 저장 경로")
        self.model_path_le.setPlaceholderText("저장 폴더 선택")
        self.model_path_le.setToolTip(self.model_path_le.text())
        self.model_path_le.textChanged.connect(self.model_path_le.setToolTip)
        self.browse_model_folder_btn = button("", icon="project")
        self.browse_model_folder_btn.setFixedWidth(40)
        self.browse_model_folder_btn.setToolTip("모델 저장 폴더 선택")
        self.browse_model_folder_btn.setAccessibleName("모델 저장 폴더 선택")
        self.browse_model_folder_btn.clicked.connect(self._choose_model_folder)
        row(form, self.model_path_le, self.browse_model_folder_btn).setStretch(0, 1)
        stack.addStretch()
        self._build_auto_results(column)

    def _build_auto_results(self, column: QVBoxLayout) -> None:
        """설정 영역의 스크롤과 독립적으로 결과를 왼쪽 하단에 고정합니다."""
        self.auto_results_frm = QFrame()
        column.addWidget(self.auto_results_frm)
        results = QVBoxLayout(self.auto_results_frm)
        results.setContentsMargins(10, 10, 10, 10)
        results.setSpacing(7)
        self.auto_progress_lbl = label("0%", "status")
        self.auto_results_title_lbl = label("오토라벨링 결과", "title")
        row(results, self.auto_results_title_lbl, None, self.auto_progress_lbl)
        self.auto_pgb = QProgressBar(textVisible=False, value=0)
        self.auto_pgb.setAccessibleName("오토라벨링 진행률")
        results.addWidget(self.auto_pgb)
        self.processed_images_lbl = label("0 / 0장")
        self.generated_labels_lbl = label("0개")
        self.pending_labels_lbl = label("0개")
        self.processed_images_title_lbl = label("처리 이미지", "muted")
        row(results, self.processed_images_title_lbl, None, self.processed_images_lbl)
        self.generated_labels_title_lbl = label("생성 라벨", "muted")
        row(results, self.generated_labels_title_lbl, None, self.generated_labels_lbl)
        self.pending_labels_title_lbl = label("검수 대기", "muted")
        row(results, self.pending_labels_title_lbl, None, self.pending_labels_lbl)
        self.auto_results_frm.setFixedHeight(self.auto_results_frm.sizeHint().height())
        self.stop_autolabeling_btn = button("중지")
        self.stop_autolabeling_btn.setEnabled(False)
        self.stop_autolabeling_btn.setToolTip("현재 이미지 또는 학습 배치 처리가 끝나면 중지합니다.")
        column.addWidget(self.stop_autolabeling_btn)

    def _choose_model_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "모델 저장 폴더 선택", self.model_path_le.text()
        )
        if folder:
            self.model_path_le.setText(str(Path(folder)))

    def _build_explorer(self):
        self.right_panel_wgt = QWidget()
        self.right_panel_wgt.setMinimumWidth(245)
        self.main_spl.addWidget(self.right_panel_wgt)
        column = QVBoxLayout(self.right_panel_wgt)
        column.setContentsMargins(8, 0, 0, 0)
        column.setSpacing(10)
        (
            self.labeling_frm,
            self.toggle_labeling_btn,
            self.labeling_body_wgt,
            form,
        ) = section("라벨링")
        self.labeling_frm.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        column.addWidget(self.labeling_frm)
        self.class_cmb = QComboBox()
        self.class_cmb.setMinimumContentsLength(8)
        self.class_cmb.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.class_cmb.setPlaceholderText("클래스 선택")
        form.addWidget(self.class_cmb)
        self.class_info_lbl = label("총 0개", "muted")
        self.class_info_lbl.setWordWrap(True)
        form.addWidget(self.class_info_lbl)

        (
            self.explorer_frm,
            self.toggle_explorer_btn,
            self.explorer_body_wgt,
            form,
        ) = section("File Explorer")
        column.addWidget(self.explorer_frm, 1)
        self.explorer_frm.layout().setAlignment(Qt.AlignTop)
        self.explorer_image_folder_btn = button("이미지 폴더")
        self.explorer_label_folder_btn = button("라벨 폴더")
        self.image_path_le = QLineEdit(readOnly=True, placeholderText="선택 안 됨")
        self.label_path_le = QLineEdit(readOnly=True, placeholderText="선택 안 됨")
        for trigger, field, source in (
            (self.explorer_image_folder_btn, self.image_path_le, self.open_image_folder_btn),
            (self.explorer_label_folder_btn, self.label_path_le, self.open_label_folder_btn),
        ):
            trigger.setFixedWidth(100)
            trigger.clicked.connect(source.click)
            field.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            row(form, trigger, field).setStretch(1, 1)
        form.addSpacing(4)
        self.file_search_le = QLineEdit(placeholderText="파일명 검색")
        self.file_search_le.setClearButtonEnabled(True)
        form.addWidget(self.file_search_le)
        self.file_filter_cmb = QComboBox()
        self.file_filter_cmb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.file_filter_cmb.addItems(["전체 이미지", "라벨 있음", "라벨 없음"])
        form.addWidget(self.file_filter_cmb)
        self.files_tv = QTableView()
        self.files_model = QStandardItemModel(self.files_tv)
        self.files_model.setHorizontalHeaderLabels(["이미지명", "합계"])
        self.files_tv.setModel(self.files_model)
        self.files_tv.setEditTriggers(QTableView.NoEditTriggers)
        self.files_tv.setSelectionBehavior(QTableView.SelectRows)
        self.files_tv.setSelectionMode(QTableView.SingleSelection)
        self.files_tv.setHorizontalScrollMode(QTableView.ScrollPerPixel)
        self.files_tv.setAlternatingRowColors(True)
        self.files_tv.setShowGrid(False)
        self.files_tv.verticalHeader().hide()
        self.files_tv.verticalHeader().setDefaultSectionSize(30)
        header = self.files_tv.horizontalHeader()
        header.setMinimumSectionSize(32)
        header.setSectionResizeMode(QHeaderView.Interactive)
        self.files_tv.setColumnWidth(0, 122)
        self.files_tv.setColumnWidth(1, 48)
        form.addWidget(self.files_tv, 1)
        self.file_totals_lbl = label("표시 0 / 0장    전체 라벨 0개", "muted")
        form.addWidget(self.file_totals_lbl)
        self.rescan_files_btn = button("재검색")
        form.addWidget(self.rescan_files_btn)


def main() -> int:
    """라벨링 창을 열고 Qt 이벤트 루프의 종료 코드를 반환합니다."""
    app = QApplication(sys.argv)
    window = MainUI()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
