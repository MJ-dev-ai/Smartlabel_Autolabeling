"""재사용 가능한 라벨링 화면. 실행: python -m src.ui.main_ui"""

import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QShortcut, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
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
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from config.config import ICONS, WEIGHTS
from src.ui.image_canvas import ImageCanvas, label_color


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

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        class_names: list[str] | None = None,
        model_names: list[str] | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("mainWgt")
        available = self.screen().availableGeometry()
        self.resize(
            min(1500, available.width() - 32), min(900, available.height() - 64)
        )
        theme = Path(__file__).with_name("smartlabel.qss")
        self.setStyleSheet(
            theme.read_text(encoding="utf-8").replace("ICON_DIR", ICONS.as_posix())
        )
        self.class_names = (
            ["Scratch", "Dent", "Reserved"]
            if class_names is None
            else list(class_names)
        )
        self.image_canvas = ImageCanvas(self, class_names=self.class_names)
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
        self._build_controls(model_names)
        self.main_spl.addWidget(self.image_canvas)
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
        self.image_canvas.installEventFilter(self)
        self._build_status_bar(root)
        self.image_canvas.zoom_changed.connect(self._show_zoom)
        self.image_canvas.pointer_moved.connect(self._show_pointer)

        self._set_object_names()

    def _set_object_names(self) -> None:
        """공개 UI 속성의 snake_case 이름을 Qt의 camelCase 이름으로 변환합니다."""
        ui_types = (QWidget, QShortcut, QStandardItemModel)
        for name, obj in vars(self).items():
            if name.startswith("_") or not isinstance(obj, ui_types):
                continue
            first, *rest = name.split("_")
            obj.setObjectName(first + "".join(word.capitalize() for word in rest))

    def eventFilter(self, watched, event):
        if watched is self.image_canvas and event.type() in (QEvent.Move, QEvent.Resize):
            center = self.image_canvas.x() + self.image_canvas.width() // 2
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
        self.project_name_lbl = label("기본 프로젝트", "title")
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

    def _build_controls(self, model_names: list[str] | None) -> None:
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
            self.labeling_frm,
            self.toggle_labeling_btn,
            self.labeling_body_wgt,
            form,
        ) = section("라벨링")
        stack.addWidget(self.labeling_frm)
        self.class_cmb = QComboBox()
        self.class_cmb.setMinimumContentsLength(8)
        self.class_cmb.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.class_cmb.setPlaceholderText("클래스 선택")
        for i, name in enumerate(self.class_names):
            self.class_cmb.addItem(f"{i}:  {name}")
            self.class_cmb.setItemData(
                i, label_color[i % len(label_color)], Qt.DecorationRole
            )
        if self.class_names:
            self.class_cmb.setCurrentIndex(0)
        form.addWidget(self.class_cmb)
        names = ", ".join(self.class_names[:4])
        if len(self.class_names) > 4:
            names += " …"
        self.class_info_lbl = label(
            f"총 {len(self.class_names)}개  ·  {names}" if names else "총 0개", "muted"
        )
        self.class_info_lbl.setToolTip("\n".join(self.class_names))
        self.class_info_lbl.setWordWrap(True)
        form.addWidget(self.class_info_lbl)

        (
            self.auto_labeling_frm,
            self.toggle_auto_labeling_btn,
            self.auto_labeling_body_wgt,
            form,
        ) = section("오토라벨링")
        stack.addWidget(self.auto_labeling_frm)
        self.initial_labeling_title_lbl = label("01   초기 라벨 생성", "title")
        form.addWidget(self.initial_labeling_title_lbl)
        self.backbone_info_lbl = label("UniADet · DINOv3 (고정)", "muted")
        form.addWidget(self.backbone_info_lbl)
        self.generate_initial_labels_btn = button("초기 라벨 생성 시작")
        form.addWidget(self.generate_initial_labels_btn)
        form.addSpacing(9)
        self.review_pending_lbl = label("02   사용자 검수   ·   0개 대기", "title")
        form.addWidget(self.review_pending_lbl)
        self.review_count_lbl = label("0 / 0개 처리", "muted")
        self.review_count_lbl.setWordWrap(True)
        form.addWidget(self.review_count_lbl)
        self.review_pgb = QProgressBar(textVisible=False, value=0)
        form.addWidget(self.review_pgb)
        self.start_review_btn = button("검수 시작")
        form.addWidget(self.start_review_btn)
        self.review_actions_wgt = QWidget()
        choices = QVBoxLayout(self.review_actions_wgt)
        choices.setContentsMargins(0, 0, 0, 0)
        choices.setSpacing(6)
        self.approve_btn = button("승인")
        self.reject_btn = button("반려")
        self.skip_btn = button("보류하고 다음으로")
        row(choices, self.approve_btn, self.reject_btn)
        choices.addWidget(self.skip_btn)
        form.addWidget(self.review_actions_wgt)
        form.addSpacing(9)
        self.retrain_title_lbl = label("03   재학습", "title")
        form.addWidget(self.retrain_title_lbl)
        self.model_lbl = label("검출 모델", "muted")
        form.addWidget(self.model_lbl)
        self.model_cmb = QComboBox()
        self.model_cmb.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.model_cmb.setAccessibleName("재학습 모델")
        self.model_cmb.addItems(
            ["RT-DETRv4"] if model_names is None else model_names
        )
        self.model_cmb.setPlaceholderText("재학습 모델 선택")
        form.addWidget(self.model_cmb)
        self.model_path_lbl = label("모델 저장 경로", "muted")
        form.addWidget(self.model_path_lbl)
        self.model_path_le = QLineEdit(str(WEIGHTS))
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
        self.start_retrain_btn = button("재학습 시작")
        form.addWidget(self.start_retrain_btn)
        form.addSpacing(9)
        self.auto_labeling_title_lbl = label("04   오토라벨링", "title")
        form.addWidget(self.auto_labeling_title_lbl)
        self.confidence_dsb = QDoubleSpinBox(maximum=1, singleStep=0.05, value=0.50)
        self.iou_dsb = QDoubleSpinBox(maximum=1, singleStep=0.05, value=0.45)
        for spin in (self.confidence_dsb, self.iou_dsb):
            spin.setFixedWidth(100)
        self.confidence_lbl = label("Confidence")
        row(form, self.confidence_lbl, None, self.confidence_dsb)
        self.iou_lbl = label("IoU")
        row(form, self.iou_lbl, None, self.iou_dsb)
        self.start_auto_labeling_btn = button("오토라벨링 시작", accent=True)
        form.addWidget(self.start_auto_labeling_btn)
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

    def _choose_model_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "모델 저장 폴더 선택", self.model_path_le.text()
        )
        if folder:
            self.model_path_le.setText(str(Path(folder)))

    def _build_explorer(self):
        (
            self.explorer_frm,
            self.toggle_explorer_btn,
            self.explorer_body_wgt,
            form,
        ) = section("File Explorer")
        self.explorer_frm.layout().setContentsMargins(8, 0, 0, 0)
        self.main_spl.addWidget(self.explorer_frm)
        self.explorer_frm.setMinimumWidth(245)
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
        self.file_filter_cmb.addItems(
            [f"{i}:  {name}" for i, name in enumerate(self.class_names)]
        )
        form.addWidget(self.file_filter_cmb)
        self.files_tv = QTableView()
        self.files_model = QStandardItemModel(self.files_tv)
        compact = len(self.class_names) > 5
        headers = [
            f"{i:02}" if compact else name for i, name in enumerate(self.class_names)
        ]
        self.files_model.setHorizontalHeaderLabels(["이미지명", "합계", *headers])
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
        for i, name in enumerate(self.class_names):
            header_item = self.files_model.horizontalHeaderItem(i + 2)
            header_item.setToolTip(f"{i}: {name}")
            header_item.setForeground(label_color[i % len(label_color)].lighter(125))
            self.files_tv.setColumnWidth(
                i + 2,
                42
                if compact
                else max(56, header.fontMetrics().horizontalAdvance(name) + 18),
            )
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
