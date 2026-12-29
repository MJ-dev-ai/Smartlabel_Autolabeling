"""재사용 가능한 라벨링 화면. 실행: python -m src.ui.main_ui"""

import sys

from PySide6.QtCore import QEvent, QSettings, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QShortcut, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from config.config import APP_ICON, ICONS, THEME_STYLESHEETS
from src.ui.anomaly_panel import AnomalyPanel
from src.ui.image_canvas import ImageCanvas


# ---------------------------------------------------------------------------
# 작업 상태 표시
# ---------------------------------------------------------------------------
class StatusLabel(QLabel):
    """상태 문자열 앞에 해당 상태의 색상을 표시합니다."""

    def __init__(self):
        """현재 작업 상태를 색상과 점으로 표시할 라벨을 IDLE 상태로 만듭니다."""
        super().__init__()
        self.setProperty("kind", "status")
        self.setTextFormat(Qt.PlainText)
        self.setContentsMargins(16, 0, 0, 0)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setText("IDLE")

    def setText(self, text: str) -> None:
        """작업 상태 문자열에 맞는 색상을 적용하고 상태 문구를 표시합니다."""
        self.setProperty("state", text.strip().upper())
        self.style().unpolish(self)
        self.style().polish(self)
        super().setText(text)

    def paintEvent(self, event):
        """상태 문구 왼쪽에 현재 글자색과 같은 색의 원형 표시를 그립니다."""
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(self.palette().windowText())
            painter.drawEllipse(0, (self.height() - 9) // 2, 9, 9)


# ---------------------------------------------------------------------------
# 공통 위젯과 레이아웃
# ---------------------------------------------------------------------------
def label(text, kind=""):
    """테마용 kind 속성이 지정된 일반 텍스트 QLabel을 만들어 반환합니다."""
    obj = QLabel(text)
    obj.setProperty("kind", kind)
    obj.setTextFormat(Qt.PlainText)
    return obj


def button(text: str, accent: bool = False, *, icon: str = "") -> QPushButton:
    """문구·강조 여부·아이콘을 적용한 QPushButton을 만들어 반환합니다."""
    obj = QPushButton(text)
    obj.setProperty("accent", accent)
    if icon:
        obj.setProperty("iconName", icon)
        obj.setIcon(QIcon(str(ICONS / "dark" / f"{icon}.svg")))
        obj.setIconSize(QSize(18, 18))
    return obj


def row(layout, *widgets):
    """위젯을 가로로 배치해 부모 레이아웃에 추가하고 만든 행을 반환합니다. None은 늘어나는 여백으로 처리합니다."""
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
    """접고 펼칠 수 있는 패널을 만들고 패널·제목 버튼·본문 위젯·본문 레이아웃을 반환합니다."""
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


# ---------------------------------------------------------------------------
# 메인 화면 구성
# ---------------------------------------------------------------------------
class MainUI(QWidget):
    """독립 실행 또는 setCentralWidget(MainUI())로 사용하는 라벨링 화면."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """라벨링 창의 도구 모음, 오토라벨링 패널, 캔버스, 파일 탐색기와 상태 표시줄을 배치합니다."""
        super().__init__(parent)
        self.setObjectName("mainWgt")
        self.setWindowTitle("Smart Labeling")
        self.setWindowIcon(QIcon(str(APP_ICON)))
        available = self.screen().availableGeometry()
        self.resize(
            min(1500, available.width() - 32), min(900, available.height() - 64)
        )
        self.image_canvas = ImageCanvas(self)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 4)
        root.setSpacing(10)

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
        self.save_as_btn = button("다른 이름으로 저장")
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
            self.save_as_btn,
            self.fit_image_btn,
        ):
            control.setMinimumWidth(64)
        self._was_maximized = False
        self.zoom_out_btn.clicked.connect(lambda: self.display_canvas.zoom_out())
        self.zoom_in_btn.clicked.connect(lambda: self.display_canvas.zoom_in())
        self.fit_image_btn.clicked.connect(
            lambda: self.display_canvas.fit_region(self.display_canvas.fit_rect)
            if self.display_canvas.isEnabled() else None
        )
        top = QHBoxLayout()
        top.setSpacing(12)
        root.addLayout(top)
        self._file_controls = row(
            top,
            self.open_project_btn,
            self.open_image_folder_btn,
            self.open_label_folder_btn,
            self.save_labels_btn,
            self.save_as_btn,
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
        self.image_info_lbl = label("")
        self.image_info_lbl.setTextFormat(Qt.RichText)
        self.image_info_lbl.setStyleSheet("font-size: 16pt;")
        self.image_info_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        image_header = QHBoxLayout()
        image_header.setContentsMargins(8, 8, 8, 0)
        image_header.addWidget(self.image_info_lbl, 1)
        canvas_layout.addLayout(image_header)
        canvas_row = QHBoxLayout()
        canvas_layout.addLayout(canvas_row, 1)
        self.review_canvas = ImageCanvas(self.canvas_wgt, is_overview=True)
        canvas_row.addWidget(self.review_canvas, 1)
        canvas_row.addWidget(self.image_canvas, 1)
        self.anomaly_panel = AnomalyPanel(self.canvas_wgt)
        canvas_row.addWidget(self.anomaly_panel, 1)
        self.anomaly_panel.hide()
        self.review_canvas.hide()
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
        viewport = self.image_canvas.viewport()
        QVBoxLayout(viewport).addWidget(self.empty_image_lbl)
        self.mm_ruler_btn = QPushButton("눈금")
        self.mm_ruler_btn.setCheckable(True)
        self.mm_ruler_btn.setChecked(False)
        self.mm_ruler_btn.setFixedSize(44, 28)
        self.mm_ruler_btn.setShortcut("Shift+R")
        self.mm_ruler_btn.setToolTip("절대 눈금과 마우스 측정 가이드 (Shift+R)")
        self.mm_ruler_btn.setCursor(Qt.PointingHandCursor)
        self.mm_ruler_btn.setStyleSheet(
            "QPushButton { border-radius: 4px; font-weight: bold; font-size: 11px; padding: 0; }"
        )
        self.mm_ruler_btn.setFocusPolicy(Qt.NoFocus)
        self.mm_ruler_btn.hide()
        image_header.addWidget(self.mm_ruler_btn, alignment=Qt.AlignVCenter)
        self.image_canvas.image_size_changed.connect(
            lambda rect: self.mm_ruler_btn.setVisible(
                not rect.isEmpty() and not self.image_canvas.isHidden()
            )
        )
        self.image_canvas.image_size_changed.connect(self._show_image_size)
        self._build_explorer()
        self.main_spl.setHandleWidth(4)
        self.main_spl.setCollapsible(1, False)
        self.main_spl.setStretchFactor(1, 1)
        self.main_spl.setSizes([300, 766, 320])
        self.canvas_wgt.installEventFilter(self)
        self._build_status_bar(root)
        self.image_canvas.zoom_changed.connect(self._show_zoom)
        self.review_canvas.zoom_changed.connect(
            lambda scale: self._show_zoom(scale) if self.image_canvas.isHidden() else None
        )
        self.review_canvas.image_size_changed.connect(
            lambda rect: self._show_image_size(rect) if self.image_canvas.isHidden() else None
        )

        ui_types = (QWidget, QStandardItemModel)
        for name, obj in vars(self).items():
            if name.startswith("_") or not isinstance(obj, ui_types):
                continue
            first, *rest = name.split("_")
            obj.setObjectName(first + "".join(word.capitalize() for word in rest))
        self.theme_settings = QSettings("SmartLabeling", "SmartLabeling")
        mode = self.theme_settings.value("appearance/theme", "light")
        self.theme_mode = mode if mode in ("light", "dark", "system") else "light"
        hints = QApplication.styleHints()
        hints.colorSchemeChanged.connect(self._apply_theme)
        self._apply_theme(hints.colorScheme())

    def set_theme(self, mode: str) -> None:
        """선택한 테마를 적용하고 다음 실행을 위해 저장합니다."""
        if mode == self.theme_mode:
            return
        self.theme_mode = mode
        self.theme_settings.setValue("appearance/theme", mode)
        self._apply_theme(QApplication.styleHints().colorScheme())

    def _apply_theme(self, scheme: Qt.ColorScheme) -> None:
        """시스템 모드에서는 현재 운영체제의 색 구성표를 따릅니다."""
        theme = self.theme_mode
        if theme == "system":
            theme = "dark" if scheme == Qt.ColorScheme.Dark else "light"
        if getattr(self, "_active_theme", None) == theme:
            return
        stylesheet = THEME_STYLESHEETS[theme].read_text(encoding="utf-8")
        self.setStyleSheet(stylesheet.replace("ICON_DIR", ICONS.as_posix()))
        self._active_theme = theme

    def _build_controls(self) -> None:
        """오토라벨링 단계 버튼, 후보 필터와 학습 설정을 담은 왼쪽 설정 패널을 만듭니다."""
        self.controls_wgt = QWidget()
        self.controls_wgt.setMinimumWidth(270)
        self.main_spl.addWidget(self.controls_wgt)
        column = QVBoxLayout(self.controls_wgt)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(8)
        (
            self.review_mode_frm,
            self.toggle_review_mode_btn,
            self.review_mode_body_wgt,
            review_form,
        ) = section("검수 모드")
        column.addWidget(self.review_mode_frm)
        review_form.setContentsMargins(5, 5, 5, 5)
        review_form.setSpacing(4)
        self.review_mode_group = QButtonGroup(self.review_mode_frm)
        self.grid_mode_btn = button("그리드 검수")
        self.label_mode_btn = button("라벨 검수")
        self.anomaly_mode_btn = button("이상데이터")
        self.grid_size_spin = QSpinBox()
        self.grid_size_spin.setRange(1, 12)
        self.grid_size_spin.valueChanged.connect(lambda n: self.grid_size_spin.setSuffix(f"x{n}"))
        self.grid_size_spin.setValue(4)
        self.grid_size_spin.setAccessibleName("그리드 크기")
        self.grid_size_spin.setToolTip("한 변의 칸 수 (가로 × 세로)")
        for mode_btn in (
            self.grid_mode_btn, self.label_mode_btn, self.anomaly_mode_btn,
        ):
            mode_btn.setCheckable(True)
            self.review_mode_group.addButton(mode_btn)
            review_form.addWidget(mode_btn)
        grid_size_wgt = QWidget()
        grid_size_layout = QHBoxLayout(grid_size_wgt)
        grid_size_layout.setContentsMargins(0, 0, 0, 0)
        grid_size_layout.addWidget(label("그리드 크기"))
        grid_size_layout.addStretch()
        grid_size_layout.addWidget(self.grid_size_spin)
        review_form.addWidget(grid_size_wgt)
        grid_size_wgt.hide()
        self.grid_mode_btn.toggled.connect(grid_size_wgt.setVisible)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        review_form.addWidget(divider)
        self.exit_review_mode_btn = button("검수 모드 종료")
        self.exit_review_mode_btn.setEnabled(False)
        review_form.addWidget(self.exit_review_mode_btn)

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
        form.setContentsMargins(5, 5, 5, 5)
        form.setSpacing(4)
        self.generate_initial_labels_btn = button("초기 라벨 후보 생성 (참조 0개)", accent=True)
        self.start_auto_labeling_btn = button("오토라벨링 시작", accent=True)
        self.start_auto_labeling_btn.setToolTip("현재 회차의 검출 모델 학습이 완료되면 실행할 수 있습니다.")
        form.addWidget(self.generate_initial_labels_btn)
        self.generate_initial_labels_btn.setEnabled(False)
        self.start_auto_labeling_btn.setEnabled(False)
        self.start_review_btn = button("라벨 검수")
        self.start_review_btn.setEnabled(False)
        self.start_review_btn.setToolTip("생성된 후보를 검수하고 라벨을 확정합니다.")
        form.addWidget(self.start_review_btn)
        self.start_retrain_btn = button("검출 모델 학습")
        self.start_retrain_btn.setToolTip("저장된 라벨로 검출 모델을 학습하고 가중치를 저장합니다.")
        form.addWidget(self.start_retrain_btn)
        form.addWidget(self.start_auto_labeling_btn)
        self.finish_labeling_btn = button("남은 이미지 전체 검출")
        self.finish_labeling_btn.setToolTip(
            "현재 회차의 학습 완료 후 실행합니다. 확정 라벨을 유지하고 나머지를 자동 라벨링하며, 저장은 저장 버튼으로 합니다."
        )
        form.addWidget(self.finish_labeling_btn)
        self.autolabel_status_lbl = label("이미지 폴더를 열어주세요.", "muted")
        self.autolabel_status_lbl.setWordWrap(True)
        form.addWidget(self.autolabel_status_lbl)

        (
            self.autolabel_parameter_frm,
            self.toggle_autolabel_parameter_btn,
            self.autolabel_parameter_body_wgt,
            parameters,
        ) = section("오토라벨링 파라미터")
        stack.addWidget(self.autolabel_parameter_frm)

        self.candidate_filter_wgt = QWidget()
        parameters.addWidget(self.candidate_filter_wgt)
        form = QVBoxLayout(self.candidate_filter_wgt)
        form.setContentsMargins(0, 0, 0, 0)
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

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        parameters.addWidget(divider)
        self.training_settings_wgt = QWidget()
        parameters.addWidget(self.training_settings_wgt)
        form = QVBoxLayout(self.training_settings_wgt)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        self.model_lbl = label("검출 모델")
        self.model_cmb = QComboBox()
        self.image_size_cmb = QComboBox()
        for combo in (self.model_cmb, self.image_size_cmb):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.detector_weights_le = QLineEdit(readOnly=True)
        self.browse_weights_btn = QPushButton("…")
        self.browse_weights_btn.setFixedWidth(32)
        self.browse_weights_btn.setAccessibleName("학습 모델 불러오기")
        self.browse_weights_btn.setToolTip("학습된 RT-DETRv4 체크포인트 불러오기")
        fields = (
            (self.model_lbl, self.model_cmb),
            (label("모델 경로"), self.detector_weights_le, self.browse_weights_btn),
            (label("입력 해상도"), self.image_size_cmb),
        )
        width = max(field[0].sizeHint().width() for field in fields)
        for title, control, *buttons in fields:
            title.setFixedWidth(width)
            control.setAccessibleName(title.text())
            row(form, title, control, *buttons).setStretch(1, 1)
        self.model_path_lbl = label("작업 저장 경로", "muted")
        form.addWidget(self.model_path_lbl)
        self.model_path_le = QLineEdit(readOnly=True)
        self.model_path_le.setAccessibleName("작업 저장 경로")
        self.model_path_le.setToolTip(self.model_path_le.text())
        self.model_path_le.textChanged.connect(self.model_path_le.setToolTip)
        form.addWidget(self.model_path_le)
        stack.addStretch()
        self._build_auto_results(column)

    def _build_auto_results(self, column: QVBoxLayout) -> None:
        """진행률·처리 이미지 수·후보 수·중지 버튼을 담은 결과 패널을 왼쪽 하단에 만듭니다."""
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

    def _build_explorer(self):
        """클래스 선택, 폴더 경로, 검색·필터와 이미지별 라벨 표를 담은 오른쪽 패널을 만듭니다."""
        self.right_panel_wgt = QWidget()
        self.right_panel_wgt.setMinimumWidth(320)
        self.main_spl.addWidget(self.right_panel_wgt)
        column = QVBoxLayout(self.right_panel_wgt)
        column.setContentsMargins(8, 0, 0, 0)
        column.setSpacing(10)
        controls_scroll = QScrollArea()
        controls_scroll.setObjectName("rightControlsScroll")
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        controls_scroll.setFrameShape(QFrame.NoFrame)
        column.addWidget(controls_scroll, 1)
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(10)
        controls_layout.setAlignment(Qt.AlignTop)
        controls_scroll.setWidget(controls)
        (
            self.labeling_frm,
            self.toggle_labeling_btn,
            self.labeling_body_wgt,
            form,
        ) = section("라벨링")
        self.labeling_frm.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        controls_layout.addWidget(self.labeling_frm)
        self.class_cmb = QComboBox()
        self.class_cmb.setMinimumContentsLength(8)
        self.class_cmb.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.class_cmb.setPlaceholderText("클래스 선택")
        self.class_settings_btn = button("", icon="settings")
        self.class_settings_btn.setIconSize(QSize(16, 16))
        self.class_settings_btn.setToolTip("클래스 설정")
        self.class_settings_btn.setAccessibleName("클래스 설정")
        row(form, self.class_cmb, self.class_settings_btn).setStretch(0, 1)
        self.class_info_lbl = label("클래스 0개", "muted")
        self.class_info_lbl.setWordWrap(True)
        form.addWidget(self.class_info_lbl)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        form.addWidget(divider)
        self.selected_label_info_lbl = label("선택 라벨 0개")
        form.addWidget(self.selected_label_info_lbl)
        self.selected_label_center_lbl = label("Center: —", "muted")
        self.selected_label_size_lbl = label("Size: —", "muted")
        row(form, self.selected_label_center_lbl, self.selected_label_size_lbl, None).setSpacing(12)

        (
            self.image_effect_frm,
            self.toggle_image_effect_btn,
            self.image_effect_body_wgt,
            form,
        ) = section("영상 보정·분석")
        self.image_effect_frm.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        controls_layout.addWidget(self.image_effect_frm)

        self.image_effect_tabs = QTabWidget()
        self.image_effect_tabs.setObjectName("imageEffectTabs")
        self.image_effect_tabs.setDocumentMode(False)
        self.image_effect_tabs.setMinimumWidth(0)
        self.image_effect_tabs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        form.addWidget(self.image_effect_tabs)

        basic_effect_page = QWidget()
        basic_effect_page.setMinimumWidth(0)
        basic_effect_page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        basic_effect_form = QVBoxLayout(basic_effect_page)
        basic_effect_form.setContentsMargins(8, 8, 8, 8)
        basic_effect_form.setSpacing(6)

        def add_split_row(left_label, left_spin, right_label=None, right_spin=None):
            line = QHBoxLayout()
            line.setSpacing(8)
            for caption, spin in ((left_label, left_spin), (right_label, right_spin)):
                cell = QWidget()
                cell.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
                line.addWidget(cell, 1)
                if caption is None:
                    continue
                field = QHBoxLayout(cell)
                field.setContentsMargins(0, 0, 0, 0)
                field.setSpacing(4)
                caption.setFixedWidth(64)
                field.addWidget(caption)
                field.addWidget(spin, 1)
            basic_effect_form.addLayout(line)

        self.blur_x_chk = QCheckBox("X Blur")
        self.blur_x_spin = QSpinBox()
        self.blur_x_spin.setRange(1, 50)
        self.blur_x_spin.setValue(3)
        self.blur_x_spin.setEnabled(False)
        self.blur_x_spin.setMinimumWidth(48)
        self.blur_y_chk = QCheckBox("Y Blur")
        self.blur_y_spin = QSpinBox()
        self.blur_y_spin.setRange(1, 50)
        self.blur_y_spin.setValue(3)
        self.blur_y_spin.setEnabled(False)
        self.blur_y_spin.setMinimumWidth(48)
        add_split_row(self.blur_x_chk, self.blur_x_spin, self.blur_y_chk, self.blur_y_spin)

        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(50, 300)
        self.contrast_slider.setValue(100)
        self.contrast_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.contrast_slider.setFixedHeight(20)
        self.contrast_spin = QDoubleSpinBox()
        self.contrast_spin.setRange(0.5, 3.0)
        self.contrast_spin.setValue(1.0)
        self.contrast_spin.setSingleStep(0.1)
        self.contrast_spin.setMinimumWidth(72)
        contrast_label = label("Contrast")
        contrast_label.setFixedWidth(64)
        contrast_row = row(
            basic_effect_form, contrast_label, self.contrast_slider, self.contrast_spin
        )
        contrast_row.setStretch(1, 4)
        contrast_row.setStretch(2, 1)

        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.brightness_slider.setValue(0)
        self.brightness_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.brightness_slider.setFixedHeight(20)
        self.brightness_spin = QSpinBox()
        self.brightness_spin.setRange(-100, 100)
        self.brightness_spin.setValue(0)
        self.brightness_spin.setMinimumWidth(72)
        brightness_label = label("Brightness")
        brightness_label.setFixedWidth(64)
        brightness_row = row(
            basic_effect_form,
            brightness_label,
            self.brightness_slider,
            self.brightness_spin,
        )
        brightness_row.setStretch(1, 4)
        brightness_row.setStretch(2, 1)

        self.clahe_slider = QSlider(Qt.Horizontal)
        self.clahe_slider.setRange(0, 100)
        self.clahe_slider.setValue(0)
        self.clahe_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.clahe_slider.setFixedHeight(20)
        self.clahe_spin = QDoubleSpinBox()
        self.clahe_spin.setRange(0.0, 10.0)
        self.clahe_spin.setValue(0.0)
        self.clahe_spin.setSingleStep(0.5)
        self.clahe_spin.setMinimumWidth(72)
        clahe_label = label("CLAHE")
        clahe_label.setFixedWidth(64)
        clahe_row = row(
            basic_effect_form, clahe_label, self.clahe_slider, self.clahe_spin
        )
        clahe_row.setStretch(1, 4)
        clahe_row.setStretch(2, 1)

        self.clahe_tile_spin = QSpinBox()
        self.clahe_tile_spin.setRange(1, 32)
        self.clahe_tile_spin.setValue(8)
        self.clahe_tile_spin.setMinimumWidth(48)
        clahe_tile_label = label("CLAHE Tile")
        add_split_row(clahe_tile_label, self.clahe_tile_spin)

        self.defect_enhance_chk = QCheckBox("Directional Edge")
        basic_effect_form.addWidget(self.defect_enhance_chk)
        self.defect_kernel_spin = QSpinBox()
        self.defect_kernel_spin.setRange(1, 31)
        self.defect_kernel_spin.setValue(3)
        self.defect_kernel_spin.setSingleStep(2)
        self.defect_kernel_spin.setMinimumWidth(48)
        add_split_row(label("커널 K"), self.defect_kernel_spin)

        self.defect_filter_chk = QCheckBox("BBoxMask")
        basic_effect_form.addWidget(self.defect_filter_chk)
        self.mask_threshold_spin = QSpinBox()
        self.mask_min_size_spin = QSpinBox()
        for title, spin, maximum, default in (
            ("Thr:", self.mask_threshold_spin, 255, 24),
            ("Min:", self.mask_min_size_spin, 100, 3),
        ):
            spin.setRange(1, maximum)
            spin.setValue(default)
            spin.setMinimumWidth(54)
            spin.setAccessibleName(title)
            spin.setEnabled(False)
            self.defect_filter_chk.toggled.connect(spin.setEnabled)
        threshold_label = label(self.mask_threshold_spin.accessibleName())
        min_size_label = label(self.mask_min_size_spin.accessibleName())
        min_size_label.setWordWrap(True)
        add_split_row(threshold_label, self.mask_threshold_spin, min_size_label, self.mask_min_size_spin)
        basic_effect_form.addStretch()
        self.image_effect_tabs.addTab(basic_effect_page, "기본 · 마스크")

        cnr_effect_page = QWidget()
        cnr_effect_form = QVBoxLayout(cnr_effect_page)
        cnr_effect_form.setContentsMargins(6, 4, 6, 4)
        cnr_effect_form.setSpacing(4)

        self.cnr_filter_chk = QCheckBox("CNR 필터 사용")
        cnr_effect_form.addWidget(self.cnr_filter_chk)

        self.cnr_mode_cmb = QComboBox()
        self.cnr_mode_cmb.addItems(["픽셀 컬러맵", "이상 픽셀만"])
        self.cnr_mode_cmb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        display_mode_label = label("표시 방식")
        display_mode_label.setFixedWidth(64)
        mode_row = row(cnr_effect_form, display_mode_label, self.cnr_mode_cmb)
        mode_row.setStretch(1, 1)

        self.cnr_sensitivity_spin = QDoubleSpinBox()
        self.cnr_sensitivity_spin.setRange(0.1, 6.0)
        self.cnr_sensitivity_spin.setValue(1.0)
        self.cnr_sensitivity_spin.setSingleStep(0.1)
        self.cnr_sensitivity_spin.setMinimumWidth(64)
        self.cnr_sensitivity_spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cnr_margin_spin = QDoubleSpinBox()
        self.cnr_margin_spin.setRange(1, 100)
        self.cnr_margin_spin.setValue(5)
        self.cnr_margin_spin.setDecimals(0)
        self.cnr_margin_spin.setSuffix(" px")
        self.cnr_margin_spin.setMinimumWidth(64)
        self.cnr_margin_spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        sensitivity_label = label("민감도")
        sensitivity_label.setFixedWidth(64)
        margin_label = label("배경 링")
        margin_label.setFixedWidth(64)
        sensitivity_row = row(
            cnr_effect_form,
            sensitivity_label,
            self.cnr_sensitivity_spin,
            margin_label,
            self.cnr_margin_spin,
        )
        sensitivity_row.setStretch(1, 1)
        sensitivity_row.setStretch(3, 1)
        cnr_effect_form.addStretch()
        self.image_effect_tabs.addTab(cnr_effect_page, "CNR 분석")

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
        for folder_button in (
            self.explorer_image_folder_btn,
            self.explorer_label_folder_btn,
        ):
            folder_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.explorer_image_folder_btn.clicked.connect(self.open_image_folder_btn.click)
        self.explorer_label_folder_btn.clicked.connect(self.open_label_folder_btn.click)
        for field in (self.image_path_le, self.label_path_le):
            field.hide()

        self.file_filter_cmb = QComboBox()
        self.file_filter_cmb.setFixedWidth(140)
        self.file_filter_cmb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.file_filter_cmb.addItems(["전체 이미지", "라벨 있음", "라벨 없음"])
        self.rescan_files_btn = button("재검색")
        self.rescan_files_btn.setFixedWidth(72)
        row(form, self.explorer_image_folder_btn, self.explorer_label_folder_btn, self.rescan_files_btn)

        self.file_search_le = QLineEdit(placeholderText="파일명 검색")
        self.file_search_le.setClearButtonEnabled(True)
        row(form, self.file_filter_cmb, self.file_search_le)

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
        self.export_format_cmb = QComboBox()
        self.export_format_cmb.addItems([
            "YOLO (TXT)",
            "Pascal VOC (XML)",
            "COCO (JSON)",
            "MOT Challenge (TXT)",
        ])
        self.export_format_cmb.setEnabled(False)
        self.export_btn = button("내보내기")
        self.export_btn.setEnabled(False)
        row(form, self.export_format_cmb, self.export_btn)

    def _build_status_bar(self, root: QVBoxLayout) -> None:
        """작업 상태·로그·프로젝트·이미지 수·포인터 좌표·배율을 보여줄 하단 상태 표시줄을 만듭니다."""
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
        self.cursor_position_lbl = label("X: —    Y: —    RGB: —", "muted")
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

    # ---------------------------------------------------------------------------
    # 상태 표시줄 갱신
    # ---------------------------------------------------------------------------
    @property
    def display_canvas(self) -> ImageCanvas:
        """현재 확대·축소 버튼이 제어하는 캔버스입니다."""
        return self.review_canvas if self.image_canvas.isHidden() else self.image_canvas

    def _show_image_size(self, rect) -> None:
        """이미지 너비·높이를 표시하고 이미지가 없으면 폴더 열기 안내를 보여줍니다."""
        self.empty_image_lbl.setVisible(rect.isEmpty())
        self.image_size_lbl.setText(
            "— × —" if rect.isEmpty() else f"{rect.width():.0f} × {rect.height():.0f}"
        )

    def _show_zoom(self, scale: float) -> None:
        """현재 확대 배율을 도구 모음과 상태 표시줄에 백분율로 표시합니다."""
        self.zoom_level_lbl.setText(f"{scale:.0%}")
        self.zoom_status_lbl.setText(f"Zoom: {scale:.0%}")

    # ---------------------------------------------------------------------------
    # 창 이벤트와 전체 화면
    # ---------------------------------------------------------------------------
    def eventFilter(self, watched, event):
        """캔버스 크기에 맞춰 상단 탐색 버튼의 위치를 갱신합니다."""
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
        """전체 화면으로 전환하거나 전체 화면 진입 전의 창 상태로 돌아갑니다."""
        window = self.window()
        if window.isFullScreen():
            self._restore_window()
            return
        self._was_maximized = window.isMaximized()
        window.showFullScreen()

    def _restore_window(self) -> None:
        """전체 화면 또는 최대화 상태를 해제하고 이전 창 상태에 맞춰 복원합니다."""
        window = self.window()
        if window.isFullScreen() and self._was_maximized:
            window.showMaximized()
        elif window.isFullScreen() or window.isMaximized():
            window.showNormal()


# ---------------------------------------------------------------------------
# 단독 미리보기
# ---------------------------------------------------------------------------
def main() -> int:
    """라벨링 창을 열고 Qt 이벤트 루프의 종료 코드를 반환합니다."""
    app = QApplication(sys.argv)
    window = MainUI()
    QShortcut("F11", window, activated=window._toggle_fullscreen)
    QShortcut("Esc", window, activated=window._restore_window)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
