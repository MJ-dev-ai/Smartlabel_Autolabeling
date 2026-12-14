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
    return panel, layout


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
        self.setObjectName("studio")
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
        self.canvas = ImageCanvas(self, class_names=self.class_names)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 4)
        root.setSpacing(10)
        self.logo = QLabel()
        self.logo.setAccessibleName("로고 영역")
        self.logo.setFixedHeight(28)
        self.logo.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        root.addWidget(self.logo)

        self.project = button("프로젝트 열기", icon="project")
        self.image_btn = button("이미지 폴더", icon="images")
        self.label_btn = button("라벨 폴더", icon="labels")
        for control in (self.image_btn, self.label_btn):
            control.setMinimumWidth(98)
        self.prev = button("이전", icon="previous")
        self.next = button("다음", icon="next")
        self.position = label("0 / 0")
        self.position.setAlignment(Qt.AlignCenter)
        self.position.setMinimumWidth(78)
        self.scale = label("100%")
        self.scale.setAlignment(Qt.AlignCenter)
        self.scale.setMinimumWidth(56)
        self.state_label = StatusLabel()
        self.state_label.setMinimumWidth(58)
        self.save_btn = button("저장", accent=True, icon="save")
        self.zoom_out_btn = button("", icon="zoom_out")
        self.zoom_in_btn = button("", icon="zoom_in")
        self.fit_btn = button("Fit", icon="fit")
        self.settings_btn = button("", icon="settings")
        for control, name in (
            (self.zoom_out_btn, "축소"),
            (self.zoom_in_btn, "확대"),
            (self.settings_btn, "설정"),
        ):
            control.setFixedWidth(36)
            control.setToolTip(name)
            control.setAccessibleName(name)
            control.setStyleSheet("padding: 0;")
        for control in (self.prev, self.next, self.save_btn, self.fit_btn):
            control.setMinimumWidth(64)
        self._was_maximized = False
        self.fullscreen_key = QShortcut("F11", self, activated=self._toggle_fullscreen)
        self.escape_key = QShortcut("Esc", self, activated=self._restore_window)
        self.zoom_out_btn.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.15))
        self.zoom_in_btn.clicked.connect(lambda: self.canvas.zoom_by(1.15))
        self.fit_btn.clicked.connect(self.canvas.fit_image)
        top = QHBoxLayout()
        top.setSpacing(12)
        root.addLayout(top)
        self._file_controls = row(
            top, self.project, self.image_btn, self.label_btn, self.save_btn
        )
        top.addSpacing(0)
        self._nav_gap = top.itemAt(1).spacerItem()
        self._navigation = row(top, self.prev, self.position, self.next)
        top.addStretch()
        row(top, self.zoom_out_btn, self.scale, self.zoom_in_btn, self.fit_btn, self.settings_btn)
        self._top = top
        self.top_divider = QFrame()
        self.top_divider.setObjectName("topDivider")
        self.top_divider.setFixedHeight(1)
        root.addWidget(self.top_divider)
        self.splitter = QSplitter(Qt.Horizontal)
        root.addWidget(self.splitter, 1)
        self._build_controls(model_names)
        self.splitter.addWidget(self.canvas)
        self.empty = label("이미지 폴더를 열어 시작하세요", "muted")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setAttribute(Qt.WA_TransparentForMouseEvents)
        QVBoxLayout(self.canvas.viewport()).addWidget(self.empty)
        self.canvas.image_size_changed.connect(self._show_image_size)
        self._build_explorer()
        self.splitter.setHandleWidth(4)
        self.splitter.setCollapsible(1, False)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([286, 800, 412])
        self.canvas.installEventFilter(self)
        self._build_status_bar(root)
        self.canvas.zoom_changed.connect(self._show_zoom)
        self.canvas.pointer_moved.connect(self._show_pointer)

    def eventFilter(self, watched, event):
        if watched is self.canvas and event.type() in (QEvent.Move, QEvent.Resize):
            center = self.canvas.x() + self.canvas.width() // 2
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
        self.empty.setVisible(rect.isEmpty())
        self.dimensions.setText(
            "— × —" if rect.isEmpty() else f"{rect.width():.0f} × {rect.height():.0f}"
        )

    def _show_zoom(self, scale: float) -> None:
        self.scale.setText(f"{scale:.0%}")
        self.zoom_status.setText(f"Zoom: {scale:.0%}")

    def _show_pointer(self, point) -> None:
        if self.empty.isHidden() and self.canvas.sceneRect().contains(point):
            self.coords.setText(f"X: {int(point.x())}    Y: {int(point.y())}")
        else:
            self.coords.setText("X: —    Y: —")

    def _build_status_bar(self, root: QVBoxLayout) -> None:
        self.status_bar = QFrame()
        self.status_bar.setObjectName("statusBar")
        root.addWidget(self.status_bar)
        bar = QHBoxLayout(self.status_bar)
        bar.setContentsMargins(8, 6, 8, 6)
        bar.setSpacing(12)
        self.log_line = label("프로젝트 YAML 또는 이미지 폴더를 열어주세요.")
        self.log_line.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.log_line.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.project_name = label("기본 프로젝트", "title")
        self.project_name.setMinimumWidth(0)
        self.project_name.setMaximumWidth(260)
        self.summary = label("이미지 없음    ·    미저장 0장")
        self.summary.setMinimumWidth(0)
        self.summary.setMaximumWidth(380)
        self.coords = label("X: —    Y: —", "muted")
        self.dimensions = label("— × —", "muted")
        self.zoom_status = label("Zoom: 100%")
        bar.addWidget(self.state_label)
        for widget in (
            self.log_line,
            self.project_name,
            self.summary,
            self.dimensions,
            self.coords,
            self.zoom_status,
        ):
            divider = QFrame()
            divider.setFrameShape(QFrame.VLine)
            divider.setFixedWidth(1)
            divider.setObjectName("statusDivider")
            bar.addWidget(divider)
            bar.addWidget(widget, 1 if widget is self.log_line else 0)

    def _build_controls(self, model_names: list[str] | None) -> None:
        left = QWidget()
        left.setMinimumWidth(250)
        self.splitter.addWidget(left)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(8)
        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        column.addWidget(self.controls_scroll, 1)
        side = QWidget()
        side.setObjectName("controls")
        self.controls_scroll.setWidget(side)
        stack = QVBoxLayout(side)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(10)
        panel, form = section("라벨링")
        stack.addWidget(panel)
        self.classes = QComboBox()
        self.classes.setMinimumContentsLength(8)
        self.classes.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.classes.setPlaceholderText("클래스 선택")
        for i, name in enumerate(self.class_names):
            self.classes.addItem(f"{i}:  {name}")
            self.classes.setItemData(
                i, label_color[i % len(label_color)], Qt.DecorationRole
            )
        if self.class_names:
            self.classes.setCurrentIndex(0)
        form.addWidget(self.classes)
        names = ", ".join(self.class_names[:4])
        if len(self.class_names) > 4:
            names += " …"
        self.class_info = label(
            f"총 {len(self.class_names)}개  ·  {names}" if names else "총 0개", "muted"
        )
        self.class_info.setToolTip("\n".join(self.class_names))
        self.class_info.setWordWrap(True)
        form.addWidget(self.class_info)

        panel, form = section("오토라벨링")
        stack.addWidget(panel)
        form.addWidget(label("01   초기 라벨 생성", "title"))
        self.backbone_info = label("UniADet · DINOv3 (고정)", "muted")
        form.addWidget(self.backbone_info)
        self.train = button("초기 라벨 생성 시작")
        form.addWidget(self.train)
        form.addSpacing(9)
        self.pending = label("02   사용자 검수   ·   0개 대기", "title")
        form.addWidget(self.pending)
        self.review_info = label("0 / 0개 처리", "muted")
        self.review_info.setWordWrap(True)
        form.addWidget(self.review_info)
        self.progress = QProgressBar(textVisible=False, value=0)
        form.addWidget(self.progress)
        self.review_btn = button("검수 시작")
        form.addWidget(self.review_btn)
        self.decisions = QWidget()
        choices = QVBoxLayout(self.decisions)
        choices.setContentsMargins(0, 0, 0, 0)
        choices.setSpacing(6)
        self.approve_btn = button("승인")
        self.reject_btn = button("반려")
        self.skip_btn = button("보류하고 다음으로")
        row(choices, self.approve_btn, self.reject_btn)
        choices.addWidget(self.skip_btn)
        form.addWidget(self.decisions)
        form.addSpacing(9)
        form.addWidget(label("03   재학습", "title"))
        form.addWidget(label("검출 모델", "muted"))
        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.model_combo.setAccessibleName("재학습 모델")
        self.model_combo.addItems(
            ["RT-DETRv4"] if model_names is None else model_names
        )
        self.model_combo.setPlaceholderText("재학습 모델 선택")
        form.addWidget(self.model_combo)
        form.addWidget(label("모델 저장 경로", "muted"))
        self.model_save_path = QLineEdit(str(WEIGHTS))
        self.model_save_path.setAccessibleName("모델 저장 경로")
        self.model_save_path.setPlaceholderText("저장 폴더 선택")
        self.model_save_path.setToolTip(self.model_save_path.text())
        self.model_save_path.textChanged.connect(self.model_save_path.setToolTip)
        self.model_browse_btn = button("", icon="project")
        self.model_browse_btn.setFixedWidth(40)
        self.model_browse_btn.setToolTip("모델 저장 폴더 선택")
        self.model_browse_btn.setAccessibleName("모델 저장 폴더 선택")
        self.model_browse_btn.clicked.connect(self._choose_model_folder)
        row(form, self.model_save_path, self.model_browse_btn).setStretch(0, 1)
        self.retrain = button("재학습 시작")
        form.addWidget(self.retrain)
        form.addSpacing(9)
        form.addWidget(label("04   오토라벨링", "title"))
        self.confidence = QDoubleSpinBox(maximum=1, singleStep=0.05, value=0.50)
        self.iou = QDoubleSpinBox(maximum=1, singleStep=0.05, value=0.45)
        for spin in (self.confidence, self.iou):
            spin.setFixedWidth(100)
        row(form, label("Confidence"), None, self.confidence)
        row(form, label("IoU"), None, self.iou)
        self.auto = button("오토라벨링 시작", accent=True)
        form.addWidget(self.auto)
        stack.addStretch()
        self._build_auto_results(column)

    def _build_auto_results(self, column: QVBoxLayout) -> None:
        """설정 영역의 스크롤과 독립적으로 결과를 왼쪽 하단에 고정합니다."""
        self.auto_results = QFrame()
        self.auto_results.setObjectName("autoResults")
        column.addWidget(self.auto_results)
        results = QVBoxLayout(self.auto_results)
        results.setContentsMargins(10, 10, 10, 10)
        results.setSpacing(7)
        self.auto_percent = label("0%", "status")
        row(results, label("오토라벨링 결과", "title"), None, self.auto_percent)
        self.auto_progress = QProgressBar(textVisible=False, value=0)
        self.auto_progress.setAccessibleName("오토라벨링 진행률")
        results.addWidget(self.auto_progress)
        self.auto_images = label("0 / 0장")
        self.auto_labels = label("0개")
        self.auto_pending = label("0개")
        row(results, label("처리 이미지", "muted"), None, self.auto_images)
        row(results, label("생성 라벨", "muted"), None, self.auto_labels)
        row(results, label("검수 대기", "muted"), None, self.auto_pending)
        self.auto_results.setFixedHeight(self.auto_results.sizeHint().height())

    def _choose_model_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "모델 저장 폴더 선택", self.model_save_path.text()
        )
        if folder:
            self.model_save_path.setText(str(Path(folder)))

    def _build_explorer(self):
        panel, form = section("File Explorer")
        panel.layout().setContentsMargins(8, 0, 0, 0)
        self.splitter.addWidget(panel)
        panel.setMinimumWidth(245)
        self.explorer_image_btn = button("이미지 폴더")
        self.explorer_label_btn = button("라벨 폴더")
        self.image_path = QLineEdit(readOnly=True, placeholderText="선택 안 됨")
        self.label_path = QLineEdit(readOnly=True, placeholderText="선택 안 됨")
        for trigger, field, source in (
            (self.explorer_image_btn, self.image_path, self.image_btn),
            (self.explorer_label_btn, self.label_path, self.label_btn),
        ):
            trigger.setFixedWidth(100)
            trigger.clicked.connect(source.click)
            field.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            row(form, trigger, field).setStretch(1, 1)
        form.addSpacing(4)
        self.search = QLineEdit(placeholderText="파일명 검색")
        self.search.setClearButtonEnabled(True)
        form.addWidget(self.search)
        self.filter = QComboBox()
        self.filter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.filter.addItems(["전체 이미지", "라벨 있음", "라벨 없음"])
        self.filter.addItems(
            [f"{i}:  {name}" for i, name in enumerate(self.class_names)]
        )
        form.addWidget(self.filter)
        self.table = QTableView()
        self.file_model = QStandardItemModel(self.table)
        compact = len(self.class_names) > 5
        headers = [
            f"{i:02}" if compact else name for i, name in enumerate(self.class_names)
        ]
        self.file_model.setHorizontalHeaderLabels(["이미지명", "합계", *headers])
        self.table.setModel(self.file_model)
        self.table.setEditTriggers(QTableView.NoEditTriggers)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setHorizontalScrollMode(QTableView.ScrollPerPixel)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(30)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(32)
        header.setSectionResizeMode(QHeaderView.Interactive)
        self.table.setColumnWidth(0, 122)
        self.table.setColumnWidth(1, 48)
        for i, name in enumerate(self.class_names):
            header_item = self.file_model.horizontalHeaderItem(i + 2)
            header_item.setToolTip(f"{i}: {name}")
            header_item.setForeground(label_color[i % len(label_color)].lighter(125))
            self.table.setColumnWidth(
                i + 2,
                42
                if compact
                else max(56, header.fontMetrics().horizontalAdvance(name) + 18),
            )
        form.addWidget(self.table, 1)
        self.totals = label("표시 0 / 0장    전체 라벨 0개", "muted")
        form.addWidget(self.totals)
        self.rescan_btn = button("재검색")
        form.addWidget(self.rescan_btn)


def main() -> int:
    """라벨링 창을 열고 Qt 이벤트 루프의 종료 코드를 반환합니다."""
    app = QApplication(sys.argv)
    window = MainUI()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
