"""설정 대화상자의 범주 목록과 편집 화면을 구성합니다."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QKeySequenceEdit, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSpinBox,
    QStackedWidget, QStyledItemDelegate, QTabWidget, QVBoxLayout, QWidget,
)


class ClassItemDelegate(QStyledItemDelegate):
    """이름은 기본 목록 편집기를 사용하고 고정 ID는 행 오른쪽에 작게 표시합니다."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if option.rect.isValid():
            width = option.rect.width() - self._id_width(option, index)
            option.text = option.fontMetrics.elidedText(option.text, Qt.ElideRight, max(0, width - 8))

    def _id_width(self, option, index):
        return option.fontMetrics.horizontalAdvance(f"ID {index.row()}") + 16

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        painter.save()
        font = option.font
        font.setPointSizeF(max(7, font.pointSizeF() - 1))
        painter.setFont(font)
        painter.setPen(option.palette.color(QPalette.Text))
        painter.setOpacity(0.7)
        painter.drawText(option.rect.adjusted(0, 0, -8, 0), Qt.AlignRight | Qt.AlignVCenter,
                         f"ID {index.row()}")
        painter.restore()

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect.adjusted(0, 0, -self._id_width(option, index), 0))

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setHeight(max(30, size.height()))
        return size


class SettingsUI(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("설정")
        self.resize(730, 490)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.parameter_list, self.parameter_pages = self._add_tab("작업 설정")
        self.shortcut_list, self.shortcut_pages = self._add_tab("단축키")
        self.fields = {}
        self.key_edits = {}
        self.choices = {}

        self._add_parameter_group("프로젝트 환경")
        general = self._add_page(self.parameter_list, self.parameter_pages, "일반")
        self._add_choice(general, "theme", "화면 테마", [
            ("라이트", "light"), ("다크", "dark"), ("시스템 설정 따르기", "system"),
        ])
        form = self._add_page(self.parameter_list, self.parameter_pages, "경로")
        self.path_edits = {}
        self.path_buttons = {}
        for key, title in (
            ("runs", "새 실행 결과 폴더"), ("logs", "로그 폴더"),
            ("projects", "프로젝트 열기 폴더"), ("images", "이미지 열기 기본 폴더"),
            ("exports", "라벨 내보내기 기본 폴더"), ("models", "RT-DETR 가중치 폴더"),
            ("prompt_weights", "PET-DINO 가중치 파일"), ("bert_path", "BERT 모델 폴더"),
        ):
            row = QHBoxLayout()
            field = QLineEdit(readOnly=True)
            field.setAccessibleName(title)
            button = QPushButton("찾기")
            button.setAccessibleName(f"{title} 찾기")
            row.addWidget(field, 1)
            row.addWidget(button)
            form.addRow(title, row)
            self.path_edits[key] = field
            self.path_buttons[key] = button

        self._add_parameter_group("라벨링·검수")
        self.add_class_btn = QPushButton("추가")
        labeling_form = self._add_page(self.parameter_list, self.parameter_pages, "라벨링")
        header = QHBoxLayout()
        header.addWidget(QLabel("클래스"), 1)
        header.addWidget(self.add_class_btn)
        labeling_form.addRow(header)
        self.class_list = QListWidget()
        self.class_list.setAccessibleName("클래스 목록")
        self.class_list.setDragDropMode(QListWidget.InternalMove)
        self.class_list.setDefaultDropAction(Qt.MoveAction)
        self.class_list.setDropIndicatorShown(True)
        self.class_list.setEditTriggers(QListWidget.DoubleClicked | QListWidget.EditKeyPressed)
        self.class_list.setItemDelegate(ClassItemDelegate(self.class_list))
        labeling_form.addRow(self.class_list)

        for title, fields in (
            ("라벨링", (
                ("inside_margin", "박스 선택 경계 · 안쪽", 0, 100, 0, " px"),
                ("outside_margin", "박스 선택 경계 · 바깥쪽", 0, 100, 0, " px"),
                ("zoom_factor", "휠 한 단계 확대 배율", 1.01, 3, 2, " 배"),
            )),
            ("검수", (
                ("grid_default", "기본 그리드 한 변의 칸 수", 1, 12, 0, ""),
                ("view_margin", "확대 화면 여백", 0, 512, 0, " px"),
                ("review_margin", "라벨 검수 박스 주변 여백", 0, 4096, 0, " px"),
            )),
            ("PET-DINO 설정", (
                ("prompt_margin", "시각 프롬프트 박스 여백", 0, 4096, 0, " px"),
                ("initial_ratio", "생성 비율", 0.1, 100, 1, " %"),
                ("prompt_confidence", "PET-DINO 최소 신뢰도", 0, 1, 2, ""),
            )),
            ("RT-DETR 설정", (
                ("validation_ratio", "검증 데이터 비율", 0, 99.9, 1, " %"),
                ("batch_size", "학습 배치 크기", 1, 4096, 0, " 장"),
                ("lr", "기본 학습률", 0.000001, 1, 6, ""),
                ("backbone_lr", "백본 학습률", 0.000001, 1, 6, ""),
                ("retrain_ratio", "재학습 학습률 배율", 0.001, 10, 3, " 배"),
                ("target_steps", "목표 학습 스텝", 1, 1000000, 0, ""),
                ("max_epochs", "최대 에폭", 1, 100000, 0, ""),

                ("validation_freq", "검증 주기", 1, 100000, 0, " 에폭"),
                ("checkpoint_freq", "체크포인트 저장 주기", 1, 100000, 0, " 에폭"),
            )),
            ("사용자 검수 설정", (
                ("user_view_margin", "검수 이미지 확대 여백", 0, 512, 0, " px"),
                ("user_confidence", "검수 기본 Confidence", 0, 1, 2, ""),
            )),
        ):
            if title == "PET-DINO 설정":
                self._add_parameter_group("오토라벨링")
            form = labeling_form if title == "라벨링" else self._add_page(self.parameter_list, self.parameter_pages, title)
            if title == "라벨링":
                self._add_choice(form, "interpolate", "확대 시 보간", [("끄기", False), ("켜기", True)])
            elif title == "검수":
                self._add_choice(form, "grid_order", "그리드 셀 이동 순서", [("세로 우선", "column"), ("가로 우선", "row")])
            elif title == "RT-DETR 설정":
                self._add_choice(form, "model_size", "검출 모델", [])
                self._add_choice(form, "imgsz", "입력 해상도", [])
            for key, text, low, high, decimals, suffix in fields:
                if decimals:
                    field = QDoubleSpinBox()
                    field.setDecimals(decimals)
                    field.setSingleStep(10 ** -decimals)
                else:
                    field = QSpinBox()
                field.setRange(low, high)
                field.setSuffix(suffix)
                field.setAccessibleName(text)
                form.addRow(text, field)
                self.fields[key] = field

        self.shortcut_forms = {}
        for title in ("파일", "라벨 편집", "화면", "탐색", "클래스"):
            form = self._add_page(self.shortcut_list, self.shortcut_pages, title)
            header = QHBoxLayout()
            header.addWidget(QLabel("기본 키"), 1)
            header.addWidget(QLabel("보조 키"), 1)
            form.addRow("동작", header)
            self.shortcut_forms[title] = form

        self.error_lbl = QLabel()
        self.error_lbl.setWordWrap(True)
        layout.addWidget(self.error_lbl)
        buttons = QDialogButtonBox()
        self.apply_btn = buttons.addButton("적용", QDialogButtonBox.AcceptRole)
        self.cancel_btn = buttons.addButton("취소", QDialogButtonBox.RejectRole)
        layout.addWidget(buttons)

    def _add_choice(self, form, key, title, choices):
        combo = QComboBox()
        for text, value in choices:
            combo.addItem(text, value)
        combo.setAccessibleName(title)
        form.addRow(title, combo)
        self.choices[key] = combo

    def _add_tab(self, title):
        page = QWidget()
        layout = QHBoxLayout(page)
        categories = QListWidget()
        categories.setMinimumWidth(categories.fontMetrics().horizontalAdvance("PET-DINO · 초기 후보 생성") + 28)
        categories.setMaximumWidth(categories.minimumWidth())
        stack = QStackedWidget()
        layout.addWidget(categories)
        layout.addWidget(stack, 1)
        self.tabs.addTab(page, title)
        return categories, stack

    def _add_parameter_group(self, title):
        item = QListWidgetItem(self.parameter_list)
        item.setFlags(Qt.NoItemFlags)
        heading = QLabel(title)
        heading.setProperty("kind", "title")
        heading.setContentsMargins(4, 8, 0, 4)
        item.setSizeHint(heading.sizeHint())
        self.parameter_list.setItemWidget(item, heading)

    def _add_page(self, categories, stack, title, button=None):
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        body = QWidget()
        form = QFormLayout(body)
        form.setContentsMargins(14, 12, 14, 12)
        heading = QLabel(title)
        heading.setProperty("kind", "title")
        header = QHBoxLayout()
        header.addWidget(heading, 1)
        if button is not None:
            header.addWidget(button)
        form.addRow(header)
        area.setWidget(body)
        item = QListWidgetItem(title, categories)
        item.setData(Qt.UserRole, stack.addWidget(area))
        return form

    def add_shortcut_row(self, form, title, slots_by_action):
        """단축키 한 행에 표시할 기본·보조 키 입력 위젯을 만듭니다."""
        row = QHBoxLayout()
        form.addRow(title, row)
        for action_id, slots, tooltip in slots_by_action:
            self.key_edits[action_id] = []
            for _ in range(slots):
                edit = QKeySequenceEdit()
                edit.setMaximumSequenceLength(1)
                edit.setClearButtonEnabled(True)
                edit.setFinishingKeyCombinations([])
                column = row.count()
                if column < 2:
                    role = "기본 키" if column == 0 else "보조 키"
                    row.addWidget(edit, 1)
                else:
                    role = "추가 키"
                    form.addRow(role, edit)
                edit.setAccessibleName(f"{title} · {role}")
                edit.setToolTip(tooltip)
                self.key_edits[action_id].append(edit)
