"""작업 액션의 단축키를 등록하고 지정된 범위에서 명령 시그널을 발생시킵니다."""

from collections.abc import Sequence

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QWidget


class WorkspaceShortcuts(QObject):
    window_requested = Signal(str)
    navigation_requested = Signal(str, int)
    canvas_requested = Signal(str, int)
    class_requested = Signal(str, int)

    def __init__(
        self, window: QWidget, input_widgets: tuple[QWidget, ...], reserved_keys: Sequence[QKeySequence],
        navigation_widgets: tuple[QWidget, ...] = (),
        review_mode_buttons: tuple[QWidget, ...] = (),
        review_controls: tuple[QWidget, ...] = (),
    ) -> None:
        super().__init__(window)
        self.actions: dict[str, QAction] = {}
        self.default_keys = {}
        self._reserved_keys = tuple(reserved_keys)
        workspace = (*input_widgets, *navigation_widgets, window)
        image_navigation = (*workspace, *review_mode_buttons)
        review_navigation = (*image_navigation, *review_controls)

        for action_id, label, key in (
            ("save", "저장", "Ctrl+S"), ("save_as", "다른 이름으로 저장", "Ctrl+Shift+S"),
            ("rescan", "다시 검색", "F5"), ("undo", "실행 취소", "Ctrl+Z"),
            ("redo", "다시 실행", "Ctrl+Y"), ("mark_normal", "정상으로 표시", "Ctrl+Return"),
            ("focus_search", "파일명 검색", "Ctrl+F"), ("fit_image", "화면 맞춤", "Ctrl+0"),
        ):
            self._register(action_id, label, (key,), self.window_requested, (action_id,))

        for action_id, label, key, target, value, widgets in (
            ("left", "왼쪽", "Left", "horizontal", -1, workspace),
            ("right", "오른쪽", "Right", "horizontal", 1, workspace),
            ("previous_page", "이전 이미지", "PgUp", "image", -1, ()),
            ("next_page", "다음 이미지", "PgDown", "image", 1, ()),
            ("previous_image", "이전 이미지", "Up", "image", -1, image_navigation),
            ("next_image", "다음 이미지", "Down", "image", 1, image_navigation),
            ("navigate_back", "이전 검수 대상", "A", "by_mode", -1, review_navigation),
            ("navigate_forward", "다음 검수 대상", "D", "by_mode", 1, review_navigation),
            ("first_image", "첫 이미지", "Home", "endpoint", 0, workspace),
            ("last_image", "마지막 이미지", "End", "endpoint", -1, workspace),
        ):
            self._register(action_id, label, (key,), self.navigation_requested, (target, value), widgets)

        for action_id, label, keys, operation, value in (
            ("zoom_in", "확대", ("Ctrl++", "Ctrl+=", "Ctrl+Shift++"), "zoom", 1),
            ("zoom_out", "축소", ("Ctrl+-",), "zoom", -1),
            ("extend_height", "이미지 높이로 확장", ("Q",), "extend_height", 0),
            ("delete_selected_labels", "선택한 라벨 삭제", ("Delete",), "delete_selected_labels", 0),
        ):
            self._register(action_id, label, keys, self.canvas_requested, (operation, value), workspace)

        self._register("delete_all_labels", "현재 이미지의 라벨 전체 삭제", ("Ctrl+E",),
                       self.canvas_requested, ("delete_all_labels", 0), image_navigation)

        for axis, name, modifier in (("width", "너비", ""), ("height", "높이", "Shift+")):
            for direction, key, sign in (("decrease", "[", -1), ("increase", "]", 1)):
                for size, prefix in ((1, "Ctrl+"), (5, "Ctrl+Alt+")):
                    self._register(
                        f"{direction}_{axis}_{size}", f"박스 {name} {sign * size:+d}px", (prefix + modifier + key,),
                        self.canvas_requested, (axis, sign * size), workspace,
                    )

        for digit in range(10):
            self._register(f"class_digit_{digit}", f"선택 클래스 숫자 {digit}", (str(digit),),
                           self.class_requested, ("digit", digit), input_widgets)
        for digit in range(1, 10):
            self._register(f"drawing_class_{digit - 1}", f"그리기 클래스 {digit - 1}", (f"Ctrl+{digit}",),
                           self.class_requested, ("drawing", digit - 1), workspace)

    def eventFilter(self, watched, event):
        # 그리드 크기 입력 중에도 이전·다음 검수 단축키는 QAction에서 처리합니다.
        if event.type() == QEvent.ShortcutOverride:
            key = QKeySequence(event.keyCombination())
            if any(key in self.actions[name].shortcuts() for name in ("navigate_back", "navigate_forward")):
                event.ignore()
                return True
        return super().eventFilter(watched, event)

    def _register(self, action_id, label, keys, signal, args, widgets=()) -> None:
        action = QAction(label, self)
        action.setObjectName(action_id)
        action.triggered.connect(lambda checked=False: signal.emit(*args))
        action.setShortcutContext(Qt.WidgetShortcut if widgets else Qt.WindowShortcut)
        for widget in widgets or (self.parent(),):
            widget.addAction(action)
        self.actions[action_id] = action
        self.set_shortcuts(action_id, keys)
        self.default_keys[action_id] = tuple(keys)

    def set_shortcuts(self, action_id: str, keys: Sequence[str]) -> None:
        """액션의 키 목록을 교체합니다. 빈 목록은 해제하며 충돌하면 기존 키를 유지합니다."""
        if action_id not in self.actions:
            raise KeyError(action_id)
        if isinstance(keys, str):
            raise TypeError("단축키는 문자열 목록으로 전달하세요.")
        self.apply_bindings({action_id: [QKeySequence.fromString(key, QKeySequence.PortableText) for key in keys]})

    def apply_bindings(self, changes: dict[str, list[QKeySequence]]) -> None:
        """전체 조합을 먼저 검사해 키 교환을 허용하고, 충돌하면 기존 설정을 유지합니다."""
        self.validate_bindings(changes)
        for action_id, keys in changes.items():
            self.actions[action_id].setShortcuts(keys)

    def validate_bindings(self, changes: dict[str, list[QKeySequence]]) -> None:
        occupied = {key: "창 단축키" for key in self._reserved_keys}
        for action_id, action in self.actions.items():
            for seq in changes.get(action_id, action.shortcuts()):
                name = seq.toString(QKeySequence.PortableText)
                if not name or seq.count() != 1:
                    raise ValueError("각 단축키에 유효한 키 조합 하나를 지정하세요.")
                if seq in occupied:
                    raise ValueError(f"{name} · {occupied[seq]} / {action.text()} 단축키가 겹칩니다.")
                occupied[seq] = action.text()
