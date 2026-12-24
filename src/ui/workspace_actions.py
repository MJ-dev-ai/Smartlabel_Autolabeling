"""작업 액션의 단축키를 등록하고 지정된 범위에서 명령 시그널을 발생시킵니다."""

from collections.abc import Sequence

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QWidget


class WorkspaceShortcuts(QObject):
    window_requested = Signal(str)
    navigation_requested = Signal(str, int)
    canvas_requested = Signal(str, int)
    class_requested = Signal(str, int)

    def __init__(
        self, window: QWidget, input_widgets: tuple[QWidget, ...], reserved_keys: Sequence[QKeySequence],
    ) -> None:
        super().__init__(window)
        self.actions: dict[str, QAction] = {}
        self._reserved_keys = tuple(reserved_keys)
        workspace = (*input_widgets, window)

        for action_id, label, key in (
            ("save", "저장", "Ctrl+S"), ("save_as", "다른 이름으로 저장", "Ctrl+Shift+S"),
            ("rescan", "다시 검색", "F5"), ("undo", "실행 취소", "Ctrl+Z"),
            ("redo", "다시 실행", "Ctrl+Y"), ("mark_normal", "정상으로 표시", "Ctrl+Return"),
            ("focus_search", "파일명 검색", "Ctrl+F"), ("fit_image", "화면 맞춤", "Ctrl+0"),
        ):
            self._register(action_id, label, (key,), self.window_requested, (action_id,))

        for action_id, label, key, target, value, widgets in (
            ("previous_page", "이전 이미지", "PgUp", "image", -1, ()),
            ("next_page", "다음 이미지", "PgDown", "image", 1, ()),
            ("previous_image", "이전 이미지", "Up", "image", -1, workspace),
            ("next_image", "다음 이미지", "Down", "image", 1, workspace),
            ("navigate_back", "이전 검수 대상", "A", "by_mode", -1, workspace),
            ("navigate_forward", "다음 검수 대상", "D", "by_mode", 1, workspace),
            ("first_image", "첫 이미지", "Home", "endpoint", 0, workspace),
            ("last_image", "마지막 이미지", "End", "endpoint", -1, workspace),
        ):
            self._register(action_id, label, (key,), self.navigation_requested, (target, value), widgets)

        for action_id, label, keys, operation, value in (
            ("fit_region", "현재 영역 맞춤", ("Left",), "fit_region", 0),
            ("zoom_in", "확대", ("Right", "Ctrl++", "Ctrl+=", "Ctrl+Shift++"), "zoom", 1),
            ("zoom_out", "축소", ("Ctrl+-",), "zoom", -1),
            ("extend_height", "이미지 높이로 확장", ("Q",), "extend_height", 0),
            ("delete_selected", "선택 박스 삭제", ("Delete",), "delete_selected", 0),
        ):
            self._register(action_id, label, keys, self.canvas_requested, (operation, value), workspace)

        for axis, smaller, larger in (("width", "[", "]"), ("height", "{", "}")):
            vertical = axis == "height"
            for direction, key, sign in (("decrease", smaller, -1), ("increase", larger, 1)):
                for size, prefix in ((1, "Ctrl+"), (5, "Ctrl+Alt+")):
                    keys = (prefix + key, prefix + "Shift+" + key) if vertical else (prefix + key,)
                    name = "높이" if vertical else "너비"
                    self._register(
                        f"{direction}_{axis}_{size}", f"박스 {name} {sign * size:+d}px", keys,
                        self.canvas_requested, (axis, sign * size), workspace,
                    )

        for digit in range(10):
            self._register(f"class_digit_{digit}", f"선택 클래스 숫자 {digit}", (str(digit),),
                           self.class_requested, ("digit", digit), input_widgets)
        for digit in range(1, 10):
            self._register(f"drawing_class_{digit - 1}", f"그리기 클래스 {digit - 1}", (f"Ctrl+{digit}",),
                           self.class_requested, ("drawing", digit - 1), workspace)

    def _register(self, action_id, label, keys, signal, args, widgets=()) -> None:
        action = QAction(label, self)
        action.setObjectName(action_id)
        action.triggered.connect(lambda checked=False: signal.emit(*args))
        action.setShortcutContext(Qt.WidgetShortcut if widgets else Qt.WindowShortcut)
        for widget in widgets or (self.parent(),):
            widget.addAction(action)
        self.actions[action_id] = action
        self.set_shortcuts(action_id, keys)

    def set_shortcuts(self, action_id: str, keys: Sequence[str]) -> None:
        """액션의 키 목록을 교체합니다. 빈 목록은 해제하며 충돌하면 기존 키를 유지합니다."""
        action = self.actions[action_id]
        if isinstance(keys, str):
            raise TypeError("단축키는 문자열 목록으로 전달하세요.")
        sequences = [QKeySequence.fromString(key, QKeySequence.PortableText) for key in keys]
        names = [seq.toString(QKeySequence.PortableText) for seq in sequences]
        if any(not name or seq.count() != 1 for name, seq in zip(names, sequences)):
            raise ValueError("각 단축키에 유효한 키 조합 하나를 지정하세요.")
        if len(set(names)) != len(names):
            raise ValueError("한 액션에 동일한 키를 두 번 지정할 수 없습니다.")
        occupied = set(self._reserved_keys)
        for other in self.actions.values():
            if other is not action:
                occupied.update(other.shortcuts())
        for seq in sequences:
            if seq in occupied:
                raise ValueError(f"이미 사용 중인 단축키입니다: {seq.toString()}")
        action.setShortcuts(sequences)
