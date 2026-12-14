"""라벨링 앱의 위젯과 동작을 연결하는 메인 창."""

from PySide6.QtWidgets import QWidget

from src.ui.main_ui import MainUI


class MainWindow(MainUI):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        class_names: list[str] | None = None,
        model_names: list[str] | None = None,
    ):
        super().__init__(parent, class_names=class_names, model_names=model_names)
        self.connect_ui()

    def connect_ui(self) -> None:
        self.class_cmb.currentIndexChanged.connect(self._select_class)
        self._select_class(self.class_cmb.currentIndex())

    def _select_class(self, index: int) -> None:
        self.image_canvas.set_current_class(index if index >= 0 else None)
