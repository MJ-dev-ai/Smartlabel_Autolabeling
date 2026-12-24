"""이상데이터 검수에 사용하는 작업 폴더와 이동 대상 폴더의 썸네일 목록입니다."""

from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QItemSelectionModel, QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImageReader, QPixmap, QPixmapCache, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QFrame, QHBoxLayout, QLabel, QListView, QPushButton,
    QVBoxLayout, QWidget,
)


# ---------------------------------------------------------------------------
# 이미지 썸네일 목록
# ---------------------------------------------------------------------------
class ThumbnailView(QListView):
    def wheelEvent(self, event: QWheelEvent) -> None:
        """Ctrl+휠로 이 목록의 썸네일 크기를 조절합니다."""
        if event.modifiers() != Qt.ControlModifier:
            super().wheelEvent(event)
            return

        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta:
            width = max(48, min(256, self.iconSize().width() + (16 if delta > 0 else -16)))
            self.setIconSize(QSize(width, width * 3 // 4))
        event.accept()


class ThumbnailModel(QAbstractListModel):
    def __init__(self, parent: ThumbnailView):
        super().__init__(parent)
        self.paths: list[Path] = []

    def set_paths(self, paths: list[Path]) -> None:
        if self.paths == paths:
            return
        self.beginResetModel()
        self.paths = paths
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.paths)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        path = self.paths[index.row()]
        if role == Qt.DisplayRole:
            return path.name
        if role == Qt.ToolTipRole:
            return str(path)
        if role == Qt.DecorationRole:
            size = self.parent().iconSize()
            try:
                key = f"thumbnail:{path}:{path.stat().st_mtime_ns}:{size.width()}x{size.height()}"
            except OSError:
                return None
            pixmap = QPixmapCache.find(key)
            if pixmap is None:
                reader = QImageReader(str(path))
                reader.setAutoTransform(True)
                reader.setScaledSize(reader.size().scaled(size, Qt.KeepAspectRatio))
                pixmap = QPixmap.fromImage(reader.read())
                QPixmapCache.insert(key, pixmap)
            return QIcon(pixmap)
        return None


# ---------------------------------------------------------------------------
# 이상데이터 패널
# ---------------------------------------------------------------------------
class AnomalyPanel(QWidget):
    image_selected = Signal(object, bool)
    folder_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.source_view = ThumbnailView()
        self.target_view = ThumbnailView()
        for view, title in ((self.source_view, "작업 폴더"), (self.target_view, "이상데이터 폴더")):
            frame = QFrame()
            frame.setProperty("panel", True)
            column = QVBoxLayout(frame)
            header = QHBoxLayout()
            heading = QLabel(title)
            heading.setProperty("kind", "title")
            header.addWidget(heading, 1)
            if view is self.target_view:
                button = QPushButton("폴더 선택")
                button.clicked.connect(self.folder_requested)
                header.addWidget(button)
            column.addLayout(header)
            view.setToolTip("← 작업 폴더로 복귀" if view is self.target_view else "→ 이상데이터 폴더로 이동")
            view.setProperty("thumbnails", True)
            view.setModel(ThumbnailModel(view))
            view.setViewMode(QListView.IconMode)
            view.setMovement(QListView.Static)
            view.setResizeMode(QListView.Adjust)
            view.setUniformItemSizes(True)
            view.iconSizeChanged.connect(lambda size, v=view: v.setGridSize(size + QSize(16, 28)))
            view.setIconSize(QSize(96, 72))
            view.setSelectionMode(QAbstractItemView.ExtendedSelection)
            view.setSelectionRectVisible(True)
            view.setDragEnabled(False)
            other = self.source_view if view is self.target_view else self.target_view
            view.selectionModel().selectionChanged.connect(
                lambda selected, _, opposite=other: opposite.clearSelection() if not selected.isEmpty() else None
            )
            view.clicked.connect(lambda index, v=view: self._preview_selection(v, index))
            column.addWidget(view)
            layout.addWidget(frame, 1)

    def _preview_selection(self, view: QListView, index: QModelIndex) -> None:
        """클릭으로 선택된 사진만 미리 봅니다. Ctrl로 해제한 항목은 다시 선택하지 않습니다."""
        if view.selectionModel().isSelected(index):
            self.image_selected.emit(view.model().paths[index.row()], view is self.target_view)

    def highlight_source(self, path: Path) -> None:
        """작업 이미지 이동을 표시하면서 마우스로 선택한 여러 항목은 유지합니다."""
        view = self.source_view
        if path not in view.model().paths:
            return
        index = view.model().index(view.model().paths.index(path))
        selection = view.selectionModel()
        flag = (QItemSelectionModel.NoUpdate if len(selection.selectedIndexes()) > 1
                else QItemSelectionModel.ClearAndSelect)
        selection.setCurrentIndex(index, flag)
        view.scrollTo(index)

    def selected_paths(self, *, from_target: bool) -> list[Path]:
        """활성 선택을 목록에 표시된 순서로 반환합니다."""
        view = self.target_view if from_target else self.source_view
        return [view.model().paths[row] for row in sorted(i.row() for i in view.selectedIndexes())]
