"""
작성자: 장민규

객체 검출을 위한 바운딩 박스(Bounding Box) 기반의 이미지 라벨링 캔버스입니다.
이미지 표시 및 화면 제어, 라벨 생성, 선택, 편집, 삭제 기능을 제공합니다.

화면 제어
    - Ctrl + 마우스 휠 또는 Ctrl + +/- 키로 이미지를 확대하거나 축소합니다.
    - Ctrl + 좌클릭 드래그 또는 휠 클릭 드래그로 화면을 이동합니다.
    - 이미지의 종횡비를 유지하면서 캔버스 크기에 맞춰 표시할 수 있습니다.

라벨 생성 및 선택
    - 라벨링 패널에서 클래스를 지정한 후 좌클릭 드래그로 라벨을 생성합니다.
    - 기존 라벨의 테두리를 좌클릭하여 해당 라벨을 선택합니다.
    - 선택된 라벨에는 크기 조절을 위한 핸들이 표시됩니다.

라벨 편집 및 삭제
    - 라벨의 테두리를 드래그하여 위치를 변경합니다.
    - 선택된 라벨의 핸들을 드래그하여 크기를 변경합니다.
    - 라벨을 우클릭하여 클래스를 변경하거나 해당 라벨을 삭제합니다.
    - Delete 키를 눌러 선택된 라벨을 삭제합니다.
    - 라벨 생성 및 편집 중에는 삭제 기능을 제한합니다.

데이터 연동
    - 외부에서 전달받은 이미지와 라벨 정보를 캔버스에 표시합니다.
    - 라벨 생성, 변경, 삭제 시 Signal을 통해 변경 사항을 외부에 전달합니다.
    - 화면 배율과 마우스 포인터의 이미지 좌표를 Signal로 전달합니다.
"""

from collections.abc import Iterable
from pathlib import Path
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QContextMenuEvent, QMouseEvent, QPainter,
    QPen, QPixmap,
)
from PySide6.QtWidgets import (QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, 
                               QGraphicsRectItem, QGraphicsSimpleTextItem, QMenu)
from enum import Enum, auto
from config.config import ROOT, IMAGE_EXTENSIONS

class InteractionState(Enum):
    IDLE = auto()
    PANNING = auto()
    SELECTING = auto()
    SELECTED = auto()
    UPDATING = auto()


label_color = [
    QColor("#0080FF"),  # BLUE
    QColor("#FF3333"),  # RED
    QColor("#00E676"),  # GREEN
    QColor("#FFD600"),  # YELLOW
    QColor("#FF9100"),  # ORANGE
    QColor("#E040FB"),  # PURPLE
    QColor("#00E5FF"),  # CYAN
    QColor("#FF4081"),  # PINK
    QColor("#B2FF59"),  # LIME
    QColor("#7C4DFF"),  # VIOLET
    QColor("#00BFA5"),  # TEAL
    QColor("#FF6E40"),  # CORAL
    QColor("#80D8FF"),  # SKY BLUE
    QColor("#FF80AB"),  # LIGHT PINK
    QColor("#D4FF00"),  # YELLOW GREEN
]

class ResizeHandle(Enum):
    # 중심 기준 핸들 방향 (x, y)
    TOP_LEFT = (-1, -1)
    TOP = (0, -1)
    TOP_RIGHT = (1, -1)
    RIGHT = (1, 0)
    BOTTOM_RIGHT = (1, 1)
    BOTTOM = (0, 1)
    BOTTOM_LEFT = (-1, 1)
    LEFT = (-1, 0)


class ImageCanvas(QGraphicsView):
    # 편집 완료 후 현재 이미지의 전체 [(label_id, class_id, (x, y, w, h)), ...] 전달
    label_add_requested = Signal(list)
    label_delete_requested = Signal(list)
    label_updated = Signal(list)
    label_class_changed = Signal(list)
    zoom_changed = Signal(float)
    image_size_changed = Signal(QRectF)
    pointer_moved = Signal(QPointF)

    def __init__(self, parent, root_path: Path | None=None, class_names: list[str] | None = None, labelable = True):
        super().__init__(parent)

        # Root Path
        self._root_path = (ROOT / root_path).resolve() if root_path is not None else ROOT

        # Labelable
        self.labelable = labelable

        # Graphics Scene
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # Image Item
        self._image_item = QGraphicsPixmapItem()
        self._image_item.setZValue(0)
        self._scene.addItem(self._image_item)

        # Selected Area Item
        self._selected_area = QGraphicsRectItem()
        pen = QPen(QColor("#FFFFFF"))
        pen.setWidth(2)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)

        self._selected_area.setPen(pen)
        self._selected_area.setZValue(2)
        self._selected_area.hide()
        self._scene.addItem(self._selected_area)

        # Label State
        self._prediction_items: list[QGraphicsRectItem] = []
        self._label_items: dict[int, tuple[int, QGraphicsRectItem]] = {} # {label_id: (class_id, bbox)}
        self._selected_label_id: int | None = None
        self._current_class_id: int | None = None
        self._next_idx = 0
        self._class_names = class_names
        self._box_menu = QMenu(self)
        self._class_actions = QActionGroup(self._box_menu)
        self.set_classes(class_names or [])
        self.setMouseTracking(True)
        self._box_menu.triggered.connect(self._on_box_action)

        # Interaction State
        self.state = InteractionState.IDLE
        self._start_scene_pos = None # 이미지 상 좌표
        self._last_pos = None
        self._active_button = None

        # Resize State
        self._resize_handle: ResizeHandle | None = None
        self._resize_origin: QRectF | None = None
        self._handle_size = 10 # 화면 좌표 기준 px
        self._hit_margin = 10 # 화면 좌표 기준 선택 허용 거리
        self._view_margin = 32 # 화면 좌표 기준 이미지 바깥 편집 여백
        self._min_box_size = 2 # 원본 이미지 좌표 기준 px
        self._handles = {}
        size = self._handle_size
        for handle in ResizeHandle:
            marker = QGraphicsRectItem(-size / 2, -size / 2, size, size)
            marker.setFlag(marker.GraphicsItemFlag.ItemIgnoresTransformations)
            marker.setBrush(QColor("white"))
            marker.setZValue(3)
            marker.hide()
            self._scene.addItem(marker)
            self._handles[handle] = marker

        # Zoom Configuration
        self._zoom_factor = 1.15
        self._min_scale = 0.01
        self._max_scale = 10.0

        # View Configuration
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def set_classes(self, names: list[str]) -> None:
        """프로젝트의 클래스 순서에 맞춰 메뉴와 표시를 갱신합니다."""
        self._class_names = list(names)
        self._box_menu.clear()
        for class_id, name in enumerate(names):
            action = self._box_menu.addAction(f"[{class_id}]  {name.replace('&', '&&')}")
            action.setCheckable(True)
            action.setData(class_id)
            self._class_actions.addAction(action)
        if names:
            self._box_menu.addSeparator()
        self._delete_action = self._box_menu.addAction("삭제")
        for class_id, item in self._label_items.values():
            self._style_label(item, class_id)

    def get_labels(self) -> list[tuple[int, int, tuple[float, float, float, float]]]:
        """현재 라벨을 원본 이미지 좌표의 (label_id, class_id, (x, y, w, h)) 목록으로 반환합니다."""
        return [
            (label_id, class_id, item.rect().getRect())
            for label_id, (class_id, item) in self._label_items.items()
        ]

    def reserve_label_ids(self, label_ids: Iterable[int]) -> None:
        """삭제된 검수 후보의 ID를 새 박스에 재사용하지 않도록 예약합니다."""
        self._next_idx = max(self._next_idx, max(label_ids, default=-1) + 1)

    def clear_image(self) -> None:
        """이미지 전환 시 선택과 편집 상태 및 이전 그래픽을 정리합니다."""
        self._box_menu.close()
        self.display_predictions([])
        for _, item in self._label_items.values():
            self._scene.removeItem(item)
        self._label_items.clear()
        self._selected_label_id = None
        self._finish_drag()
        self._show_selection(None)
        self._image_item.setPixmap(QPixmap())
        self.image_size_changed.emit(QRectF())
        self.resetTransform()
        self.zoom_changed.emit(1.0)

    def display_image(
        self,
        image_path: Path | str,
        labels: list[tuple[int, int, tuple[float, float, float, float]]] # (label_id, class_id, (x, y, width, height))
    ):
        """GUI로부터 이미지 path와 라벨 정보를 받아와 화면에 이미지를 띄웁니다.
        Args:
            image_path (Path | str): 띄울 이미지의 경로입니다.
            labels (list): 표기할 라벨의 bounding box 정보입니다.
        """
        image_path = (self._root_path / Path(image_path)).resolve()

        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"{image_path}는 올바른 이미지 경로가 아닙니다.")

        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            raise RuntimeError(f"{image_path} 이미지 로드에 실패했습니다.")

        pixmap.setDevicePixelRatio(1.0)

        self.clear_image()
        self._image_item.setPixmap(pixmap)
        self._scene.setSceneRect(self._image_item.boundingRect())
        self.image_size_changed.emit(self._image_item.boundingRect())

        for label_id, class_id, box in labels:
            item = self._display_label(class_id, QRectF(*box))
            item.setData(0, label_id)
            item.setData(1, class_id)
            self._label_items[label_id] = (class_id, item)
        self._next_idx = max(self._label_items, default=-1) + 1

        self.fit_image()

    def display_predictions(self, predictions) -> None:
        """미확정 후보를 편집 라벨과 분리된 점선 박스로 표시합니다."""
        for item in self._prediction_items:
            self._scene.removeItem(item)
        self._prediction_items.clear()
        for prediction in predictions:
            item = QGraphicsRectItem(QRectF(*prediction.bbox))
            pen = QPen(label_color[prediction.class_id % len(label_color)])
            pen.setCosmetic(True)
            pen.setWidth(2)
            pen.setStyle(Qt.PenStyle.DashLine)
            item.setPen(pen)
            item.setZValue(1)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            name = self._class_names[prediction.class_id]
            title = QGraphicsSimpleTextItem(f"후보 · {name} {prediction.confidence:.0%}", item)
            title.setBrush(pen.color())
            title.setPos(item.rect().topLeft())
            title.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._scene.addItem(item)
            self._prediction_items.append(item)

    def fit_image(self) -> None:
        """이미지 둘레에 화면 기준 32px의 편집 여백을 두고 맞춥니다."""
        if self._image_item.pixmap().isNull():
            return
        bounds = self._image_item.boundingRect()
        scale = min(
            max(1, self.viewport().width() - 2 * self._view_margin) / bounds.width(),
            max(1, self.viewport().height() - 2 * self._view_margin) / bounds.height(),
        )
        self.resetTransform()
        self.scale(scale, scale)
        self._update_scene_margin()
        self.centerOn(bounds.center())
        self.zoom_changed.emit(self.transform().m11())

    def _update_scene_margin(self) -> None:
        """확대 후에도 가장자리를 화면 안쪽으로 이동할 여유를 유지합니다."""
        margin = self._view_margin / self.transform().m11()
        self._scene.setSceneRect(self._image_item.boundingRect().adjusted(-margin, -margin, margin, margin))

    def focus_label(self, label_id: int) -> None:
        """검수할 박스를 선택하고 주변 영역까지 확대합니다."""
        rect = self._label_items[label_id][1].rect()
        self._selected_label_id = label_id
        self._finish_drag()
        self._show_selection(rect)
        margin = max(rect.width(), rect.height(), 32)
        self.fitInView(rect.adjusted(-margin, -margin, margin, margin),
                       Qt.AspectRatioMode.KeepAspectRatio)
        self._update_scene_margin()
        self.zoom_changed.emit(self.transform().m11())

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        """지정한 화면 좌표 아래의 이미지 지점을 유지합니다. 기본은 화면 중심입니다."""
        if self._image_item.pixmap().isNull():
            return
        viewport = self.viewport().rect()
        point = anchor if anchor is not None else QPointF(viewport.center())
        scene_point = self.viewportTransform().inverted()[0].map(point)
        current = self.transform().m11()
        target = max(self._min_scale, min(self._max_scale, current * factor))
        if target == current:
            return
        self.scale(target / current, target / current)
        self._update_scene_margin()
        visible = QRectF(
            scene_point.x() - point.x() / target, scene_point.y() - point.y() / target,
            viewport.width() / target, viewport.height() / target,
        )
        # 이미지가 화면보다 작거나 구석에 있어도 스크롤 범위가 앵커 보정을 막지 않게 합니다.
        rounding = 2 / target
        self._scene.setSceneRect(self.sceneRect().united(
            visible.adjusted(-rounding, -rounding, rounding, rounding),
        ))
        self.centerOn(visible.center())
        self.zoom_changed.emit(self.transform().m11())

    def _display_label(self, class_id: int, bbox: QRectF) -> QGraphicsRectItem:
        """원본 이미지 좌표의 박스와 클래스명을 화면에 표시하고 박스 아이템을 반환합니다."""
        item = QGraphicsRectItem(bbox)
        item.setZValue(1)
        text_bg = QGraphicsRectItem(item)
        text_bg.setPen(QPen(Qt.PenStyle.NoPen))
        text_item = QGraphicsSimpleTextItem(text_bg)
        text_item.setBrush(QColor("#FFFFFF"))
        self._style_label(item, class_id)
        self._scene.addItem(item)
        return item

    def _style_label(self, item: QGraphicsRectItem, class_id: int) -> None:
        """현재 박스의 좌표를 유지하면서 클래스 색상과 이름을 갱신합니다."""
        bbox = item.rect()
        color = label_color[class_id % len(label_color)]
        pen = QPen(color)
        name = self._class_names[class_id] if 0 <= class_id < len(self._class_names) else str(class_id)
        pen.setWidth(2)
        pen.setCosmetic(True)

        item.setPen(pen)
        text_bg = item.childItems()[0]
        text_bg.setBrush(color)
        text_item = text_bg.childItems()[0]
        text_item.setText(name)

        padding = 3
        text_rect = text_item.boundingRect()
        text_bg.setRect(0, 0, text_rect.width() + padding * 2, text_rect.height() + padding + 2)
        text_item.setPos(padding, padding)
        title_y = bbox.top() - text_bg.rect().height()
        text_bg.setPos(bbox.left(), title_y if title_y >= 0 else bbox.bottom() + 2)

    def _label_at(self, pos: QPointF, *, include_inside: bool = False) -> int | None:
        """화면 기준 10px 이내의 가장 가까운 테두리, 우클릭은 내부도 선택합니다."""
        t = self._hit_margin / self.transform().m11()
        selected, nearest = None, float('inf')
        for label_id, (_, item) in reversed(self._label_items.items()):
            if not item.isVisible():
                continue
            rect = item.rect()
            if not rect.adjusted(-t, -t, t, t).contains(pos):
                continue
            inner = rect.adjusted(t, t, -t, -t)
            if include_inside or inner.isEmpty() or not inner.contains(pos):
                dx = max(rect.left() - pos.x(), 0, pos.x() - rect.right())
                dy = max(rect.top() - pos.y(), 0, pos.y() - rect.bottom())
                distance = (dx * dx + dy * dy) ** .5
                if rect.contains(pos):
                    distance = 0 if include_inside else min(
                        pos.x() - rect.left(), rect.right() - pos.x(),
                        pos.y() - rect.top(), rect.bottom() - pos.y(),
                    )
                if distance <= t and distance < nearest:
                    selected, nearest = label_id, distance
        return selected

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """우클릭한 박스 또는 키보드로 메뉴를 요청한 현재 선택 박스를 편집합니다."""
        event.accept()
        if not self.labelable or self.state not in (InteractionState.IDLE, InteractionState.SELECTED):
            return
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            label_id = self._label_at(self.mapToScene(event.pos()), include_inside=True)
            if label_id is None:
                return
            self._selected_label_id = label_id
            self.state = InteractionState.SELECTED
            self._show_selection(self._label_items[label_id][1].rect())
        if self.state != InteractionState.SELECTED:
            return
        _, item = self._label_items[self._selected_label_id]
        for action in self._class_actions.actions():
            action.setChecked(action.data() == item.data(1))
        self._box_menu.popup(event.globalPos())

    def _on_box_action(self, action: QAction) -> None:
        """선택된 박스의 클래스가 달라지거나 박스가 삭제될 때만 GUI에 알립니다."""
        if not self.labelable or self.state != InteractionState.SELECTED:
            return
        if action == self._delete_action:
            self._delete_selected_label()
            return
        label_id = self._selected_label_id
        _, item = self._label_items[label_id]
        class_id = action.data()
        if class_id == item.data(1):
            return
        self._style_label(item, class_id)
        item.setData(1, class_id)
        self._label_items[label_id] = (class_id, item)
        self.label_class_changed.emit(self.get_labels())

    def _delete_selected_label(self) -> None:
        label_id = self._selected_label_id
        _, item = self._label_items.pop(label_id)
        self._scene.removeItem(item)
        self._selected_label_id = None
        self._show_selection(None)
        self.state = InteractionState.IDLE
        self.label_delete_requested.emit(self.get_labels())

    def wheelEvent(self, event):
        if (self.state not in (InteractionState.IDLE, InteractionState.SELECTED)
            or not event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            event.ignore()
            return

        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return

        # delta > 0: 휠 위로 / delta < 0: 휠 아래로
        factor = self._zoom_factor if delta > 0 else 1 / self._zoom_factor

        # 마우스 위치 중심으로 zoom
        self.zoom_by(factor, event.position())
        event.accept()

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            # 캔버스 스크롤 대신 MainWindow의 이미지 이동으로 전달합니다.
            if self.state in (InteractionState.IDLE, InteractionState.SELECTED):
                event.ignore()
            else:
                event.accept()
            return
        ctrl_pressed = (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if event.key() == Qt.Key.Key_Delete and (
            not self.labelable or self.state != InteractionState.SELECTED or event.isAutoRepeat()
        ):
            event.accept()
            return
        if self.state not in (InteractionState.IDLE, InteractionState.SELECTED):
            event.ignore()
            return
        if ctrl_pressed and event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            factor = self._zoom_factor
        elif ctrl_pressed and event.key() == Qt.Key.Key_Minus:
            factor = 1 / self._zoom_factor
        elif event.key() == Qt.Key.Key_Left:
            self.fit_image()
            event.accept()
            return
        elif self.state == InteractionState.SELECTED and event.key() == Qt.Key.Key_Delete:
            self._delete_selected_label()
            event.accept()
            return
        else:
            super().keyPressEvent(event)
            return

        self.zoom_by(factor)
        event.accept()

    def set_current_class(self, class_id: int | None) -> None:
        """새 라벨에 사용할 클래스를 지정합니다. None이면 생성을 중지합니다."""
        self._current_class_id = class_id if class_id >= 0 else None

    def set_label_visibility(self, visible: dict[int, bool]) -> None:
        """현재 이미지의 박스와 클래스명만 숨기거나 표시하며 객체는 유지합니다."""
        for label_id, show in visible.items():
            item = self._label_items[label_id][1]
            if item.isVisible() != show:
                item.setVisible(show)
        if self._selected_label_id is not None and not visible.get(self._selected_label_id, True):
            self._selected_label_id = None
            self._finish_drag()
            self._show_selection(None)

    def _show_selection(self, rect: QRectF | None) -> None:
        """선택 테두리와 화면 크기가 고정된 핸들을 함께 갱신합니다."""
        self._selected_area.setVisible(rect is not None)
        if rect is not None:
            self._selected_area.setRect(rect)
        for handle, marker in self._handles.items():
            marker.setVisible(rect is not None)
            if rect is not None:
                x, y = handle.value
                marker.setPos(rect.center() + QPointF(
                    x * rect.width() / 2, y * rect.height() / 2
                ))

    def _finish_drag(self) -> None:
        self._active_button = None
        self._last_pos = None
        self._start_scene_pos = None
        self._resize_handle = None
        self._resize_origin = None
        self.viewport().unsetCursor()
        self.state = (
            InteractionState.SELECTED
            if self._selected_label_id is not None
            else InteractionState.IDLE
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self.state not in (InteractionState.IDLE, InteractionState.SELECTED)
            or self._image_item.pixmap().isNull()
        ):
            event.ignore()
            return

        button = event.button()
        pos = event.position().toPoint()
        scene_pos = self.mapToScene(pos)
        if button == Qt.MouseButton.MiddleButton or (
            button == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            self.state = InteractionState.PANNING
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        elif button == Qt.MouseButton.LeftButton:
            if not self.labelable:
                event.accept()
                return
            # 작은 박스에서 핸들이 겹치면 가장 가까운 핸들을 선택합니다.
            nearest = float("inf")
            for handle, marker in self._handles.items():
                if not marker.isVisible():
                    continue
                offset = pos - self.mapFromScene(marker.pos())
                distance = offset.manhattanLength()
                if marker.rect().adjusted(-5, -5, 5, 5).contains(QPointF(offset)) and distance < nearest:
                    self._resize_handle = handle
                    nearest = distance

            if self._resize_handle is None:
                self._selected_label_id = self._label_at(scene_pos)

            if self._selected_label_id is not None:
                self.state = InteractionState.UPDATING
                self._resize_origin = self._label_items[self._selected_label_id][1].rect()
                self._show_selection(self._resize_origin)
            else:
                self._show_selection(None)
                self.state = InteractionState.IDLE
                if self._current_class_id is None:
                    event.accept()
                    return
                self.state = InteractionState.SELECTING
                self._selected_area.setRect(QRectF(scene_pos, scene_pos))
                self._selected_area.show()
        else:
            super().mousePressEvent(event)
            return

        self._active_button = button
        self._last_pos = pos
        self._start_scene_pos = scene_pos
        event.accept()

    def _update_drag(self, event: QMouseEvent) -> None:
        """이동 및 버튼 해제 시점의 좌표를 화면에 반영합니다."""
        pos = event.position().toPoint()
        if self.state == InteractionState.PANNING:
            delta = pos - self._last_pos
            horizontal = self.horizontalScrollBar()
            vertical = self.verticalScrollBar()
            horizontal.setValue(horizontal.value() - delta.x())
            vertical.setValue(vertical.value() - delta.y())
            self._last_pos = pos
            return

        # 드래그 도중 편집이 비활성화되면 변경 전 박스로 복원합니다.
        if not self.labelable:
            if self.state == InteractionState.UPDATING:
                class_id, item = self._label_items[self._selected_label_id]
                item.setRect(self._resize_origin)
                self._style_label(item, class_id)
            self._show_selection(self._resize_origin)
            self._finish_drag()
            return

        bounds = self._image_item.boundingRect()
        scene_pos = self.mapToScene(pos)
        if self.state == InteractionState.SELECTING:
            rect = QRectF(self._start_scene_pos, scene_pos).normalized()
            self._selected_area.setRect(rect.intersected(bounds))
            return

        rect = QRectF(self._resize_origin)
        delta = scene_pos - self._start_scene_pos
        if self._resize_handle is None:
            left = min(rect.left() + delta.x(), bounds.right() - rect.width())
            top = min(rect.top() + delta.y(), bounds.bottom() - rect.height())
            rect.moveTo(max(bounds.left(), left), max(bounds.top(), top))
        else:
            x, y = self._resize_handle.value
            size = self._min_box_size
            if x < 0 and delta.x():
                left = min(rect.left() + delta.x(), rect.right() - size)
                rect.setLeft(max(bounds.left(), left))
            elif x > 0 and delta.x():
                right = max(rect.right() + delta.x(), rect.left() + size)
                rect.setRight(min(bounds.right(), right))
            if y < 0 and delta.y():
                top = min(rect.top() + delta.y(), rect.bottom() - size)
                rect.setTop(max(bounds.top(), top))
            elif y > 0 and delta.y():
                bottom = max(rect.bottom() + delta.y(), rect.top() + size)
                rect.setBottom(min(bounds.bottom(), bottom))

        _, item = self._label_items[self._selected_label_id]
        if item.rect() == rect:
            return
        item.setRect(rect)
        text_bg = item.childItems()[0]
        title_y = rect.top() - text_bg.rect().height()
        text_bg.setPos(rect.left(), title_y if title_y >= 0 else rect.bottom() + 2)
        self._show_selection(rect)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self.pointer_moved.emit(self.mapToScene(event.position().toPoint()))
        if self._active_button is None:
            super().mouseMoveEvent(event)
            return
        self._update_drag(event)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """박스 추가나 좌표 변경이 끝나면 현재 이미지의 전체 라벨을 전달합니다."""
        if self._active_button is None:
            super().mouseReleaseEvent(event)
            return
        if self._active_button != event.button():
            event.ignore()
            return

        self._update_drag(event)
        action = self.state
        origin = self._resize_origin
        self._finish_drag()
        event.accept()

        if action == InteractionState.SELECTING:
            bbox = self._selected_area.rect()
            self._selected_area.hide()
            class_id = self._current_class_id
            if (class_id is None or bbox.width() < self._min_box_size or bbox.height() < self._min_box_size):
                return
            label_id = self._next_idx
            self._next_idx += 1
            item = self._display_label(class_id, bbox)
            item.setData(0, label_id)
            item.setData(1, class_id)
            self._label_items[label_id] = (class_id, item)
            self.label_add_requested.emit(self.get_labels())
        elif action == InteractionState.UPDATING:
            label_id = self._selected_label_id
            bbox = self._label_items[label_id][1].rect()
            if bbox != origin:
                self.label_updated.emit(self.get_labels())
