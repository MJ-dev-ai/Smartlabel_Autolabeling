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
from PySide6.QtCore import QEvent, Qt, QRectF, QPoint, QPointF, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QContextMenuEvent, QMouseEvent, QPainter,
    QPen, QPixmap, QImage
)
from PySide6.QtWidgets import (QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, 
                               QGraphicsRectItem, QGraphicsSimpleTextItem, QMenu)
from enum import Enum, auto
from config.config import ROOT, IMAGE_EXTENSIONS
from src.core.image_effects import ImageEffectSettings, apply_image_effects
import numpy as np
import cv2 as cv

class InteractionState(Enum):
    IDLE = auto()
    PANNING = auto()
    DRAWING_LABEL = auto()
    LABEL_SELECTED = auto()
    EDITING_LABEL = auto()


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
    labels_changed = Signal(list)
    selection_changed = Signal(list)
    zoom_changed = Signal(float)
    image_size_changed = Signal(QRectF)
    pointer_moved = Signal(QPointF)

    def __init__(self, parent, root_path: Path | None=None, class_names: list[str] | None = None, is_overview = False):
        """이미지·박스·선택 핸들을 그릴 장면과 클래스 변경·삭제 메뉴를 만듭니다."""
        super().__init__(parent)

        # Root Path
        self._root_path = (ROOT / root_path).resolve() if root_path is not None else ROOT

        # Review overview
        self.is_overview = is_overview
        self.review_mode = "normal"
        self.grid_size = 1
        self._review_rect = QRectF()
        self.fit_rect = QRectF()

        # Graphics Scene
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # Image Item
        self._image_item = QGraphicsPixmapItem()
        self._image_item.setZValue(0)
        self._scene.addItem(self._image_item)
        self.image_paths: list[Path] = []
        self._current_image_id: int | None = None
        self._image_effect_settings = ImageEffectSettings()

        # Selection overlays and the temporary rectangle used while drawing a label.
        self._selection_overlays: dict[int, QGraphicsRectItem] = {}
        self._selection_pen = QPen(QColor("yellow" if is_overview else "white"))
        self._selection_pen.setWidth(2)
        self._selection_pen.setCosmetic(True)
        if not is_overview:
            self._selection_pen.setStyle(Qt.PenStyle.DashLine)
        self._drawing_area = QGraphicsRectItem()
        self._drawing_area.setPen(self._selection_pen)
        self._drawing_area.setZValue(2)
        self._drawing_area.hide()
        self._scene.addItem(self._drawing_area)

        # Label State
        self._prediction_items: list[QGraphicsRectItem] = []
        self._label_items: dict[int, tuple[int, QGraphicsRectItem]] = {} # {label_id: (class_id, bbox)}
        self._selected_label_ids: list[int] = []
        self._current_class_id: int | None = None
        self._next_idx = 0
        self._box_menu = QMenu(self)
        self._class_actions = QActionGroup(self._box_menu)
        self.set_class_names(class_names or [])
        self.setMouseTracking(True)
        self._box_menu.triggered.connect(self._on_label_menu_action)

        # Interaction State
        self.state = InteractionState.IDLE
        self._start_scene_pos = None # 이미지 상 좌표
        self._last_pos = None
        self._active_button = None
        self._pressed_label_id: int | None = None
        self._context_label_id: int | None = None

        # Resize State
        self._resize_handle: tuple[int, ResizeHandle] | None = None
        self._resize_origin: QRectF | None = None
        self._move_origins: dict[int, QRectF] = {}
        self._handle_size = 8 # 화면 좌표 기준 px
        self._label_select_margin = 8  # 박스 안쪽 선택 여백, 화면 기준 px
        self._label_select_margin_outside = 4  # 박스 바깥쪽 선택 여백, 화면 기준 px
        self._view_margin = 0 if is_overview else 32
        self._min_box_size = 2 # 원본 이미지 좌표 기준 px
        self._handles: dict[int, dict[ResizeHandle, QGraphicsRectItem]] = {}

        # Zoom Configuration
        self._zoom_factor = 1.15
        self._min_scale = 0.01
        self._max_scale = 10.0

        # View Configuration
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus if is_overview else Qt.FocusPolicy.StrongFocus)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def _create_selection_overlay(self, label_id: int) -> QGraphicsRectItem:
        """선택된 라벨 하나를 강조할 overlay를 만들어 Scene과 목록에 추가합니다."""
        overlay = QGraphicsRectItem()
        overlay.setPen(self._selection_pen)
        overlay.setZValue(2)
        overlay.hide()
        self._scene.addItem(overlay)
        self._selection_overlays[label_id] = overlay
        return overlay

    def _create_label_handles(self, label_id: int) -> dict[ResizeHandle, QGraphicsRectItem]:
        """지정한 라벨의 여덟 방향 리사이즈 핸들을 만들어 Scene에 추가합니다."""
        size = self._handle_size
        handles = {}
        for handle in ResizeHandle:
            marker = QGraphicsRectItem(-size / 2, -size / 2, size, size)
            marker.setFlag(marker.GraphicsItemFlag.ItemIgnoresTransformations)
            marker.setBrush(QColor("white"))
            marker.setZValue(3)
            marker.hide()
            self._scene.addItem(marker)
            handles[handle] = marker
        self._handles[label_id] = handles
        return handles

    def set_class_names(self, names: list[str]) -> None:
        """프로젝트의 클래스 순서에 맞춰 메뉴와 표시를 갱신합니다."""
        self._class_names = list(names)
        self._box_menu.clear()
        self._bbox_center_action = self._box_menu.addAction("1px BBox Center")
        self._box_menu.addSeparator()
        for class_id, name in enumerate(names):
            action = self._box_menu.addAction(f"[{class_id}]  {name.replace('&', '&&')}")
            action.setCheckable(True)
            action.setData(class_id)
            self._class_actions.addAction(action)
        if names:
            self._box_menu.addSeparator()
        self._delete_action = self._box_menu.addAction("삭제")
        
        for class_id, item in self._label_items.values():
            self._update_label_class_display(item, class_id)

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
        """현재 이미지·후보·편집 박스를 지우고 선택·드래그·배율을 초기화합니다."""
        self.display_labels([])
        self.display_predictions([])
        self._image_item.setPixmap(QPixmap())
        self._current_image_id = None
        self.fit_rect = QRectF()
        self.image_size_changed.emit(QRectF())
        self.resetTransform()
        self.zoom_changed.emit(1.0)

    def set_image_effect_settings(self, settings: ImageEffectSettings) -> None:
        """표시 효과 설정을 교체하고 현재 이미지에 다시 적용합니다."""
        self._image_effect_settings = settings
        if not self.is_overview:
            self.display_image()

    def display_image(
        self,
        image_id: int | None = None,
        labels: list[tuple[int, int, tuple[float, float, float, float]]] | None = None,
        *,
        fit_to_view: bool = False,
    ) -> None:
        """새 이미지를 열거나 현재 이미지를 갱신합니다. fit_to_view이면 화면에 맞춥니다.

        현재 이미지에서 labels=None은 라벨·선택 유지, 빈 목록은 라벨 제거입니다.
        image_id는 전체 경로 목록의 0부터 시작하는 인덱스입니다.
        """
        opening_image = image_id is not None
        if image_id is None:
            image_id = self._current_image_id
            if image_id is None:
                return
        elif labels is None:
            labels = []
        if not 0 <= image_id < len(self.image_paths):
            raise ValueError(f"이미지 목록에 없는 ID입니다: {image_id}")
        image_path = (self._root_path / self.image_paths[image_id]).resolve()
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"{image_path}는 올바른 이미지 경로가 아닙니다.")

        source = cv.imread(str(image_path), cv.IMREAD_COLOR)
        if source is None:
            raise RuntimeError(f"{image_path} 이미지 로드에 실패했습니다.")

        if self.is_overview:
            displayed = source
        else:
            effect_labels = self.get_labels() if labels is None else labels
            boxes_pixel = [(x, y, x + width, y + height) for _, _, (x, y, width, height) in effect_labels]
            displayed = apply_image_effects(source, boxes_pixel, self._image_effect_settings)

        rgb = cv.cvtColor(displayed, cv.COLOR_BGR2RGB)
        qimage = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            int(rgb.strides[0]),
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(qimage)
        pixmap.setDevicePixelRatio(1.0)

        self._image_item.setPixmap(pixmap)
        if labels is not None:
            self.display_labels(labels)
        if opening_image:
            self._review_rect = QRectF()
            self.fit_rect = self._image_item.boundingRect()
            self._current_image_id = image_id
            self.display_predictions([])
            self._scene.setSceneRect(self._image_item.boundingRect())
        self.image_size_changed.emit(self._image_item.boundingRect())
        if fit_to_view:
            self.fit_region(self._image_item.boundingRect())
        
    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if not self.is_overview or self._current_image_id is None:
            return
        if self.review_mode not in ("grid", "label"):
            return
        bounds = self._image_item.boundingRect()
        if bounds.isEmpty():
            return

        painter.save()
        painter.setClipRect(bounds, Qt.ClipOperation.IntersectClip)
        pen = QPen(QColor(43, 43, 43))
        pen.setCosmetic(True)
        painter.setPen(pen)
        if self.review_mode == "grid" and self.grid_size > 0:
            width, height = int(bounds.width()), int(bounds.height())
            for i in range(self.grid_size + 1):
                x = i * width // self.grid_size
                y = i * height // self.grid_size
                painter.drawLine(x, 0, x, height)
                painter.drawLine(0, y, width, y)

        if not self._review_rect.isEmpty():
            pen.setColor(QColor(255, 0, 0))
            painter.setPen(pen)
            painter.setBrush(QColor(255, 0, 0, 30))
            painter.drawRect(self._review_rect)
        painter.restore()

    def display_labels(self, labels: list) -> None:
        """현재 이미지의 편집 박스만 교체합니다. 선택·드래그는 초기화하고 이미지와 배율은 유지합니다."""
        self._box_menu.close()
        if not self.is_overview:
            self.select_label(None)
        for _, item in self._label_items.values():
            self._scene.removeItem(item)
        self._label_items.clear()
        for overlay in self._selection_overlays.values():
            self._scene.removeItem(overlay)
        self._selection_overlays.clear()
        for handles in self._handles.values():
            for marker in handles.values():
                self._scene.removeItem(marker)
        self._handles.clear()
        self._reset_drag_state()
        for label_id, class_id, box in labels:
            item = self._create_label_item(class_id, QRectF(*box))
            self._label_items[label_id] = (class_id, item)
        self._next_idx = max(self._label_items, default=-1) + 1
        if self.is_overview:
            self._update_selection_markers()
        else:
            self.labels_changed.emit(labels)

    def _create_label_item(self, class_id: int, bbox: QRectF) -> QGraphicsRectItem:
        """박스와 클래스 이름표를 만들어 장면에 추가하고 박스 아이템을 반환합니다."""
        item = QGraphicsRectItem(bbox)
        item.setZValue(1)
        text_bg = QGraphicsRectItem(item)
        text_bg.setPen(QPen(Qt.PenStyle.NoPen))
        text_item = QGraphicsSimpleTextItem(text_bg)
        text_item.setBrush(QColor("#FFFFFF"))
        self._update_label_class_display(item, class_id)
        self._scene.addItem(item)
        return item

    def display_predictions(self, predictions) -> None:
        """미검수 후보를 편집 라벨과 분리된 점선 박스로 표시합니다."""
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
            title = QGraphicsSimpleTextItem(f"{name} 후보: {prediction.confidence:.0%}", item)
            title.setBrush(pen.color())
            title.setPos(item.rect().topLeft())
            title.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._scene.addItem(item)
            self._prediction_items.append(item)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.is_overview:
            self.fit_region(self._image_item.boundingRect())

    def fit_region(self, rect: QRectF) -> None:
        """원본 이미지 좌표의 영역에 화면을 맞추고 다음 Fit 대상으로 기억합니다."""
        bounds = self._image_item.boundingRect()
        rect = rect.intersected(bounds)
        if rect.isEmpty():
            return
        self.fit_rect = rect
        if rect != bounds:
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
            self.zoom_changed.emit(self.transform().m11())
            return
        scale = min(
            max(1, self.viewport().width() - 2 * self._view_margin) / bounds.width(),
            max(1, self.viewport().height() - 2 * self._view_margin) / bounds.height(),
        )
        self.resetTransform()
        self.scale(scale, scale)
        margin = self._view_margin / self.transform().m11()
        self._scene.setSceneRect(self._image_item.boundingRect().adjusted(-margin, -margin, margin, margin))
        self.centerOn(bounds.center())
        self.zoom_changed.emit(self.transform().m11())

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        """지정한 화면 위치 아래의 이미지 지점을 고정한 채 factor 배율로 확대·축소합니다. 위치 미지정 시 화면 중심을 사용합니다."""
        if self.is_overview or self._image_item.pixmap().isNull():
            return
        viewport = self.viewport().rect()
        point = anchor if anchor is not None else QPointF(viewport.center())
        scene_point = self.viewportTransform().inverted()[0].map(point)
        current = self.transform().m11()
        target = max(self._min_scale, min(self._max_scale, current * factor))
        if target == current:
            return
        self.scale(target / current, target / current)
        margin = self._view_margin / self.transform().m11()
        self._scene.setSceneRect(self._image_item.boundingRect().adjusted(-margin, -margin, margin, margin))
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

    def _update_label_class_display(self, item: QGraphicsRectItem, class_id: int) -> None:
        """클래스에 맞춰 박스 테두리 색상과 이름표의 색상·텍스트·위치를 갱신합니다."""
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
        font = text_item.font()
        font.setPointSize(8)
        text_item.setFont(font)

        padding = 1
        text_rect = text_item.boundingRect()
        text_bg.setRect(0, 0, text_rect.width() + padding * 2, text_rect.height() + padding * 2)
        text_item.setPos(padding, padding)
        title_y = bbox.top() - text_bg.rect().height()
        text_bg.setPos(bbox.left(), title_y if title_y >= 0 else bbox.bottom() + 2)

    def _label_id_at(self, pos: QPointF) -> int | None:
        """이미지 좌표에서 선택 여백 안에 있는 라벨 ID를 반환합니다."""
        scale = self.transform().m11()
        inside_margin = self._label_select_margin / scale
        outside_margin = self._label_select_margin_outside / scale
        selected, nearest = None, float('inf')
        for label_id, (_, item) in reversed(self._label_items.items()):
            if not item.isVisible() or item.opacity() == 0:
                continue
            text_bg = item.childItems()[0]
            if text_bg.rect().contains(text_bg.mapFromScene(pos)):
                return label_id
            rect = item.rect()
            if not rect.adjusted(-outside_margin, -outside_margin, outside_margin, outside_margin).contains(pos):
                continue

            if rect.contains(pos):
                distance = min(
                    pos.x() - rect.left(), rect.right() - pos.x(),
                    pos.y() - rect.top(), rect.bottom() - pos.y(),
                )
                if distance <= inside_margin and distance < nearest:
                    selected, nearest = label_id, distance
            elif outside_margin > 0:
                selected = label_id
                break
        return selected

    def _adjust_bbox_center(self, rect: QRectF) -> QRectF | None:
        bound = self._image_item.boundingRect()

        x1 = max(0, int(round(rect.left())))
        y1 = max(0, int(round(rect.top())))
        x2 = min(int(round(bound.width())), int(round(rect.right())))
        y2 = min(int(round(bound.height())), int(round(rect.bottom())))

        if x1 >= x2 or y1 >= y2:
            return None
        
        image = self._image_item.pixmap().toImage().convertToFormat(QImage.Format.Format_RGB888)
        crop_image = image.copy(x1, y1, x2 - x1, y2 - y1)
        width = crop_image.width()
        height = crop_image.height()
        if width <= 0 or height <= 0:
            return None

        pixels = np.frombuffer(
            crop_image.bits(),
            dtype=np.uint8,
        ).reshape(height, crop_image.bytesPerLine())
        crop = pixels[:, :width * 3].reshape(height, width, 3)
        gray = cv.cvtColor(crop, cv.COLOR_RGB2GRAY)

        vertical_profile = np.mean(gray, axis=0)
        darkest_x = x1 + int(np.argmin(vertical_profile)) + 0.5
        diff = darkest_x - rect.center().x()

        new_rect = QRectF(rect).translated(diff, 0)

        # 이미지 경계 안으로 이동
        if new_rect.left() < bound.left():
            new_rect.moveLeft(bound.left())
        if new_rect.right() > bound.right():
            new_rect.moveRight(bound.right())

        return new_rect

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """현재 선택된 박스에 적용할 클래스 변경·삭제 메뉴를 표시합니다."""
        event.accept()
        if self.is_overview or self.state not in (InteractionState.IDLE, InteractionState.LABEL_SELECTED):
            return

        label_id = self._selected_label_ids[0] if self._selected_label_ids else None
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            clicked_label_id = self._label_id_at(self.mapToScene(event.pos()))
            if clicked_label_id is None:
                return
            label_id = clicked_label_id
            self._context_label_id = clicked_label_id
            if label_id not in self._selected_label_ids:
                self.select_label(label_id)
        else:
            self._context_label_id = label_id
        if self.state != InteractionState.LABEL_SELECTED or label_id is None:
            return
        class_id, _ = self._label_items[label_id]
        for action in self._class_actions.actions():
            action.setChecked(action.data() == class_id)
        self._box_menu.popup(event.globalPos())

    def _on_label_menu_action(self, action: QAction) -> None:
        """메뉴 선택에 따라 박스를 삭제하거나 클래스 ID와 표시를 바꾸고 변경 라벨을 전달합니다."""
        if self.is_overview or self.state != InteractionState.LABEL_SELECTED:
            return
        label_id = self._context_label_id
        if label_id is None or label_id not in self._label_items:
            return

        if action == self._delete_action:
            if label_id in self._selected_label_ids:
                self.select_label(label_id, toggle=True)
            _, item = self._label_items.pop(label_id)
            self._scene.removeItem(item)

            overlay = self._selection_overlays.pop(label_id, None)
            if overlay is not None:
                self._scene.removeItem(overlay)
            handles = self._handles.pop(label_id, None)
            if handles is not None:
                for marker in handles.values():
                    self._scene.removeItem(marker)

            self._context_label_id = None
            self.label_delete_requested.emit(self.get_labels())
            return
        elif action == self._bbox_center_action:
            class_id, item = self._label_items[label_id]
            rect = item.rect()
            new_rect = self._adjust_bbox_center(rect)
            changed = new_rect is not None and new_rect != rect

            if changed:
                item.setRect(new_rect)
                self._update_label_class_display(item, class_id)
                self._update_selection_markers()
                self.label_updated.emit(self.get_labels())
            self._context_label_id = None
            self.state = (
                InteractionState.LABEL_SELECTED
                if self._selected_label_ids
                else InteractionState.IDLE
            )
            return

        class_id = action.data()
        previous_class, item = self._label_items[label_id]
        changed = class_id != previous_class
        if changed:
            self._update_label_class_display(item, class_id)
            self._label_items[label_id] = (class_id, item)

        if changed:
            self.label_class_changed.emit(self.get_labels())
        self._context_label_id = None
        self.state = (
            InteractionState.LABEL_SELECTED
            if self._selected_label_ids
            else InteractionState.IDLE
        )

    def wheelEvent(self, event):
        """Ctrl+휠 입력으로 마우스 위치를 중심으로 확대·축소합니다. 다른 휠 입력은 상위 위젯에 넘깁니다."""
        if (self.state not in (InteractionState.IDLE, InteractionState.LABEL_SELECTED)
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

    def set_drawing_class(self, class_id: int) -> None:
        """새로 그릴 박스의 클래스 ID를 지정합니다. 음수이면 박스 생성을 막습니다."""
        self._current_class_id = class_id if class_id >= 0 else None

    def visible_label_ids(self) -> list[int]:
        return [idx for idx, (_, item) in self._label_items.items() if item.isVisible()]

    @property
    def first_selected_label_id(self) -> int | None:
        return self._selected_label_ids[0] if self._selected_label_ids else None

    def select_label(self, label_id: int | None, *, toggle: bool = False) -> bool:
        """ID를 단독 선택하거나 기존 선택에서 토글합니다. None은 전체 선택 해제입니다."""
        previous = self._selected_label_ids.copy()
        if label_id is None:
            self._selected_label_ids.clear()
        elif toggle and label_id in self._selected_label_ids:
            self._selected_label_ids.remove(label_id)
        elif label_id not in self._label_items or not self._label_items[label_id][1].isVisible():
            return False
        elif toggle:
            self._selected_label_ids.append(label_id)
        else:
            self._selected_label_ids = [label_id]
        self.state = InteractionState.LABEL_SELECTED if self._selected_label_ids else InteractionState.IDLE
        self._update_selection_markers()
        if not self.is_overview and previous != self._selected_label_ids:
            self.selection_changed.emit(self._selected_label_ids)
        return True

    def set_label_visibility(self, visible: dict[int, bool]) -> None:
        """현재 이미지의 박스와 클래스명만 숨기거나 표시하며 객체는 유지합니다."""
        for label_id, show in visible.items():
            item = self._label_items[label_id][1]
            if item.isVisible() != show:
                item.setVisible(show)
        if self._selected_label_ids and not visible.get(self._selected_label_ids[0], True):
            self._reset_drag_state(cancel=True)
            self.select_label(None)

    def _update_selection_markers(self) -> None:
        """선택된 모든 라벨의 overlay와 리사이즈 핸들을 갱신합니다."""
        for overlay in self._selection_overlays.values():
            overlay.hide()
        for handles in self._handles.values():
            for marker in handles.values():
                marker.hide()

        for label_id in self._selected_label_ids:
            entry = self._label_items.get(label_id)
            if entry is None:
                continue
            _, item = entry
            if not item.isVisible() or item.opacity() == 0:
                continue

            label_rect = item.rect()
            overlay = self._selection_overlays.get(label_id)
            if overlay is None:
                overlay = self._create_selection_overlay(label_id)
            overlay.setRect(label_rect)
            overlay.show()
            if self.is_overview:
                continue

            handles = self._handles.get(label_id)
            if handles is None:
                handles = self._create_label_handles(label_id)
            for handle, marker in handles.items():
                x, y = handle.value
                marker.setPos(label_rect.center() + QPointF(
                    x * label_rect.width() / 2,
                    y * label_rect.height() / 2,
                ))
                marker.show()

    def _reset_drag_state(self, cancel: bool = False) -> None:
        """드래그 상태를 끝냅니다. cancel이면 이동·크기 변경 전 박스를 복원하고 그리던 박스는 버립니다."""
        if cancel:
            if self.state == InteractionState.EDITING_LABEL:
                if self._resize_handle is not None and self._resize_origin is not None:
                    label_id = self._resize_handle[0]
                    class_id, item = self._label_items[label_id]
                    item.setRect(self._resize_origin)
                    self._update_label_class_display(item, class_id)
                else:
                    for label_id, origin in self._move_origins.items():
                        class_id, item = self._label_items[label_id]
                        item.setRect(origin)
                        self._update_label_class_display(item, class_id)
            self._update_selection_markers()
        self._active_button = None
        self._last_pos = None
        self._start_scene_pos = None
        self._resize_handle = None
        self._resize_origin = None
        self._move_origins.clear()
        self._pressed_label_id = None
        self.viewport().unsetCursor()
        self.state = (
            InteractionState.LABEL_SELECTED
            if self._selected_label_ids
            else InteractionState.IDLE
        )

    def _resize_handle_at(self, pos: QPoint) -> tuple[int, ResizeHandle] | None:
        """화면 좌표에 닿은 라벨별 리사이즈 핸들을 반환합니다."""
        selected, nearest = None, float("inf")
        for label_id, handles in self._handles.items():
            for handle, marker in handles.items():
                if not marker.isVisible():
                    continue
                offset = pos - self.mapFromScene(marker.pos())
                distance = offset.manhattanLength()
                if marker.rect().contains(QPointF(offset)) and distance < nearest:
                    selected, nearest = (label_id, handle), distance
        return selected

    def _update_cursor(self, pos: QPoint) -> None:
        """마우스의 위치에 따라 커서 모양을 바꿉니다.
        커서 종류 작성 필요
        """
        cursor = Qt.CursorShape.ArrowCursor
        if self.state == InteractionState.PANNING:
            cursor = Qt.CursorShape.ClosedHandCursor
        elif not self.is_overview and not self._image_item.pixmap().isNull():
            handle = self._resize_handle if self._active_button is not None else self._resize_handle_at(pos)
            if handle is not None:
                x, y = handle[1].value
                if not x:
                    cursor = Qt.CursorShape.SizeVerCursor
                elif not y:
                    cursor = Qt.CursorShape.SizeHorCursor
                elif x == y:
                    cursor = Qt.CursorShape.SizeFDiagCursor
                else:
                    cursor = Qt.CursorShape.SizeBDiagCursor
            elif self.state == InteractionState.EDITING_LABEL:
                cursor = Qt.CursorShape.ClosedHandCursor
            elif self.state == InteractionState.DRAWING_LABEL:
                cursor = Qt.CursorShape.CrossCursor
            elif self._label_id_at(self.mapToScene(pos)) is not None:
                cursor = Qt.CursorShape.OpenHandCursor
        self.viewport().setCursor(cursor)

    def highlight_review_region(self, rect: QRectF) -> None:
        self._review_rect = QRectF(rect)
        self.viewport().update()

    def change_selected_label_classes(self, class_id: int) -> bool:
        """선택된 모든 라벨들의 클래스 id를 변경합니다. mainwindow에서 키보드 입력을 받아 동작합니다."""
        if self.is_overview or self.state != InteractionState.LABEL_SELECTED or not self._selected_label_ids:
            return False
        if not 0 <= class_id < len(self._class_names):
            return False

        changed = False

        for label_id in self._selected_label_ids:
            previous_class, item = self._label_items[label_id]
            if previous_class == class_id:
                continue
            self._update_label_class_display(item, class_id)
            self._label_items[label_id] = (class_id, item)
            changed = True

        if changed:
            self.label_class_changed.emit(self.get_labels())

        return changed

    def changeEvent(self, event) -> None:
        """작업 실행 등으로 캔버스가 비활성화되면 완료되지 않은 드래그를 취소합니다."""
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._box_menu.close()
            self._reset_drag_state(cancel=True)
        super().changeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """누른 버튼과 위치에 따라 화면 이동, 박스 생성·선택·이동 또는 크기 조절을 시작합니다."""
        if self.is_overview:
            event.accept()
            return
        if (self.state not in (InteractionState.IDLE, InteractionState.LABEL_SELECTED)
            or self._image_item.pixmap().isNull()
        ):
            event.ignore()
            return

        button = event.button()
        pos = event.position().toPoint()
        scene_pos = self.mapToScene(pos)
        if button == Qt.MouseButton.MiddleButton:
            self.state = InteractionState.PANNING
        elif button == Qt.MouseButton.LeftButton:
            ctrl_pressed = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)

            self._resize_handle = self._resize_handle_at(pos)

            if self._resize_handle is not None:
                label_id = self._resize_handle[0]
                if label_id not in self._selected_label_ids:
                    self.select_label(label_id)
            elif ctrl_pressed:
                label_id = self._label_id_at(scene_pos)
                self.select_label(label_id, toggle=True)
                event.accept()
                return
            else:
                label_id = self._label_id_at(scene_pos)
                self._pressed_label_id = label_id
                if label_id is None:
                    self.select_label(None)
                elif label_id not in self._selected_label_ids:
                    self.select_label(label_id)
            if self._selected_label_ids:
                self.state = InteractionState.EDITING_LABEL
                if self._resize_handle is not None:
                    label_id = self._resize_handle[0]
                    self._resize_origin = self._label_items[label_id][1].rect()
                    self._move_origins.clear()
                else:
                    self._resize_origin = None
                    self._move_origins = {
                        label_id: self._label_items[label_id][1].rect()
                        for label_id in self._selected_label_ids
                    }
            else:
                self.state = InteractionState.IDLE
                if self._current_class_id is None:
                    event.accept()
                    return
                self.state = InteractionState.DRAWING_LABEL
                self._drawing_area.setRect(QRectF(scene_pos, scene_pos))
                self._drawing_area.show()
        else:
            super().mousePressEvent(event)
            return

        self._active_button = button
        self._last_pos = pos
        self._start_scene_pos = scene_pos
        self._update_cursor(pos)
        event.accept()

    def _update_drag(self, event: QMouseEvent) -> None:
        """마우스 좌표에 따라 화면을 이동하거나 생성·이동·크기 조절 중인 박스를 갱신합니다."""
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
        if self.is_overview:
            self._reset_drag_state(cancel=True)
            return

        bounds = self._image_item.boundingRect()
        scene_pos = self.mapToScene(pos)
        if self.state == InteractionState.DRAWING_LABEL:
            rect = QRectF(self._start_scene_pos, scene_pos).normalized()
            self._drawing_area.setRect(rect.intersected(bounds))
            return

        delta = scene_pos - self._start_scene_pos
        if self._resize_handle is None:
            for label_id, origin in self._move_origins.items():
                rect = QRectF(origin)
                left = min(rect.left() + delta.x(), bounds.right() - rect.width())
                top = min(rect.top() + delta.y(), bounds.bottom() - rect.height())
                rect.moveTo(max(bounds.left(), left), max(bounds.top(), top))
                _, item = self._label_items[label_id]
                if item.rect() == rect:
                    continue
                item.setRect(rect)
                text_bg = item.childItems()[0]
                title_y = rect.top() - text_bg.rect().height()
                text_bg.setPos(rect.left(), title_y if title_y >= 0 else rect.bottom() + 2)
            self._update_selection_markers()
            return

        rect = QRectF(self._resize_origin)
        x, y = self._resize_handle[1].value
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

        target_id = self._resize_handle[0]
        _, item = self._label_items[target_id]
        if item.rect() == rect:
            return
        item.setRect(rect)
        text_bg = item.childItems()[0]
        title_y = rect.top() - text_bg.rect().height()
        text_bg.setPos(rect.left(), title_y if title_y >= 0 else rect.bottom() + 2)
        self._update_selection_markers()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """드래그 중이면 화면이나 박스를 갱신하고, 드래그 중이 아니면 포인터 위치와 커서 모양을 갱신합니다."""
        self.pointer_moved.emit(self.mapToScene(event.position().toPoint()))
        if self._active_button is None:
            super().mouseMoveEvent(event)
            self._update_cursor(event.position().toPoint())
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
        if self._active_button is None:
            event.accept()
            return
        action = self.state
        origin = self._resize_origin
        resize_handle = self._resize_handle
        move_origins = self._move_origins.copy()
        clicked_without_drag = (
            action == InteractionState.EDITING_LABEL
            and resize_handle is None
            and self._pressed_label_id is not None
            and self._last_pos is not None
            and (event.position().toPoint() - self._last_pos).manhattanLength() == 0
        )
        pressed_label_id = self._pressed_label_id
        if clicked_without_drag and len(self._selected_label_ids) > 1:
            self.select_label(pressed_label_id)
        self._reset_drag_state()
        self._update_cursor(event.position().toPoint())
        event.accept()

        if action == InteractionState.DRAWING_LABEL:
            bbox = self._drawing_area.rect()
            self._drawing_area.hide()
            class_id = self._current_class_id
            if (class_id is None or bbox.width() < self._min_box_size or bbox.height() < self._min_box_size):
                return
            label_id = self._next_idx
            self._next_idx += 1
            item = self._create_label_item(class_id, bbox)
            self._label_items[label_id] = (class_id, item)
            self.label_add_requested.emit(self.get_labels())
        elif action == InteractionState.EDITING_LABEL:
            changed = (
                any(self._label_items[label_id][1].rect() != old_rect
                    for label_id, old_rect in move_origins.items())
                if resize_handle is None
                else self._label_items[resize_handle[0]][1].rect() != origin
            )
            if changed:
                self.label_updated.emit(self.get_labels())

    def keyPressEvent(self, event):
        """선택 박스의 클래스·표시·삭제와 확대·축소를 처리하고 창 단축키는 상위에 넘깁니다."""
        if self.is_overview:
            event.ignore()
            return
        if (event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            # 이전/다음 이미지 조작입니다. Mainwindow로 넘겨 처리합니다.
            if self.state in (InteractionState.IDLE, InteractionState.LABEL_SELECTED):
                event.ignore()
            else:
                event.accept()
            return
        ctrl_pressed = (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if self.state not in (InteractionState.IDLE, InteractionState.LABEL_SELECTED):
            event.ignore()
            return
        if ctrl_pressed and event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            factor = self._zoom_factor
        elif ctrl_pressed and event.key() == Qt.Key.Key_Minus:
            factor = 1 / self._zoom_factor
        elif event.key() == Qt.Key.Key_Left:
            self.fit_region(self.fit_rect)
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Right:
            factor = self._zoom_factor
        elif self.state == InteractionState.LABEL_SELECTED and event.key() == Qt.Key.Key_Q:
            bounds = self._image_item.boundingRect()
            new_rects: dict[int, QRectF] = {}

            for label_id in self._selected_label_ids:
                _, item = self._label_items[label_id]
                rect = item.rect()
                new_rect = QRectF(rect.left(), bounds.top(), rect.width(), bounds.height())
                if not bounds.contains(new_rect):
                    event.accept()
                    return
                new_rects[label_id] = new_rect

            for label_id, new_rect in new_rects.items():
                class_id, item = self._label_items[label_id]
                item.setRect(new_rect)
                self._update_label_class_display(item, class_id)

            if new_rects:
                self._update_selection_markers()
                self.label_updated.emit(self.get_labels())
            event.accept()
            return

        elif self.state == InteractionState.LABEL_SELECTED and event.key() == Qt.Key.Key_Delete:
            for label_id in self._selected_label_ids:
                _, item = self._label_items.pop(label_id)
                self._scene.removeItem(item)
                overlay = self._selection_overlays.pop(label_id, None)
                if overlay is not None:
                    self._scene.removeItem(overlay)
                handles = self._handles.pop(label_id, None)
                if handles is not None:
                    for marker in handles.values():
                        self._scene.removeItem(marker)
            self.select_label(None)
            self.label_delete_requested.emit(self.get_labels())
            event.accept()
            return
        elif self.state == InteractionState.LABEL_SELECTED and ctrl_pressed and event.key() in (
            Qt.Key.Key_BracketLeft,Qt.Key.Key_BracketRight, Qt.Key.Key_BraceLeft, Qt.Key.Key_BraceRight):
            if not self._selected_label_ids:
                event.accept()
                return

            bounds = self._image_item.boundingRect()
            step = 5 if event.modifiers() & Qt.KeyboardModifier.AltModifier else 1
            if event.key() in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BraceLeft):
                step = -step
            vertical = event.key() in (Qt.Key.Key_BraceLeft, Qt.Key.Key_BraceRight,)
            new_rects: dict[int, QRectF] = {}
            for label_id in self._selected_label_ids:
                _, item = self._label_items[label_id]
                rect = item.rect()
                current_size = rect.height() if vertical else rect.width()
                requested_size = current_size + step
                if requested_size < self._min_box_size:
                    event.accept()
                    return

                if vertical:
                    center_y = rect.center().y()
                    new_rect = QRectF(rect.left(), center_y - requested_size / 2, rect.width(), requested_size)
                else:
                    center_x = rect.center().x()
                    new_rect = QRectF(center_x - requested_size / 2, rect.top(), requested_size, rect.height())

                if not bounds.contains(new_rect):
                    event.accept()
                    return

                new_rects[label_id] = new_rect

            for label_id, new_rect in new_rects.items():
                class_id, item = self._label_items[label_id]
                item.setRect(new_rect)
                self._update_label_class_display(item, class_id)
            if new_rects:
                self._update_selection_markers()
                self.label_updated.emit(self.get_labels())
            event.accept()
            return

        else:
            event.ignore()
            return

        self.zoom_by(factor)
        event.accept()
