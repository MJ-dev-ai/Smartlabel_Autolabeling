"""
객체 검출을 위한 바운딩 박스(Bounding Box) 기반의 이미지 라벨링 캔버스입니다.
이미지 표시 및 화면 제어, 라벨 생성, 선택, 편집, 삭제 기능을 제공합니다.

화면 제어
    - Ctrl + 마우스 휠 또는 Ctrl + +/- 키로 이미지를 확대하거나 축소합니다.
    - 휠 클릭 드래그로 화면을 이동합니다.
    - 이미지의 종횡비를 유지하면서 캔버스 크기에 맞춰 표시할 수 있습니다.

라벨 생성 및 선택
    - 라벨링 패널에서 클래스를 지정한 후 좌클릭 드래그로 라벨을 생성합니다.
    - 기존 라벨의 테두리를 좌클릭하여 해당 라벨을 선택합니다.
    - 선택된 라벨에는 크기 조절을 위한 핸들이 표시됩니다.

라벨 편집 및 삭제
    - 라벨의 테두리를 드래그하여 위치를 변경합니다.
    - 선택된 라벨의 핸들을 드래그하여 크기를 변경합니다.
    - Q 키로 선택된 모든 라벨의 높이를 이미지 크기에 맞춥니다.
    - 라벨을 우클릭하여 클래스를 변경하거나 해당 라벨을 삭제합니다.
    - Delete 키를 눌러 선택된 라벨을 삭제합니다.
    - 라벨 생성 및 편집 중에는 삭제 기능을 제한합니다.

데이터 연동
    - 외부에서 전달받은 이미지와 라벨 정보를 캔버스에 표시합니다.
    - 라벨 생성, 변경, 삭제 시 Signal을 통해 변경 사항을 외부에 전달합니다.
    - 화면 배율과 마우스 포인터의 이미지 좌표를 Signal로 전달합니다.

작성자: 장민규
"""

import math
from collections.abc import Iterable
from pathlib import Path
from PySide6.QtCore import QEvent, Qt, QRectF, QPoint, QPointF, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QContextMenuEvent, QFont, QMouseEvent, QPainter,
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


def _cosmetic_pen(color: QColor, width: int = 1, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


# ---------------------------------------------------------------------------
# 이미지 캔버스
# ---------------------------------------------------------------------------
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
    grid_selected = Signal(QPointF)

    def __init__(
        self, parent, root_path: Path | None = None,
        class_names: list[str] | None = None, is_overview: bool = False,
    ):
        """이미지·박스·선택 핸들을 그릴 장면과 클래스 변경·삭제 메뉴를 만듭니다."""
        super().__init__(parent)

        # 이미지 장면
        self._root_path = (ROOT / root_path).resolve() if root_path is not None else ROOT
        self.image_paths: list[Path] = []
        self._current_image_id: int | None = None
        self._source_bgr: np.ndarray | None = None
        self._pointer_view_pos: QPoint | None = None
        self._image_effect_settings = ImageEffectSettings()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._image_item = QGraphicsPixmapItem()
        self._image_item.setZValue(0)
        self._scene.addItem(self._image_item)

        # 검수 오버뷰
        self.is_overview = is_overview
        self.review_mode = "normal"
        self.grid_size = 1
        self._grid_pen = _cosmetic_pen(QColor(43, 43, 43))
        self._review_rect = QRectF()
        self._review_rect_pen = _cosmetic_pen(QColor(255, 0, 0))

        # 라벨과 클래스 메뉴
        self._label_items: dict[int, tuple[int, QGraphicsRectItem]] = {}
        self._label_pens = [_cosmetic_pen(color, 2) for color in label_color]
        self._no_pen = QPen(Qt.PenStyle.NoPen)
        self._next_id = 0
        self._current_class_id: int | None = None
        self._context_label_id: int | None = None
        self._box_menu = QMenu(self)
        self._class_actions = QActionGroup(self._box_menu)
        self.set_class_names(class_names or [])
        self._box_menu.triggered.connect(self._on_label_menu_action)

        # 검출 후보
        self._prediction_items: list[QGraphicsRectItem] = []
        self._prediction_pens = [_cosmetic_pen(color, 2, Qt.PenStyle.DashLine) for color in label_color]

        # 박스 선택과 그리기
        self._selected_label_ids: list[int] = []
        self._selection_overlays: dict[int, QGraphicsRectItem] = {}
        self._label_select_margin = 8  # 박스 안쪽, 화면 기준 px
        self._label_select_margin_outside = 4  # 박스 바깥쪽, 화면 기준 px
        self._selection_pen = _cosmetic_pen(
            QColor("yellow" if is_overview else "white"), 2,
            Qt.PenStyle.SolidLine if is_overview else Qt.PenStyle.DashLine,
        )
        self._drawing_area = QGraphicsRectItem()
        self._drawing_area.setPen(self._selection_pen)
        self._drawing_area.setZValue(2)
        self._drawing_area.hide()
        self._scene.addItem(self._drawing_area)
        self._min_box_size = 2  # 원본 이미지 기준 px

        self.mm_ruler_enabled = False  # mm 눈금자 표시
        self.mm_per_pixel: float | None = None

        # 마우스 드래그와 크기 조절
        self.state = InteractionState.IDLE
        self._active_button = None
        self._start_scene_pos = None
        self._last_pos = None
        self._pressed_label_id: int | None = None
        self._move_origins: dict[int, QRectF] = {}
        self._handles: dict[int, dict[ResizeHandle, QGraphicsRectItem]] = {}
        self._handle_size = 8  # 화면 기준 px
        self._resize_handle: tuple[int, ResizeHandle] | None = None
        self._resize_origin: QRectF | None = None
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus if is_overview else Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)

        # 화면 맞춤과 확대·축소
        self.fit_rect = QRectF()  # 현재 모드 기준 fit 박스
        self._view_margin = 0 if is_overview else 32
        self._zoom_factor = 1.15
        self._min_scale = 0.01
        self._max_scale = 10.0
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    # ---------------------------------------------------------------------------
    # 이미지 표시
    # ---------------------------------------------------------------------------
    @property
    def pointer_rgb(self) -> tuple[int, int, int] | None:
        """현재 포인터 아래 원본 픽셀의 RGB를 반환합니다. 이미지 밖이면 None입니다."""
        image = self._source_bgr
        if image is None or self._pointer_view_pos is None:
            return None
        point = self.mapToScene(self._pointer_view_pos)
        x, y = point.x(), point.y()
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            return None
        b, g, r = image[int(y), int(x)]
        return int(r), int(g), int(b)

    def clear_image(self) -> None:
        """현재 이미지·후보·편집 박스를 지우고 선택·드래그·배율을 초기화합니다."""
        self.display_labels([])
        self.display_predictions([])
        self._image_item.setPixmap(QPixmap())
        self._current_image_id = None
        self._source_bgr = None
        self._pointer_view_pos = None
        self.fit_rect = QRectF()
        self.image_size_changed.emit(QRectF())
        self.resetTransform()
        self.zoom_changed.emit(1.0)

    def display_image(
        self,
        image_id: int | None = None,
        labels: list[tuple[int, int, tuple[float, float, float, float]]] | None = None,
        *,
        fit_to_view: bool = False,
        candidate_ids: Iterable[int] = (),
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
        self._source_bgr = source
        if labels is not None:
            self.display_labels(labels, candidate_ids=candidate_ids)
        if opening_image:
            self._pointer_view_pos = None
            self._review_rect = QRectF()
            self.fit_rect = self._image_item.boundingRect()
            self._current_image_id = image_id
            self.display_predictions([])
            self._scene.setSceneRect(self._image_item.boundingRect())
        self.image_size_changed.emit(self._image_item.boundingRect())
        if fit_to_view:
            self.fit_region(self._image_item.boundingRect())

    def set_image_effect_settings(self, settings: ImageEffectSettings) -> None:
        """표시 효과 설정을 교체하고 현재 이미지에 다시 적용합니다."""
        self._image_effect_settings = settings
        if not self.is_overview:
            self.display_image()

    # ---------------------------------------------------------------------------
    # 라벨과 검출 후보 표시
    # ---------------------------------------------------------------------------
    def display_labels(self, labels: list, *, candidate_ids: Iterable[int] = ()) -> None:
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
        self._next_id = max(max(self._label_items, default=-1), max(candidate_ids, default=-1)) + 1
        if self.is_overview:
            self._update_selection_markers()
        else:
            self.labels_changed.emit(labels)

    def get_labels(self, *, selected_only: bool = False) -> list[tuple[int, int, tuple[float, float, float, float]]]:
        """전체 또는 선택한 라벨을 원본 이미지 좌표로 반환합니다."""
        labels = []
        for label_id in self._selected_label_ids if selected_only else self._label_items:
            class_id, item = self._label_items[label_id]
            labels.append((label_id, class_id, item.rect().getRect()))
        return labels

    def _create_label_item(self, class_id: int, bbox: QRectF) -> QGraphicsRectItem:
        """박스와 클래스 이름표를 만들어 장면에 추가하고 박스 아이템을 반환합니다."""
        item = QGraphicsRectItem(bbox)
        item.setZValue(1)
        text_bg = QGraphicsRectItem(item)
        text_bg.setPen(self._no_pen)
        text_item = QGraphicsSimpleTextItem(text_bg)
        text_item.setBrush(QColor("#FFFFFF"))
        self._update_label_class_display(item, class_id)
        self._scene.addItem(item)
        return item

    def _update_label_class_display(self, item: QGraphicsRectItem, class_id: int) -> None:
        """클래스에 맞춰 박스 테두리 색상과 이름표의 색상·텍스트·위치를 갱신합니다."""
        bbox = item.rect()
        pen = self._label_pens[class_id % len(self._label_pens)]
        name = self._class_names[class_id] if 0 <= class_id < len(self._class_names) else str(class_id)

        item.setPen(pen)
        text_bg = item.childItems()[0]
        text_bg.setBrush(pen.color())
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

    def display_predictions(self, predictions) -> None:
        """미검수 후보를 편집 라벨과 분리된 점선 박스로 표시합니다."""
        for item in self._prediction_items:
            self._scene.removeItem(item)
        self._prediction_items.clear()
        for prediction in predictions:
            item = QGraphicsRectItem(QRectF(*prediction.bbox))
            pen = self._prediction_pens[prediction.class_id % len(self._prediction_pens)]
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

    # ---------------------------------------------------------------------------
    # 클래스 선택과 편집 메뉴
    # ---------------------------------------------------------------------------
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

    def set_drawing_class(self, class_id: int) -> None:
        """새로 그릴 박스의 클래스 ID를 지정합니다. 음수이면 박스 생성을 막습니다."""
        self._current_class_id = class_id if class_id >= 0 else None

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
            self.delete_labels([label_id])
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

    # ---------------------------------------------------------------------------
    # 라벨 선택과 핸들
    # ---------------------------------------------------------------------------
    def visible_label_ids(self) -> list[int]:
        return [idx for idx, (_, item) in self._label_items.items() if item.isVisible()]

    @property
    def selected_label_ids(self) -> list[int]:
        return self._selected_label_ids.copy()

    @property
    def first_selected_label_id(self) -> int | None:
        return self._selected_label_ids[0] if self._selected_label_ids else None

    def select_label(self, label_id: int | None, *, toggle: bool = False) -> bool:
        """ID를 단독 선택하거나 기존 선택에서 토글합니다. None은 전체 선택 해제입니다."""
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
                marker.setPos(label_rect.center() + QPointF(x * label_rect.width() / 2, y * label_rect.height() / 2))
                marker.show()
        if not self.is_overview:
            self.selection_changed.emit(self._selected_label_ids)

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

    # ---------------------------------------------------------------------------
    # 선택한 박스 편집
    # ---------------------------------------------------------------------------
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

    def delete_labels(self, label_ids: Iterable[int]) -> None:
        """주어진 ID의 박스를 삭제하고 남은 선택을 유지합니다. 삭제가 있으면 한 번 알립니다."""
        if not self.isEnabled() or self.is_overview:
            return
        if self.state not in (InteractionState.IDLE, InteractionState.LABEL_SELECTED):
            return
        targets = self._label_items.keys() & set(label_ids)
        if not targets:
            return
        for label_id in targets:
            _, item = self._label_items.pop(label_id)
            self._scene.removeItem(item)
            overlay = self._selection_overlays.pop(label_id, None)
            if overlay is not None:
                self._scene.removeItem(overlay)
            for marker in self._handles.pop(label_id, {}).values():
                self._scene.removeItem(marker)

        if self._context_label_id in targets:
            self._context_label_id = None
        remaining = [i for i in self._selected_label_ids if i not in targets]
        if remaining != self._selected_label_ids:
            self._selected_label_ids = remaining
            self.state = InteractionState.LABEL_SELECTED if remaining else InteractionState.IDLE
            self._update_selection_markers()
        self.label_delete_requested.emit(self.get_labels())

    def extend_selected_to_image_height(self) -> None:
        """선택한 모든 박스의 세로 범위를 이미지 높이에 맞춥니다."""
        bounds = self._image_item.boundingRect()
        rects = {}
        for label_id in self._selected_label_ids:
            rect = self._label_items[label_id][1].rect()
            rects[label_id] = QRectF(rect.left(), bounds.top(), rect.width(), bounds.height())
        self._apply_selected_rects(rects)

    def resize_selected_labels(self, pixels: int, *, vertical: bool) -> None:
        """선택 박스의 중심을 유지하며 지정한 축의 크기를 픽셀 단위로 변경합니다."""
        rects = {}
        for label_id in self._selected_label_ids:
            rect = self._label_items[label_id][1].rect()
            size = rect.height() if vertical else rect.width()
            if size + pixels < self._min_box_size:
                return
            half = pixels / 2
            rects[label_id] = (rect.adjusted(0, -half, 0, half) if vertical
                               else rect.adjusted(-half, 0, half, 0))
        self._apply_selected_rects(rects)

    def _apply_selected_rects(self, rects: dict[int, QRectF]) -> None:
        """모든 박스가 경계 안에 있을 때만 편집을 한 번에 반영합니다."""
        if not self.isEnabled() or self.is_overview or self.state != InteractionState.LABEL_SELECTED or not rects:
            return
        bounds = self._image_item.boundingRect()
        if any(not bounds.contains(rect) for rect in rects.values()):
            return
        for label_id, rect in rects.items():
            class_id, item = self._label_items[label_id]
            item.setRect(rect)
            self._update_label_class_display(item, class_id)
        self._update_selection_markers()
        self.label_updated.emit(self.get_labels())

    # ---------------------------------------------------------------------------
    # 캔버스 오버레이
    # ---------------------------------------------------------------------------
    def set_review_mode(self, mode: str) -> None:
        self.review_mode = mode
        self.viewport().update()

    def set_overview_selection(self, label_ids: list[int]) -> None:
        """편집 캔버스의 선택을 검수 화면에 강조 표시합니다."""
        self._selected_label_ids = list(label_ids)
        self._update_selection_markers()

    def highlight_review_region(self, rect: QRectF) -> None:
        self._review_rect = QRectF(rect)
        self.viewport().update()

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if self._current_image_id is None:
            return
        if not self.is_overview:
            if self.mm_ruler_enabled and self.mm_per_pixel is not None:
                self.draw_rulers(painter, self.mm_per_pixel)
                self.draw_mouse_distance_guides(painter, self.mm_per_pixel)
            return
        if self.review_mode not in ("grid", "label"):
            return
        bounds = self._image_item.boundingRect()
        if bounds.isEmpty():
            return

        painter.save()
        painter.setClipRect(bounds, Qt.ClipOperation.IntersectClip)
        if self.review_mode == "grid" and self.grid_size > 0:
            painter.setPen(self._grid_pen)
            width, height = int(bounds.width()), int(bounds.height())
            for i in range(self.grid_size + 1):
                x = i * width // self.grid_size
                y = i * height // self.grid_size
                painter.drawLine(x, 0, x, height)
                painter.drawLine(0, y, width, y)

        if not self._review_rect.isEmpty():
            painter.setPen(self._review_rect_pen)
            painter.setBrush(QColor(255, 0, 0, 30))
            painter.drawRect(self._review_rect)
        painter.restore()

    def set_ruler_visible(self, visible: bool) -> None:
        self.mm_ruler_enabled = visible
        self.viewport().update()

    def draw_rulers(self, painter: QPainter, mm_per_pixel: float) -> None:
        """보이는 이미지의 위·왼쪽에 원본 좌표 기준 mm 눈금을 그립니다."""
        # 원본 이미지 좌표를 사용하기 위한 inverse Transform
        transform = self.viewportTransform()
        inverse, invertible = transform.inverted()
        image_rect = transform.mapRect(self._image_item.boundingRect())
        visible_rect = image_rect.intersected(QRectF(self.viewport().rect()))
        if not invertible or visible_rect.isEmpty():
            return

        # mm 단위 눈금 간격을 구하기 위한 이미지 기준 절대좌표
        origin_screen_x, origin_screen_y = transform.map(0.0, 0.0)
        one_x_screen, _ = transform.map(1.0, 0.0)
        _, one_y_screen = transform.map(0.0, 1.0)
        # mm_per_pixel을 사용해 mm거리를 구함. mm_per_pixel은 project 세팅 파일에서 가져옴
        pixels_per_mm_x = abs(one_x_screen - origin_screen_x) / mm_per_pixel
        pixels_per_mm_y = abs(one_y_screen - origin_screen_y) / mm_per_pixel

        # 현재 이미지 줌 상태에서 눈금 간격이 70 px 이상 벌어지는 눈금 간격을 선택
        def ruler_steps(pixels_per_mm):
            candidates = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0,
                          100.0, 200.0, 500.0)
            major = candidates[-1]
            for candidate in candidates:
                if candidate * pixels_per_mm >= 70.0:
                    major = candidate
                    break
            leading = int(major / (10 ** math.floor(math.log10(major))))
            minor = major / (4.0 if leading == 2 else 5.0)
            return major, minor

        major_x, minor_x = ruler_steps(pixels_per_mm_x)
        major_y, minor_y = ruler_steps(pixels_per_mm_y)
        ruler_color = QColor(255, 80, 80, 210)
        label_color = QColor(255, 225, 225)
        eps = 1e-6

        painter.save()
        try:
            painter.setWorldTransform(inverse, True)
            painter.setClipRect(visible_rect, Qt.ClipOperation.IntersectClip)
            font = QFont("Arial")
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)

            # 현재 보이는 이미지 전체 기준 양 끝의 mm 좌표 계산
            x_start_orig, y_start_orig = inverse.map(visible_rect.left(), visible_rect.top())
            x_end_orig, y_end_orig = inverse.map(visible_rect.right(), visible_rect.bottom())
            x_min_mm, x_max_mm = x_start_orig * mm_per_pixel, x_end_orig * mm_per_pixel
            y_min_mm, y_max_mm = y_start_orig * mm_per_pixel, y_end_orig * mm_per_pixel

            # X 방향 눈금
            # Major는 긴 눈금, Minor는 짧은 눈금
            tick_mm = math.ceil((x_min_mm - eps) / minor_x) * minor_x
            while tick_mm <= x_max_mm + eps:
                screen_x, _ = transform.map(tick_mm / mm_per_pixel, 0.0)
                is_major = abs(tick_mm / major_x - round(tick_mm / major_x)) < eps
                tick_len = 16 if is_major else 6
                painter.setPen(QPen(ruler_color, 1))
                painter.drawLine(int(screen_x), int(visible_rect.top()),
                                 int(screen_x), int(visible_rect.top() + tick_len))
                
                # Major 눈금의 경우에는 눈금 숫자 표시
                if is_major:
                    label = f"{tick_mm:g}"
                    text_width = painter.fontMetrics().horizontalAdvance(label)
                    painter.setPen(label_color)
                    painter.drawText(int(screen_x - text_width / 2), int(visible_rect.top() + 30), label)
                tick_mm += minor_x

            painter.setPen(label_color)
            painter.drawText(int(visible_rect.right() - 24),
                             int(visible_rect.top() + 30), "mm")

            # Y방향 눈금
            tick_mm = math.ceil((y_min_mm - eps) / minor_y) * minor_y
            while tick_mm <= y_max_mm + eps:
                _, screen_y = transform.map(0.0, tick_mm / mm_per_pixel)
                is_major = abs(tick_mm / major_y - round(tick_mm / major_y)) < eps
                tick_len = 16 if is_major else 6
                painter.setPen(QPen(ruler_color, 1))
                painter.drawLine(int(visible_rect.left()), int(screen_y),
                                 int(visible_rect.left() + tick_len), int(screen_y))
                if is_major:
                    label = f"{tick_mm:g}"
                    painter.setPen(label_color)
                    painter.drawText(int(visible_rect.left() + 20), int(screen_y + 4), label)
                tick_mm += minor_y
        finally:
            painter.restore()

    def draw_mouse_distance_guides(self, painter: QPainter, mm_per_pixel: float) -> None:
        """마우스 위치에 십자선, 좌우 거리 가이드와 절대 mm 좌표를 그립니다."""
        pos = self._pointer_view_pos
        if pos is None or not self.viewport().rect().contains(pos):
            return
        transform = self.viewportTransform()
        image_rect = transform.mapRect(self._image_item.boundingRect())
        inverse, invertible = transform.inverted()
        if not invertible or not image_rect.contains(QPointF(pos)):
            return

        # 이미지 기준 절대 좌표를 사용하여 확대 및 축소에 영향받지 않도록 함
        mouse_orig_x, mouse_orig_y = inverse.map(float(pos.x()), float(pos.y()))
        center_x, center_y = transform.map(mouse_orig_x, mouse_orig_y)

        painter.save()
        try:
            painter.setWorldTransform(inverse, True)
            painter.setClipRect(image_rect, Qt.ClipOperation.IntersectClip)

            crosshair_pen = QPen(QColor(224, 224, 224, 150), 1, Qt.PenStyle.DashLine)
            
            # 마우스 위치 기준 가로세로 가이드라인
            painter.setPen(crosshair_pen)
            painter.drawLine(int(center_x), int(image_rect.top()), int(center_x), int(image_rect.bottom()))
            painter.drawLine(int(image_rect.left()), int(center_y), int(image_rect.right()), int(center_y))

            # 마우스 기준 좌우로 15, 17, 20, 25mm 표시 선
            guide_pen = QPen(QColor(224, 224, 224, 235), 2, Qt.PenStyle.SolidLine)
            # 현재 마우스 X, Y위치 폰트
            label_font = QFont("Arial")
            label_font.setPointSize(10)
            label_font.setBold(True)
            painter.setFont(label_font)

            # 표시선 높이
            segment_half_height = 20
            segment_top = max(image_rect.top(), center_y - segment_half_height)
            segment_bottom = min(image_rect.bottom(), center_y + segment_half_height)

            metrics = painter.fontMetrics()
            text_height = metrics.height()
            previous_x = None
            label_offset_y = 0
            visible = image_rect.intersected(QRectF(self.viewport().rect()))
            labels_top, labels_bottom = segment_top, segment_bottom
            for offset_mm in (15.0, 17.0, 20.0, 25.0):
                offset_orig_px = offset_mm / mm_per_pixel
                # 실제로 표시선을 그리기 위해 라벨 기준 좌표로 변환
                left_x, _ = transform.map(mouse_orig_x - offset_orig_px, mouse_orig_y)
                right_x, _ = transform.map(mouse_orig_x + offset_orig_px, mouse_orig_y)

                painter.setPen(guide_pen)
                for guide_x in (left_x, right_x):
                    if image_rect.left() < guide_x < image_rect.right():
                        painter.drawLine(int(guide_x), int(segment_top), int(guide_x), int(segment_bottom))

                # 각 표시선 위에 눈금 표시
                label_text = f"{int(offset_mm)}"
                text_width = metrics.horizontalAdvance(label_text)
                rect_width = text_width + 8
                rect_height = text_height + 4
                # 이전 숫자의 높이를 유지하고, 가로 간격이 부족할 때만 한 줄 더 띄움
                if previous_x is not None and right_x - previous_x < rect_width:
                    label_offset_y += rect_height + 2
                previous_x = right_x
                label_y = segment_top - 5 - label_offset_y
                if label_y - text_height < visible.top():
                    label_y = segment_bottom + text_height + 5 + label_offset_y
                rect_y = int(label_y - text_height + 2)
                for guide_x in (left_x, right_x):
                    if not image_rect.left() < guide_x < image_rect.right():
                        continue
                    if visible.left() - rect_width / 2 < guide_x < visible.right() + rect_width / 2:
                        labels_top = min(labels_top, rect_y)
                        labels_bottom = max(labels_bottom, rect_y + rect_height)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(255, 255, 255, 230))
                    painter.drawRoundedRect(int(guide_x - rect_width / 2), rect_y, rect_width, rect_height, 3, 3)
                    painter.setPen(QColor(0, 0, 0))
                    painter.drawText(int(guide_x - text_width / 2), int(label_y), label_text)

            # 현재 마우스 위치에 마우스의 이미지 기준 절대 좌표를 mm 단위로 표기함
            # 이미지 오른쪽 끝이나 아래에 닿으면 반대 방향으로 표기
            position_text = (f"X {mouse_orig_x * mm_per_pixel:.1f} mm   Y {mouse_orig_y * mm_per_pixel:.1f} mm")
            badge_width = metrics.horizontalAdvance(position_text) + 14
            badge_height = metrics.height() + 8
            badge_x = center_x + 12
            if badge_x + badge_width > visible.right():
                badge_x = center_x - badge_width - 12
            badge_x = max(visible.left(), min(badge_x, visible.right() - badge_width))
            badge_y = labels_bottom + 6
            if badge_y + badge_height > visible.bottom():
                badge_y = labels_top - badge_height - 6
            if badge_y < visible.top():
                badge_y = center_y - badge_height / 2
            badge_y = max(visible.top(), min(badge_y, visible.bottom() - badge_height))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(32, 32, 32, 210))
            painter.drawRoundedRect(int(badge_x), int(badge_y), badge_width, badge_height, 4, 4)
            painter.setPen(QColor(235, 235, 235))
            painter.drawText(int(badge_x + 7), int(badge_y + metrics.ascent() + 4), position_text)
        finally:
            painter.restore()

    # ---------------------------------------------------------------------------
    # 화면 맞춤과 확대·축소
    # ---------------------------------------------------------------------------
    def set_interaction_settings(self, inside: int, outside: int, zoom_factor: float, interpolate: bool) -> None:
        """화면 픽셀 기준 선택 경계와 확대 배율·이미지 보간 방식을 갱신합니다."""
        self._label_select_margin = inside
        self._label_select_margin_outside = outside
        self._zoom_factor = zoom_factor
        self._image_item.setTransformationMode(Qt.SmoothTransformation if interpolate else Qt.FastTransformation)

    def set_view_margin(self, pixels: int) -> None:
        """이미지 주변에 여백을 주어 이미지 끝부분 선택을 용이하게 합니다."""
        if self._view_margin != pixels:
            self._view_margin = pixels
            self.fit_region(self.fit_rect)

    def fit_region(self, rect: QRectF) -> None:
        """rect영역에 현재 화면을 확대 및 축소하여 맞춥니다. 이미지 전체 영역을 입력하면 원래 zoom으로 돌아갑니다."""
        bounds = self._image_item.boundingRect()
        rect = rect.intersected(bounds)
        if rect.isEmpty():
            return
        self.fit_rect = rect
        scale = min(
            max(1, self.viewport().width() - 2 * self._view_margin) / rect.width(),
            max(1, self.viewport().height() - 2 * self._view_margin) / rect.height(),
        )
        self.resetTransform()
        self.scale(scale, scale)
        margin = self._view_margin / self.transform().m11()
        self._scene.setSceneRect(self._image_item.boundingRect().adjusted(-margin, -margin, margin, margin))
        self.centerOn(rect.center())
        self.zoom_changed.emit(self.transform().m11())

    def zoom_in(self) -> None:
        """확대 시 zoom_factor만큼 확대합니다."""
        if self.isEnabled():
            self.zoom_by(self._zoom_factor)

    def zoom_out(self) -> None:
        """축소 시 zoom_factor만큼 축소합니다."""
        if self.isEnabled():
            self.zoom_by(1 / self._zoom_factor)

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        """
        지정한 factor만큼 확대 및 축소합니다. factor가 1보다 크면 확대, 1보다 작으면 축소합니다.
        anchor는 확대 및 축소 기준점입니다. 지정하지 않을 시 화면 중심 기준으로 확대 및 축소합니다.
        """
        if (self.is_overview and self.review_mode != "anomaly") or self._image_item.pixmap().isNull():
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
        # 이미지가 화면 구석에 있어도 anchor기준으로 확대할 수 있게 여백을 둡니다.
        rounding = 2 / target
        self._scene.setSceneRect(self.sceneRect().united(
            visible.adjusted(-rounding, -rounding, rounding, rounding),
        ))
        self.centerOn(visible.center())
        self.zoom_changed.emit(self.transform().m11())

    def resizeEvent(self, event) -> None:
        """UI에 현재 ZOOM 수치를 전송합니다."""
        super().resizeEvent(event)
        if self.is_overview:
            self.fit_region(self._image_item.boundingRect())

    def wheelEvent(self, event):
        """Ctrl+휠 입력으로 마우스 위치를 중심으로 확대·축소합니다. 다른 휠 입력은 상위 위젯에 넘깁니다."""
        if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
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

    # ---------------------------------------------------------------------------
    # 마우스·키보드 입력
    # ---------------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """누른 버튼과 위치에 따라 화면 이동, 박스 생성·선택·이동 또는 크기 조절을 시작합니다."""
        # is_overview이면 검수 캔버스입니다.
        if self.is_overview:
            # 그리드 검수 시 그리드 클릭 이벤트
            if self.review_mode == "grid" and event.button() == Qt.MouseButton.LeftButton:
                self.grid_selected.emit(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        # 마우스 이벤트 발생 불가 상태
        if (self.state not in (InteractionState.IDLE, InteractionState.LABEL_SELECTED)
            or self._image_item.pixmap().isNull()
        ):
            event.ignore()
            return

        button = event.button()
        pos = event.position().toPoint()
        scene_pos = self.mapToScene(pos)
        match button:
            case Qt.MouseButton.MiddleButton:
                # 휠 클릭 드래그
                self.state = InteractionState.PANNING

            case Qt.MouseButton.LeftButton if (handle := self._resize_handle_at(pos)) is not None:
                # 라벨 박스 리사이즈 핸들 클릭
                label_id, _ = handle
                if label_id not in self._selected_label_ids:
                    self.select_label(label_id)
                self._resize_handle = handle
                self._resize_origin = self._label_items[label_id][1].rect()
                self.state = InteractionState.EDITING_LABEL

            case Qt.MouseButton.LeftButton if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                # 컨트롤 클릭 (다중선택)
                self.select_label(self._label_id_at(scene_pos), toggle=True)
                event.accept()
                return

            case Qt.MouseButton.LeftButton if (label_id := self._label_id_at(scene_pos)) is not None:
                # 라벨 박스 클릭
                self._pressed_label_id = label_id
                if label_id not in self._selected_label_ids:
                    self.select_label(label_id)
                self._move_origins = {
                    selected_id: self._label_items[selected_id][1].rect()
                    for selected_id in self._selected_label_ids
                }
                self.state = InteractionState.EDITING_LABEL

            case Qt.MouseButton.LeftButton:
                # 배경 클릭
                self.select_label(None)
                if self._current_class_id is None:
                    event.accept()
                    return
                self.state = InteractionState.DRAWING_LABEL
                self._drawing_area.setRect(QRectF(scene_pos, scene_pos))
                self._drawing_area.show()

            case _:
                super().mousePressEvent(event)
                return

        self._active_button = button
        self._last_pos = pos
        self._start_scene_pos = scene_pos
        self._update_cursor(pos)
        event.accept()

    def leaveEvent(self, event: QEvent) -> None:
        """마우스 포인터가 위젯 밖으로 나갔을 때 mm 눈금을 표시하지 않습니다."""
        self._pointer_view_pos = None
        if self.mm_ruler_enabled:
            self.viewport().update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """드래그 중이면 화면이나 박스를 갱신하고, 드래그 중이 아니면 포인터 위치와 커서 모양을 갱신합니다."""
        self._pointer_view_pos = event.position().toPoint()
        if self.mm_ruler_enabled:
            self.viewport().update()
        if self._active_button is None:
            super().mouseMoveEvent(event)
            self._update_cursor(event.position().toPoint())
        else:
            self._update_drag(event)
            event.accept()
        self.pointer_moved.emit(self.mapToScene(self._pointer_view_pos))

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
        pos = event.position().toPoint()
        notification = None
        match self.state:
            case InteractionState.DRAWING_LABEL:
                bbox = self._drawing_area.rect()
                self._drawing_area.hide()
                class_id = self._current_class_id
                if class_id is not None and min(bbox.width(), bbox.height()) >= self._min_box_size:
                    item = self._create_label_item(class_id, bbox)
                    self._label_items[self._next_id] = (class_id, item)
                    self._next_id += 1
                    notification = self.label_add_requested

            case InteractionState.EDITING_LABEL if self._resize_handle is not None:
                label_id, _ = self._resize_handle
                if self._label_items[label_id][1].rect() != self._resize_origin:
                    notification = self.label_updated

            case InteractionState.EDITING_LABEL:
                if (pos == self._last_pos and self._pressed_label_id is not None
                        and len(self._selected_label_ids) > 1):
                    self.select_label(self._pressed_label_id)
                if any(self._label_items[i][1].rect() != origin for i, origin in self._move_origins.items()):
                    notification = self.label_updated

        self._reset_drag_state()
        self._update_cursor(pos)
        event.accept()
        if notification is not None:
            notification.emit(self.get_labels())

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

    def keyPressEvent(self, event):
        """화면 단축키는 상위 창에서 해석합니다."""
        event.ignore()

    def changeEvent(self, event) -> None:
        """작업 실행 등으로 캔버스가 비활성화되면 완료되지 않은 드래그를 취소합니다."""
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._box_menu.close()
            self._reset_drag_state(cancel=True)
        super().changeEvent(event)
