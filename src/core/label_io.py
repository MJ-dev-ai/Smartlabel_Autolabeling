"""원본 이미지 픽셀 좌표와 YOLO 검출 라벨 간 변환."""

from math import isfinite
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtGui import QImageReader


Label = tuple[int, int, tuple[float, float, float, float]]


def image_size(path: Path) -> tuple[int, int]:
    size = QImageReader(str(path)).size()
    if size.isEmpty():
        raise ValueError(f"이미지 크기를 읽을 수 없습니다. {path.name}")
    return size.width(), size.height()


def load_labels(image_path: Path, label_path: Path) -> list[Label]:
    width, height = image_size(image_path)
    labels = []
    with label_path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                cls, cx, cy, w, h = line.split()
                cls = int(cls)
                cx, cy, w, h = map(float, (cx, cy, w, h))
                left, top = cx - w / 2, cy - h / 2
                # 정규화 좌표의 반올림 오차만 허용합니다.
                if not (0 <= cls <= 2147483647 and w > 0 and h > 0
                        and -1e-6 <= left < left + w <= 1.000001
                        and -1e-6 <= top < top + h <= 1.000001):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{label_path.name} {number}행의 YOLO 라벨을 확인하세요.") from exc
            bbox = (left * width, top * height, w * width, h * height)
            labels.append((len(labels), cls, bbox))
    return labels


def save_labels(image_path: Path, label_path: Path, labels: list[Label]) -> None:
    width, height = image_size(image_path)
    lines = []
    for _, cls, (x, y, w, h) in labels:
        if not all(map(isfinite, (x, y, w, h))) or cls < 0 or w <= 0 or h <= 0:
            raise ValueError(f"{image_path.name}의 박스 좌표를 확인하세요.")
        if not (-1e-6 <= x / width and (x + w) / width <= 1.000001
                and -1e-6 <= y / height and (y + h) / height <= 1.000001):
            raise ValueError(f"{image_path.name}의 박스가 이미지 범위를 벗어납니다.")
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        lines.append(f"{cls} {cx:.10f} {cy:.10f} {w / width:.10f} {h / height:.10f}\n")

    # 마지막 박스까지 삭제한 이미지는 빈 TXT로 저장합니다.
    data = "".join(lines).encode("utf-8")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    file = QSaveFile(str(label_path))
    if not file.open(QIODevice.WriteOnly):
        raise OSError(file.errorString())
    if file.write(data) != len(data):
        file.cancelWriting()
        raise OSError(file.errorString())
    if not file.commit():
        raise OSError(file.errorString())
