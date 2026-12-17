"""원본 이미지 픽셀 좌표와 YOLO 검출 라벨 간 변환."""

import csv
from math import isfinite
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtGui import QImageReader


Label = tuple[int, int, tuple[float, float, float, float]]


def create_review_csv(path: Path, image_root: Path, image_paths: list[Path]) -> None:
    """전체 이미지의 빈 검수 기록을 원자적으로 생성합니다."""
    fields = ["image_path", "box_id", "class_id", "confidence", "state",
              "original_x", "original_y", "original_w", "original_h",
              "final_x", "final_y", "final_w", "final_h"]
    temporary = path.with_suffix('.csv.tmp')
    try:
        with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({'image_path': image.resolve().relative_to(image_root).as_posix()}
                             for image in image_paths)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_review_csv(path: Path, updates: dict[str, list[dict]]) -> None:
    """해당 이미지의 행만 교체합니다. 전체 CSV는 메모리에 적재하지 않습니다."""
    temporary = path.with_suffix('.csv.tmp')
    try:
        with path.open(encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(row for row in reader if row['image_path'] not in updates)
                for rows in updates.values():
                    writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def normalize_label(label: Label, width: int, height: int) -> Label:
    """픽셀 XYWH를 검증하고 정규화 좌표 1e-6 이내의 경계 오차만 보정합니다."""
    label_id, class_id, (x, y, w, h) = label
    if (type(class_id) is not int or not 0 <= class_id <= 2147483647
            or not all(map(isfinite, (x, y, w, h))) or w <= 0 or h <= 0
            or x < -width * 1e-6 or y < -height * 1e-6
            or x + w > width * 1.000001 or y + h > height * 1.000001):
        raise ValueError("라벨의 클래스와 박스 좌표를 확인하세요.")
    left, top = max(0., x), max(0., y)
    right, bottom = min(float(width), x + w), min(float(height), y + h)
    if right <= left or bottom <= top:
        raise ValueError("박스는 이미지 안에 유효한 면적이 있어야 합니다.")
    return label_id, class_id, (left, top, right - left, bottom - top)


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
                bbox = (left * width, top * height, w * width, h * height)
                label = normalize_label((len(labels), cls, bbox), width, height)
            except ValueError as exc:
                raise ValueError(f"{label_path.name} {number}행의 YOLO 라벨을 확인하세요.") from exc
            labels.append(label)
    return labels


def save_labels(image_path: Path, label_path: Path, labels: list[Label]) -> None:
    width, height = image_size(image_path)
    lines = []
    for label in labels:
        _, cls, (x, y, w, h) = normalize_label(label, width, height)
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
