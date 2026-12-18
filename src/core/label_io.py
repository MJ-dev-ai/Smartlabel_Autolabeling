"""원본 이미지 픽셀 좌표와 YOLO 검출 라벨 간 변환."""

import csv
from math import isfinite
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtGui import QImageReader


Label = tuple[int, int, tuple[float, float, float, float]]


def create_review_csv(path: Path, image_root: Path, image_paths: list[Path]) -> None:
    """각 이미지의 상대경로와 빈 검수 결과 행을 가진 CSV 파일을 생성합니다."""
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
    """이미지별 검수 결과로 CSV의 기존 행을 교체하고, 처음 기록하는 이미지는 끝에 추가합니다.

    기존 이미지의 순서는 유지합니다. 파일을 한 행씩 읽어 임시 파일에 기록한 뒤
    교체하며, 전달받은 updates는 변경하지 않습니다."""
    temporary = path.with_suffix('.csv.tmp')
    remaining = updates.copy()
    try:
        with path.open(encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    image_path = row['image_path']
                    if image_path not in updates:
                        writer.writerow(row)
                    elif image_path in remaining:
                        writer.writerows(remaining.pop(image_path))
                for rows in remaining.values():
                    writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_label(label: Label, width: int, height: int) -> Label:
    """클래스 ID와 픽셀 XYWH를 검증하고 이미지 크기의 1e-6 이내인 경계 오차를 보정합니다."""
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
    """이미지 헤더에서 픽셀 너비와 높이를 읽어 반환합니다. 읽지 못하면 오류를 발생시킵니다."""
    size = QImageReader(str(path)).size()
    if size.isEmpty():
        raise ValueError(f"이미지 크기를 읽을 수 없습니다. {path.name}")
    return size.width(), size.height()


def load_labels(image_path: Path, label_path: Path) -> list[Label]:
    """YOLO TXT의 정규화 좌표를 픽셀 XYWH로 변환하고 검증한 라벨 목록을 반환합니다."""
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
                label = validate_label((len(labels), cls, bbox), width, height)
            except ValueError as exc:
                raise ValueError(f"{label_path.name} {number}행의 YOLO 라벨을 확인하세요.") from exc
            labels.append(label)
    return labels


def save_labels(image_path: Path, label_path: Path, labels: list[Label]) -> None:
    """픽셀 XYWH 라벨을 검증해 YOLO TXT로 저장합니다. 빈 목록이면 빈 TXT를 저장합니다."""
    width, height = image_size(image_path)
    lines = []
    for label in labels:
        _, cls, (x, y, w, h) = validate_label(label, width, height)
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
