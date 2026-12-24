"""원본 이미지 픽셀 좌표와 YOLO 검출 라벨 간 변환."""

import csv
import json
import shutil
import xml.etree.ElementTree as ET
from math import isfinite
from pathlib import Path
from datetime import datetime

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtGui import QImageReader


Label = tuple[int, int, tuple[float, float, float, float]]

# ---------------------------------------------------------------------------
# 라벨 읽기
# ---------------------------------------------------------------------------
def load_labels(
    image_paths: list[Path],
    label_source: Path,
    label_format: str = "YOLO (TXT)",
    image_root: Path | None = None,
    class_names: list[str] | None = None,
) -> tuple[
    dict[Path, list[Label]],
    dict[Path, Path],
    dict[Path, dict[int, int]] | None,
]:
    """전체 이미지 목록을 선택한 형식으로 일괄 로드해 공통 구조로 반환합니다."""
    class_names = class_names or []
    image_root = image_root or Path.cwd()
    normalized = label_format.casefold()
    if "yolo" in normalized:
        return _load_yolo_labels(image_paths, label_source, image_root)
    if "pascal" in normalized or "voc" in normalized:
        return _load_pascal_voc_labels(image_paths, label_source, image_root, class_names)
    if "coco" in normalized:
        return _load_coco_labels(image_paths, label_source, image_root, class_names)
    if "mot" in normalized:
        return _load_mot_labels(image_paths, label_source)
    raise ValueError(f"지원하지 않는 라벨 형식입니다: {label_format}")

def _load_yolo_labels(
    image_paths: list[Path],
    label_source: Path,
    image_root: Path,
) -> tuple[dict[Path, list[Label]], dict[Path, Path], None]:
    """이미지 목록 전체의 YOLO TXT를 읽어 공통 구조로 반환합니다."""
    result, paths = {}, {}
    for image_path in image_paths:
        label_path = label_source / image_path.resolve().relative_to(image_root.resolve()).with_suffix(".txt")
        if not label_path.is_file():
            continue
        reader = QImageReader(str(image_path))
        size = reader.size()
        if size.isEmpty():
            size = reader.read().size()
            if size.isEmpty():
                raise ValueError(f"이미지 크기를 읽을 수 없습니다. {image_path.name}")
        width, height = size.width(), size.height()
        labels = []
        with label_path.open(encoding="utf-8-sig") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    values = line.split()
                    if len(values) == 5:
                        cls, cx, cy, w, h = values
                    elif len(values) in (6, 7):
                        _, cls, cx, cy, w, h = values[:6]
                    else:
                        raise ValueError("열 개수가 올바르지 않습니다.")
                    cls = int(cls)
                    cx, cy, w, h = map(float, (cx, cy, w, h))
                    left = max(0.0, (cx - w / 2) * width)
                    top = max(0.0, (cy - h / 2) * height)
                    right = min(float(width), (cx + w / 2) * width)
                    bottom = min(float(height), (cy + h / 2) * height)
                    if right <= left or bottom <= top:
                        continue
                    label = (len(labels), cls, (left, top, right - left, bottom - top))
                except ValueError as exc:
                    raise ValueError(f"{label_path.name} {number}행의 YOLO 라벨을 확인하세요.") from exc
                labels.append(label)
        result[image_path] = labels
        paths[image_path] = label_path
    return result, paths, None

def _load_pascal_voc_labels(
    image_paths: list[Path],
    label_source: Path,
    image_root: Path,
    class_names: list[str],
) -> tuple[dict[Path, list[Label]], dict[Path, Path], None]:
    """이미지 목록 전체의 Pascal VOC XML을 읽어 공통 구조로 반환합니다."""
    result, paths = {}, {}
    for image_path in image_paths:
        label_path = label_source / image_path.resolve().relative_to(image_root.resolve()).with_suffix(".xml")
        if not label_path.is_file():
            continue
        width, height, _ = image_size(image_path)
        labels = []
        for obj in ET.parse(label_path).getroot().findall("object"):
            name = (obj.findtext("name") or "").strip()
            try:
                class_id = class_names.index(name)
            except ValueError:
                class_id = int(name)
            bbox = obj.find("bndbox")
            if bbox is None:
                continue
            x = float(bbox.findtext("xmin", "0"))
            y = float(bbox.findtext("ymin", "0"))
            right = float(bbox.findtext("xmax", "0"))
            bottom = float(bbox.findtext("ymax", "0"))
            label = validate_label((len(labels), class_id, (x, y, right - x, bottom - y)), width, height)
            labels.append(label)
        result[image_path] = labels
        paths[image_path] = label_path
    return result, paths, None


def _load_coco_labels(
    image_paths: list[Path],
    label_source: Path,
    image_root: Path,
    class_names: list[str],
) -> tuple[dict[Path, list[Label]], dict[Path, Path], None]:
    """COCO JSON 전체를 한 번 읽어 이미지별 공통 구조로 분배합니다."""
    data = json.loads(label_source.read_text(encoding="utf-8"))
    image_by_name = {item.get("file_name", ""): item for item in data.get("images", [])}
    categories = {item["id"]: item.get("name", "") for item in data.get("categories", [])}
    result, paths = {}, {}
    for image_path in image_paths:
        relative_name = image_path.resolve().relative_to(image_root.resolve()).as_posix()
        image_info = image_by_name.get(relative_name) or image_by_name.get(image_path.name)
        if image_info is None:
            continue
        width, height, _ = image_size(image_path)
        labels = []
        for annotation in data.get("annotations", []):
            if annotation.get("image_id") != image_info.get("id"):
                continue
            x, y, box_width, box_height = map(float, annotation["bbox"][:4])
            category_id = int(annotation.get("category_id", 1))
            name = categories.get(category_id, "")
            class_id = class_names.index(name) if name in class_names else category_id - 1
            label = validate_label((len(labels), class_id, (x, y, box_width, box_height)), width, height)
            labels.append(label)
        result[image_path] = labels
        paths[image_path] = label_source
    return result, paths, None


def _load_mot_labels(
    image_paths: list[Path],
    label_source: Path,
) -> tuple[dict[Path, list[Label]], dict[Path, Path], dict[Path, dict[int, int]]]:
    """MOT TXT 전체를 한 번 읽어 프레임별 공통 구조로 분배합니다."""
    frame_rows: dict[int, list[tuple[int, float, float, float, float]]] = {}
    with label_source.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            values = line.strip().split(",")
            if len(values) >= 6:
                frame = int(values[0])
                frame_rows.setdefault(frame, []).append((int(values[1]), *map(float, values[2:6])))

    result, paths, track_ids = {}, {}, {}
    for frame_number, image_path in enumerate(image_paths, start=1):
        rows = frame_rows.get(frame_number, [])
        if not rows:
            continue
        width, height, _ = image_size(image_path)
        labels, image_track_ids = [], {}
        for track_id, x, y, box_width, box_height in rows:
            label = validate_label((len(labels), 0, (x, y, box_width, box_height)), width, height)
            labels.append(label)
            image_track_ids[label[0]] = track_id
        result[image_path] = labels
        paths[image_path] = label_source
        track_ids[image_path] = image_track_ids
    return result, paths, track_ids


# ---------------------------------------------------------------------------
# 라벨 검증과 이미지 크기
# ---------------------------------------------------------------------------
def validate_label(label: Label, width: int, height: int) -> Label:
    """클래스 ID와 픽셀 XYWH를 검증하고 허용 오차 이내의 경계를 이미지에 맞춥니다."""
    label_id, class_id, (x, y, w, h) = label
    tol_x = width * 1e-6
    tol_y = height * 1e-6
    if (type(class_id) is not int or not 0 <= class_id <= 2147483647
            or not all(map(isfinite, (x, y, w, h))) or w <= 0 or h <= 0
            or x < -tol_x or y < -tol_y
            or x + w > width + tol_x or y + h > height + tol_y):
        raise ValueError("라벨의 클래스와 박스 좌표를 확인하세요.")
    left, top = max(0., x), max(0., y)
    right, bottom = min(float(width), x + w), min(float(height), y + h)
    if right <= left or bottom <= top:
        raise ValueError("박스는 이미지 안에 유효한 면적이 있어야 합니다.")
    return label_id, class_id, (left, top, right - left, bottom - top)


def image_size(path: Path) -> tuple[int, int, int]:
    """이미지의 픽셀 너비·높이·채널 수를 읽어 반환합니다."""
    image = QImageReader(str(path)).read()
    if image.isNull():
        raise ValueError(f"이미지 크기를 읽을 수 없습니다. {path.name}")
    depth = 1 if image.isGrayscale() else 3
    return image.width(), image.height(), depth


# ---------------------------------------------------------------------------
# 라벨 저장과 내보내기
# ---------------------------------------------------------------------------
def save_labels(image_path: Path, label_path: Path, labels: list[Label]) -> None:
    """픽셀 XYWH 라벨을 검증해 YOLO TXT로 저장합니다. 빈 목록이면 빈 TXT를 저장합니다."""
    width, height, _ = image_size(image_path)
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


def export_yolo(
    export_folder: Path | str,
    image_root: Path,
    image_paths: list[Path],
    labels: dict[Path, list[Label]],
) -> None:
    """이미지별 라벨을 YOLO TXT 형식으로 내보냅니다."""
    export_folder = Path(export_folder)
    image_root = Path(image_root).resolve()

    for image_path in image_paths:
        image_path = Path(image_path)
        width, height, _ = image_size(image_path)
        output_file = (
            export_folder
            / image_path.resolve().relative_to(image_root).with_suffix(".txt")
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)

        rows = []
        for _, class_id, (x, y, box_width, box_height) in labels.get(image_path, []):
            cx = (x + box_width / 2) / width
            cy = (y + box_height / 2) / height
            w = box_width / width
            h = box_height / height
            rows.append(f"{class_id} {cx:.10f} {cy:.10f} {w:.10f} {h:.10f}")

        output_file.write_text(
            "\n".join(rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )


def export_pascal_voc(
    export_folder: Path | str,
    image_root: Path,
    image_paths: list[Path],
    labels: dict[Path, list[Label]],
    class_names: list[str],
) -> None:
    """이미지별 라벨을 Pascal VOC XML 형식으로 내보냅니다."""
    export_folder = Path(export_folder)
    image_root = Path(image_root).resolve()

    for image_path in image_paths:
        image_path = Path(image_path)
        width, height, depth = image_size(image_path)
        output_file = export_folder / image_path.resolve().relative_to(image_root).with_suffix(".xml")
        output_file.parent.mkdir(parents=True, exist_ok=True)

        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = image_path.parent.name
        ET.SubElement(root, "filename").text = image_path.name
        ET.SubElement(root, "path").text = str(image_path)

        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "Unknown"

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = str(depth)
        ET.SubElement(root, "segmented").text = "0"

        for _, class_id, (x, y, box_width, box_height) in labels.get(image_path, []):
            obj = ET.SubElement(root, "object")
            class_name = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
            ET.SubElement(obj, "name").text = class_name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bbox, "xmin").text = str(round(x))
            ET.SubElement(bbox, "ymin").text = str(round(y))
            ET.SubElement(bbox, "xmax").text = str(round(x + box_width))
            ET.SubElement(bbox, "ymax").text = str(round(y + box_height))

        ET.indent(root, space="    ")
        ET.ElementTree(root).write(
            output_file,
            encoding="utf-8",
            xml_declaration=True,
        )


def export_coco_json(
    export_folder: str | Path,
    image_root: Path,
    image_paths: list[Path],
    labels: dict[Path, list[Label]],
    class_names: list[str],
    dataset_version: int,
) -> None:
    """전체 이미지와 라벨을 하나의 COCO annotations.json으로 내보냅니다."""
    export_folder = Path(export_folder)
    export_folder.mkdir(parents=True, exist_ok=True)
    image_root = Path(image_root).resolve()

    result = {
        "info": {
            "description": "SmartLabel COCO Dataset",
            "version": f"V{dataset_version}.0",
            "year": datetime.now().year,
            "contributor": "SmartLabel",
            "date_created": datetime.now().isoformat(),
        },
        "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": idx + 1, "name": name, "supercategory": "defect"}
            for idx, name in enumerate(class_names)
        ],
    }

    output_file = export_folder / "annotations.json"
    annotation_id = 1
    for image_idx, image_path in enumerate(image_paths):
        image_path = Path(image_path)
        width, height, _ = image_size(image_path)
        relative_path = image_path.resolve().relative_to(image_root).as_posix()
        result["images"].append({
            "id": image_idx + 1,
            "file_name": relative_path,
            "width": width,
            "height": height,
            "license": 1,
            "flickr_url": "",
            "coco_url": "",
            "date_captured": datetime.now().isoformat(),
        })

        for _, class_id, (x, y, w, h) in labels.get(image_path, []):
            result["annotations"].append({
                "id": annotation_id,
                "image_id": image_idx + 1,
                "category_id": class_id + 1,
                "bbox": [float(x), float(y), float(w), float(h)],
                "area": float(w * h),
                "segmentation": [[
                    float(x), float(y),
                    float(x + w), float(y),
                    float(x + w), float(y + h),
                    float(x), float(y + h),
                ]],
                "iscrowd": 0,
            })

            annotation_id += 1

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def export_mot(
    export_folder: str | Path,
    image_paths: list[Path],
    labels: dict[Path, list[Label]],
    track_ids: dict[Path, dict[int, int]],
) -> None:
    """이미지별 라벨을 MOT Challenge det.txt 형식으로 내보냅니다.

    입력 파일에 저장된 track_id를 우선 사용하고, 없는 라벨에는 전역으로
    사용되지 않은 새 ID를 발급해 track_ids에 누적합니다.
    """
    export_folder = Path(export_folder)
    export_folder.mkdir(parents=True, exist_ok=True)
    output_file = export_folder / "det.txt"

    used_ids = {
        track_id
        for image_track_ids in track_ids.values()
        for track_id in image_track_ids.values()
    }
    next_track_id = max(used_ids, default=-1) + 1
    rows = []

    for frame_number, image_path in enumerate(image_paths, start=1):
        image_path = Path(image_path)
        width, height, _ = image_size(image_path)
        image_track_ids = track_ids.setdefault(image_path, {})

        for label_id, _, (x, y, box_width, box_height) in labels.get(image_path, []):
            track_id = image_track_ids.get(label_id)
            if track_id is None:
                while next_track_id in used_ids:
                    next_track_id += 1
                track_id = next_track_id
                image_track_ids[label_id] = track_id
                used_ids.add(track_id)
                next_track_id += 1

            rows.append(
                f"{frame_number},{track_id},{x:.2f},{y:.2f},"
                f"{box_width:.2f},{box_height:.2f},1.0,-1,-1,-1"
            )

    output_file.write_text(
        "\n".join(rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 검수 결과 CSV
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 이상데이터 이미지·라벨 이동
# ---------------------------------------------------------------------------
def move_image_files(
    image: Path, destination: Path, label_source: Path, label_destination: Path,
) -> None:
    """이미지와 개별 TXT·XML·ROI 파일을 함께 이동합니다. 기존 파일은 덮어쓰지 않습니다."""
    pairs = [(image, destination)]
    for ending in (".txt", ".xml", "_meta.json"):
        source = label_source.parent / (label_source.stem + ending)
        target = label_destination.parent / (label_destination.stem + ending)
        if target.exists():
            raise FileExistsError(f"대상 파일이 이미 있습니다. {target}")
        if source.is_file():
            pairs.append((source, target))

    moved = []
    try:
        for source, target in pairs:
            target.parent.mkdir(parents=True, exist_ok=True)
            # 같은 이름의 파일이 생겼다면 원본을 옮기기 전에 중단합니다.
            with target.open("xb"):
                pass
            try:
                shutil.move(str(source), str(target))
            except OSError:
                target.unlink(missing_ok=True)
                raise
            moved.append((source, target))
    except OSError:
        for source, target in reversed(moved):
            shutil.move(str(target), str(source))
        raise
