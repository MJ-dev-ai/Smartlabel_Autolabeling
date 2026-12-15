from __future__ import annotations

import argparse
import json
import math
import struct
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

SOURCE_TO_OUTPUT_CATEGORY = {
    "0": 0,
    "1": 0,
    "2": 1,
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    default_dataset_root = repo_root / "dataset"

    parser = argparse.ArgumentParser(
        description="Build COCO annotation JSON files from YOLO label files."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=default_dataset_root,
        help="Dataset root containing images/, labels/, and annotations/.",
    )
    parser.add_argument(
        "--category-name",
        default="defect",
        help="COCO category name for output category id 0 (source classes 0 and 1).",
    )
    parser.add_argument(
        "--category-name-1",
        default="class2",
        help="COCO category name for output category id 1 (source class 2).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when a label file is missing or a label line is invalid.",
    )
    parser.add_argument(
        "--class-map", type=int, nargs="+", default=[0, 0, 1],
        help="Output category per source class; use 0 1 for existing binary labels.",
    )
    parser.add_argument(
        "--splits", nargs="+", choices=["train", "val", "test"],
        default=["train", "val"], help="Dataset splits to convert.",
    )
    args = parser.parse_args()
    if any(value not in (0, 1) for value in args.class_map):
        parser.error("--class-map values must be 0 or 1")
    if len(set(args.splits)) != len(args.splits):
        parser.error("--splits must not contain duplicates")
    return args


def image_size(path: Path) -> tuple[int, int]:
    """Read common image dimensions without requiring Pillow."""
    with path.open("rb") as f:
        header = f.read(32)

        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            width, height = struct.unpack(">II", header[16:24])
            return int(width), int(height)

        if header[:6] in (b"GIF87a", b"GIF89a"):
            width, height = struct.unpack("<HH", header[6:10])
            return int(width), int(height)

        if header.startswith(b"BM"):
            width, height = struct.unpack("<ii", header[18:26])
            return abs(int(width)), abs(int(height))

        if header.startswith(b"\xff\xd8"):
            f.seek(2)
            while True:
                marker_start = f.read(1)
                if not marker_start:
                    break
                if marker_start != b"\xff":
                    continue
                marker = f.read(1)
                while marker == b"\xff":
                    marker = f.read(1)
                if marker in (b"\xd8", b"\xd9"):
                    continue
                size_bytes = f.read(2)
                if len(size_bytes) != 2:
                    break
                segment_size = struct.unpack(">H", size_bytes)[0]
                if marker in {
                    b"\xc0",
                    b"\xc1",
                    b"\xc2",
                    b"\xc3",
                    b"\xc5",
                    b"\xc6",
                    b"\xc7",
                    b"\xc9",
                    b"\xca",
                    b"\xcb",
                    b"\xcd",
                    b"\xce",
                    b"\xcf",
                }:
                    data = f.read(5)
                    if len(data) != 5:
                        break
                    height, width = struct.unpack(">HH", data[1:5])
                    return int(width), int(height)
                f.seek(segment_size - 2, 1)

    try:
        from PIL import Image

        with Image.open(path) as img:
            width, height = img.size
            return int(width), int(height)
    except Exception as exc:
        raise ValueError(f"Cannot read image size: {path}") from exc


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(image_dir).as_posix().lower(),
    )


def normalize_class_id(value: str) -> str:
    try:
        class_float = float(value)
    except ValueError:
        return value
    if class_float.is_integer():
        return str(int(class_float))
    return value


def yolo_to_coco_bbox(
    x_center: float,
    y_center: float,
    box_width: float,
    box_height: float,
    image_width: int,
    image_height: int,
) -> list[float] | None:
    x_min = (x_center - box_width / 2.0) * image_width
    y_min = (y_center - box_height / 2.0) * image_height
    x_max = (x_center + box_width / 2.0) * image_width
    y_max = (y_center + box_height / 2.0) * image_height

    x_min = max(0.0, min(float(image_width), x_min))
    y_min = max(0.0, min(float(image_height), y_min))
    x_max = max(0.0, min(float(image_width), x_max))
    y_max = max(0.0, min(float(image_height), y_max))

    width = x_max - x_min
    height = y_max - y_min
    if width <= 0.0 or height <= 0.0:
        return None

    return [round(x_min, 6), round(y_min, 6), round(width, 6), round(height, 6)]


def parse_label_file(
    label_path: Path,
    image_width: int,
    image_height: int,
    split_summary: dict[str, Any],
    strict: bool,
    category_map: dict[str, int] | None = None,
) -> list[tuple[str, list[float]]]:
    """Read YOLO boxes, validate values, and clip them to the image bounds."""
    category_map = SOURCE_TO_OUTPUT_CATEGORY if category_map is None else category_map
    boxes: list[tuple[str, list[float]]] = []

    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 5:
            split_summary["invalid_label_lines"] += 1
            split_summary["invalid_label_examples"].append(
                f"{label_path.name}:{line_number}: expected 5 columns"
            )
            if strict:
                raise ValueError(f"Invalid label line: {label_path}:{line_number}")
            continue

        source_class_id = normalize_class_id(parts[0])
        if source_class_id not in category_map:
            split_summary["invalid_label_lines"] += 1
            split_summary["invalid_label_examples"].append(
                f"{label_path.name}:{line_number}: unsupported class id "
                f"{source_class_id}"
            )
            if strict:
                raise ValueError(
                    f"Unsupported class id {source_class_id!r}: "
                    f"{label_path}:{line_number}"
                )
            continue

        try:
            x_center, y_center, box_width, box_height = map(float, parts[1:5])
            if not all(math.isfinite(v) for v in (x_center, y_center, box_width, box_height)):
                raise ValueError("Nonfinite bbox")
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1
                    and 0 < box_width <= 1 and 0 < box_height <= 1):
                raise ValueError("Invalid normalized bbox")
        except ValueError:
            split_summary["invalid_label_lines"] += 1
            split_summary["invalid_label_examples"].append(
                f"{label_path.name}:{line_number}: non-numeric bbox"
            )
            if strict:
                raise ValueError(f"Invalid numeric bbox: {label_path}:{line_number}")
            continue

        bbox = yolo_to_coco_bbox(
            x_center,
            y_center,
            box_width,
            box_height,
            image_width,
            image_height,
        )
        if bbox is None:
            split_summary["invalid_boxes"] += 1
            split_summary["invalid_box_examples"].append(f"{label_path.name}:{line_number}")
            if strict:
                raise ValueError(f"Invalid bbox after clipping: {label_path}:{line_number}")
            continue

        boxes.append((source_class_id, bbox))

    return boxes


def make_coco(
    split: str,
    dataset_root: Path,
    category_name: str,
    category_name_1: str,
    strict: bool,
    category_map: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one COCO split in memory; source images and labels remain unchanged."""
    category_map = SOURCE_TO_OUTPUT_CATEGORY if category_map is None else category_map
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    annotation_path = dataset_root / "annotations" / f"instances_{split}.json"

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_paths = list_images(image_dir)
    image_stems = {path.relative_to(image_dir).with_suffix("").as_posix() for path in image_paths}
    label_paths = sorted(label_dir.rglob("*.txt"), key=lambda path: path.relative_to(label_dir).as_posix().lower())
    label_stems = {path.relative_to(label_dir).with_suffix("").as_posix() for path in label_paths}

    split_summary: dict[str, Any] = {
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "annotation_file": str(annotation_path),
        "images": 0,
        "labels_found": 0,
        "labels_missing": 0,
        "extra_label_files": 0,
        "boxes": 0,
        "class_counts": {},
        "source_label_class_counts": {},
        "output_category_counts": {},
        "image_extensions": {},
        "empty_label_files": 0,
        "invalid_label_lines": 0,
        "invalid_boxes": 0,
        "missing_label_examples": [],
        "extra_label_examples": [],
        "invalid_label_examples": [],
        "invalid_box_examples": [],
    }

    source_class_counts: Counter[str] = Counter()
    output_category_counts: Counter[str] = Counter()
    image_extension_counts: Counter[str] = Counter()

    annotation_id = 1
    for image_id, image_path in enumerate(image_paths, start=1):
        rel_image = image_path.relative_to(image_dir)
        rel_stem = rel_image.with_suffix("")
        label_path = label_dir / rel_image.with_suffix(".txt")
        image_width, image_height = image_size(image_path)

        images.append(
            {
                "id": image_id,
                "file_name": rel_image.as_posix(),
                "width": image_width,
                "height": image_height,
            }
        )
        image_extension_counts[image_path.suffix.lower()] += 1

        if not label_path.exists():
            split_summary["labels_missing"] += 1
            split_summary["missing_label_examples"].append(rel_stem.as_posix())
            if strict:
                raise FileNotFoundError(f"Missing label for image: {image_path}")
            continue

        split_summary["labels_found"] += 1
        parsed_boxes = parse_label_file(
            label_path,
            image_width,
            image_height,
            split_summary,
            strict,
            category_map,
        )
        if not parsed_boxes:
            split_summary["empty_label_files"] += 1

        for source_class_id, bbox in parsed_boxes:
            output_category_id = category_map[source_class_id]
            area = round(bbox[2] * bbox[3], 6)
            annotations.append(
                {
                    "category_id": output_category_id,
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                    "id": annotation_id,
                    "image_id": image_id,
                }
            )
            annotation_id += 1
            source_class_counts[source_class_id] += 1
            output_category_counts[str(output_category_id)] += 1

    extra_labels = sorted(label_stems - image_stems)
    split_summary["extra_label_files"] = len(extra_labels)
    split_summary["extra_label_examples"] = extra_labels[:20]
    if extra_labels and strict:
        raise FileNotFoundError(f"Found labels without matching images in {label_dir}")

    split_summary["images"] = len(images)
    split_summary["boxes"] = len(annotations)
    split_summary["source_label_class_counts"] = dict(sorted(source_class_counts.items()))
    split_summary["output_category_counts"] = dict(sorted(output_category_counts.items()))
    split_summary["class_counts"] = split_summary["output_category_counts"]
    split_summary["image_extensions"] = dict(sorted(image_extension_counts.items()))

    for key in (
        "missing_label_examples",
        "invalid_label_examples",
        "invalid_box_examples",
    ):
        split_summary[key] = split_summary[key][:20]

    coco = {
        "info": {
            "description": f"COCO annotations converted from YOLO labels for split '{split}'",
            "version": "1.0",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 0, "name": category_name},
            {"id": 1, "name": category_name_1},
        ],
    }

    return coco, split_summary


def combine_counts(summaries: dict[str, dict[str, Any]], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for summary in summaries.values():
        counts.update(summary.get(key, {}))
    return dict(sorted(counts.items()))


def build_summary(
    dataset_root: Path,
    summaries: dict[str, dict[str, Any]],
    category_name: str,
    category_name_1: str,
    category_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Summarize actual output paths and the explicit source category mapping."""
    category_map = SOURCE_TO_OUTPUT_CATEGORY if category_map is None else category_map
    overall_images = sum(summary["images"] for summary in summaries.values())
    overall_labels_found = sum(summary["labels_found"] for summary in summaries.values())
    overall_boxes = sum(summary["boxes"] for summary in summaries.values())

    return {
        "description": "COCO annotation build summary generated from YOLO label folders.",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "outputs": {
            **{f"{split}_annotations": summary["annotation_file"]
               for split, summary in summaries.items()},
            "build_summary": str(dataset_root / "build_summary.json"),
        },
        "category_mapping": {
            "source_to_output": category_map,
            "output_categories": {
                "0": category_name,
                "1": category_name_1,
            },
            "note": (
                "Source YOLO class IDs are mapped according to source_to_output."
            ),
        },
        "splits": summaries,
        "overall": {
            "images": overall_images,
            "labels": overall_labels_found,
            "boxes": overall_boxes,
            "class_counts": combine_counts(summaries, "class_counts"),
            "source_label_class_counts": combine_counts(summaries, "source_label_class_counts"),
            "output_category_counts": combine_counts(summaries, "output_category_counts"),
            "labels_missing": sum(summary["labels_missing"] for summary in summaries.values()),
            "extra_label_files": sum(summary["extra_label_files"] for summary in summaries.values()),
            "empty_label_files": sum(summary["empty_label_files"] for summary in summaries.values()),
            "invalid_label_lines": sum(summary["invalid_label_lines"] for summary in summaries.values()),
            "invalid_boxes": sum(summary["invalid_boxes"] for summary in summaries.values()),
        },
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    category_map = {str(i): value for i, value in enumerate(args.class_map)}

    split_outputs: dict[str, dict[str, Any]] = {}
    split_summaries: dict[str, dict[str, Any]] = {}

    for split in args.splits:
        coco, summary = make_coco(
            split,
            dataset_root,
            args.category_name,
            args.category_name_1,
            args.strict,
            category_map,
        )
        output_path = dataset_root / "annotations" / f"instances_{split}.json"
        split_outputs[split] = coco
        split_summaries[split] = summary

    summary = build_summary(
        dataset_root,
        split_summaries,
        args.category_name,
        args.category_name_1,
        category_map,
    )
    # Validate every split before publishing annotation files.
    for split, coco in split_outputs.items():
        write_json(dataset_root / "annotations" / f"instances_{split}.json", coco)
    write_json(dataset_root / "build_summary.json", summary)

    print("Generated COCO annotations:")
    for split in args.splits:
        coco = split_outputs[split]
        print(
            f"  {split}: {len(coco['images'])} images, "
            f"{len(coco['annotations'])} boxes -> "
            f"{dataset_root / 'annotations' / f'instances_{split}.json'}"
        )
    print(f"  summary -> {dataset_root / 'build_summary.json'}")


if __name__ == "__main__":
    main()
