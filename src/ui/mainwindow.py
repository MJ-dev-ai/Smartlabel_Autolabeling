"""라벨링 앱의 위젯과 동작을 연결하는 메인 창."""

from datetime import datetime
from pathlib import Path

import yaml
from collections import Counter
from PySide6.QtWidgets import QFileDialog, QWidget
from PySide6.QtGui import QImageReader, QStandardItem

from config import config
from src.ui.main_ui import MainUI

class MainWindow(MainUI):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.image_paths: list[Path] = []
        self.label_paths: dict[Path, Path] = {}
        self.labels: dict[Path, list[tuple[int, int, tuple[float, float, float, float]]]] = {}
        self.current_image_index = -1
        self.modified_images: set[Path] = set()

        self.connect_ui()

    def connect_ui(self) -> None:
        self.class_cmb.currentIndexChanged.connect(self.image_canvas.set_current_class)
        self.model_cmb.currentIndexChanged.connect(lambda _: self.model_path_le.setText(self.model_cmb.currentData() or ""))
        self.open_project_btn.clicked.connect(self.on_open_project_btn)
        self.open_image_folder_btn.clicked.connect(self.on_open_image_folder_btn)
        self.open_label_folder_btn.clicked.connect(self.on_open_label_folder_btn)
        self.prev_image_btn.clicked.connect(lambda: self.show_image(self.current_image_index - 1))
        self.next_image_btn.clicked.connect(lambda: self.show_image(self.current_image_index + 1))
        # self.image_canvas.label_add_requested.connect(self._mark_modified)
        # self.image_canvas.label_delete_requested.connect(self._mark_modified)
        # self.image_canvas.label_updated.connect(self._mark_modified)
        # self.image_canvas.label_class_changed.connect(self._mark_modified)

    def log(self, level: str, msg: str, timestamp: str | None = None) -> None:
        if level.lower() in ("warning", "error"):
            self.work_state_lbl.setText(level.upper())
        elif self.work_state_lbl.text() in ("WARNING", "ERROR"):
            self.work_state_lbl.setText("IDLE")
        timestamp = timestamp or datetime.now().strftime("%H:%M:%S")
        self.log_message_lbl.setText(f"{timestamp} [{level}] {msg}")

    def show_image(self, idx: int):
        idx = max(0, min(len(self.image_paths) - 1, idx))
        image_path = self.image_paths[idx]
        self.image_canvas.display_image(image_path, self.labels.get(image_path, []))
        self.current_image_index = idx
        self.image_position_lbl.setText(f"{idx + 1} / {len(self.image_paths)}")

    def load_labels(self, image_path: Path, label_path: Path):
        size = QImageReader(str(image_path)).size()
        if not size.isValid():
            raise ValueError(f"이미지 크기를 읽을 수 없습니다. {image_path.name}")
        img_w, img_h = size.width(), size.height()
        labels = []

        with label_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip(): continue

                cls, cx, cy, w, h = line.split()
                cx, cy, w, h = map(float, (cx, cy, w, h))
                bbox = ((cx - w / 2) * img_w, (cy - h / 2) * img_h, w * img_w, h * img_h)
                labels.append((len(labels), int(cls), bbox))
        return labels

    def update_file_explorer(self):
            self.files_model.setRowCount(0)
            num_classes = self.class_cmb.count()
            totals = Counter()
    
            for img in self.image_paths:
                labels = self.labels.get(img, [])
                counts = Counter(cls for _, cls, _ in labels)
                totals.update(counts)
    
                row = [QStandardItem(img.name), QStandardItem(str(len(labels)))]
    
                for cls in range(num_classes):
                    row.append(QStandardItem(str(counts[cls])))
    
                self.files_model.appendRow(row)
            total_labels = totals.total()
            total_row = [QStandardItem("합계"), QStandardItem(str(total_labels))]
            for cls in range(num_classes):
                total_row.append(QStandardItem(str(totals[cls])))
    
            for item in total_row:
                item.setSelectable(False)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.files_model.appendRow(total_row)
    
            count = len(self.image_paths)
            self.file_totals_lbl.setText(f"표시 {count} / {count}장    전체 라벨 {total_labels}개")

    def on_open_project_btn(self) -> None:
        project_yml, _ = QFileDialog.getOpenFileName(
            self, "프로젝트 열기", str(config.PROJECTS), "YAML Files (*.yml *.yaml)"
        )
        if not project_yml:
            return

        with open(project_yml, "r", encoding="utf-8-sig") as f:
            project = yaml.safe_load(f) or {}

        project_name = project.get("project", "")
        num_classes = project.get("num_classes", 0)
        classes = project.get("classes", {})
        if not project_name or num_classes <= 0 or not classes:
            return

        num_classes = min(num_classes, len(classes))
        class_names = list(classes.values())[:num_classes]

        self.model_path_le.clear()
        self.project_name_lbl.setText(project_name)
        self.class_cmb.clear()

        for class_id, name in enumerate(class_names):
            self.class_cmb.addItem(f"{class_id}: {name}")

        current_filter = self.file_filter_cmb.currentText()
        self.file_filter_cmb.clear()
        self.file_filter_cmb.addItems(["전체 이미지", "라벨 있음", "라벨 없음", *class_names])
        self.file_filter_cmb.setCurrentText(current_filter)
        self.files_model.setColumnCount(2 + num_classes)
        self.files_model.setHorizontalHeaderLabels(["이미지명", "합계", *class_names])
        if self.image_paths:
            self.update_file_explorer()
        self.image_canvas.set_classes(class_names)
        self.class_cmb.setCurrentIndex(0)
        self.class_info_lbl.setText(f"총 {num_classes}개 · {', '.join(class_names)}")

        # 모델 로드
        params = project.get("params", {})
        self.training_params = params.get("training", {})
        self.retraining_params = params.get("retraining", {})
        self.auto_labeling_params = params.get("auto_labeling", {})
        self.tiling_params = params.get("tiling", {})

        self.model_cmb.clear()
        for name, path in self.training_params.get("model", {}).items():
            self.model_cmb.addItem(name, path)

        confidence = self.auto_labeling_params.get("confidence", 0.0)
        iou = self.auto_labeling_params.get("iou", 0.0)
        self.confidence_dsb.setValue(max(0.0, min(1.0, confidence)))
        self.iou_dsb.setValue(max(0.0, min(1.0, iou)))
        self.log("INFO", "프로젝트 로드 완료")

    def on_open_image_folder_btn(self):
        image_dir = QFileDialog.getExistingDirectory(self, "이미지 폴더 선택", str(config.ROOT))
        if not image_dir: return
        images = sorted(
            img for img in Path(image_dir).iterdir()
            if img.is_file() and img.suffix.lower() in config.IMAGE_EXTENSIONS
        )
        if len(images) == 0:
            return
        self.image_paths = images

        # 라벨 파일을 같은 폴더에서 읽습니다.
        self.label_paths = {
            img: lbl for img in images
            if (lbl := img.with_suffix(".txt")).is_file()
        }

        self.labels = {
            img: self.load_labels(img, lbl)
            for img, lbl in self.label_paths.items()
        }

        self.image_path_le.setText(image_dir)
        self.label_path_le.setText(image_dir)
        self.show_image(0)
        self.update_file_explorer()

        self.log(level="INFO", msg=f"{len(images)} 개의 이미지 로드 완료")

    def on_open_label_folder_btn(self):
        if len(self.image_paths) == 0: return
        label_dir = QFileDialog.getExistingDirectory(self, "라벨 폴더 선택", str(config.ROOT))
        if not label_dir: return
        self.label_paths = {
            img: lbl for img in self.image_paths
            if (lbl := img.with_suffix(".txt")).is_file()
        }
        self.labels = {
            img: self.load_labels(img, lbl)
            for img, lbl in self.label_paths.items()
        }
        self.label_path_le.setText(label_dir)
        self.update_file_explorer()
        self.log(level="INFO", msg=f"{len(self.label_paths)} 개의 이미지 로드 완료")
