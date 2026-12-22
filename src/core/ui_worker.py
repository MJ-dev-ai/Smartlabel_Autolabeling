"""폴더 검색과 YOLO 파일 읽기는 GUI 스레드 밖에서 처리합니다."""

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from config.config import IMAGE_EXTENSIONS, IMAGE_SCAN_DEPTH
from src.core.label_io import load_labels


class FolderWorker(QThread):
    progress = Signal(int)

    def __init__(
        self,
        image_dir: Path,
        label_dir: Path,
        images=None,
        label_format: str = "YOLO (TXT)",
        class_names: list[str] | None = None,
    ):
        """검색할 이미지·라벨 폴더와 읽기 결과를 보관할 작업 스레드를 초기화합니다."""
        super().__init__()
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = images
        self.label_format = label_format
        self.class_names = class_names or []
        self.paths = {}
        self.labels = {}
        self.track_ids = {}
        self.error = ""

    def run(self):
        """이미지 목록을 검색하고 대응하는 YOLO TXT를 읽어 images·paths·labels에 보관하며 진행률을 알립니다."""
        try:
            if not self.image_dir.is_dir():
                raise ValueError(f"이미지 폴더를 찾을 수 없습니다. {self.image_dir}")
            single_file_format = any(
                name in self.label_format.casefold()
                for name in ("coco", "mot")
            )
            if single_file_format:
                label_source_available = self.label_dir.is_file()
            elif not self.label_dir.is_dir():
                raise ValueError(f"라벨 폴더를 찾을 수 없습니다. {self.label_dir}")
            else:
                label_source_available = True
            if self.images is None:
                self.images = sorted(
                    path for depth in range(IMAGE_SCAN_DEPTH + 1)
                    for path in self.image_dir.glob('*/' * depth + '*')
                    if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
                )
            if self.isInterruptionRequested():
                return
            if label_source_available:
                self.labels, self.paths, track_ids = load_labels(
                    self.images,
                    self.label_dir,
                    self.label_format,
                    image_root=self.image_dir,
                    class_names=self.class_names,
                )
                self.track_ids = track_ids or {}
            self.progress.emit(100)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
