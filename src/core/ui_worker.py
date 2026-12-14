"""폴더 검색과 YOLO 파일 읽기는 GUI 스레드 밖에서 처리합니다."""

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from config.config import IMAGE_EXTENSIONS
from src.core.dataset import load_labels


class FolderWorker(QThread):
    progress = Signal(int)

    def __init__(self, image_dir: Path, label_dir: Path, images=None):
        super().__init__()
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = images
        self.paths = {}
        self.labels = {}
        self.versions = {}
        self.error = ""

    def run(self):
        try:
            if not self.label_dir.is_dir():
                raise ValueError(f"라벨 폴더를 찾을 수 없습니다. {self.label_dir}")
            if self.images is None:
                self.images = sorted(
                    path for path in self.image_dir.iterdir()
                    if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
                )
            previous = -1
            for i, img in enumerate(self.images, 1):
                if self.isInterruptionRequested():
                    return
                path = self.label_dir / img.with_suffix(".txt").name
                if path.is_file():
                    self.paths[img] = path
                    self.versions[img] = path.stat().st_mtime_ns
                    self.labels[img] = load_labels(img, path)
                percent = i * 100 // len(self.images)
                if percent != previous:
                    self.progress.emit(percent)
                    previous = percent
        except (OSError, ValueError) as exc:
            self.error = str(exc)
