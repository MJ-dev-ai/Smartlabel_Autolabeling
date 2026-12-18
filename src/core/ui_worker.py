"""폴더 검색과 YOLO 파일 읽기는 GUI 스레드 밖에서 처리합니다."""

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from config.config import IMAGE_EXTENSIONS, IMAGE_SCAN_DEPTH
from src.core.label_io import load_labels


class FolderWorker(QThread):
    progress = Signal(int)

    def __init__(self, image_dir: Path, label_dir: Path, images=None):
        """검색할 이미지·라벨 폴더와 읽기 결과를 보관할 작업 스레드를 초기화합니다."""
        super().__init__()
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = images
        self.paths = {}
        self.labels = {}
        self.error = ""

    def run(self):
        """이미지 목록을 검색하고 대응하는 YOLO TXT를 읽어 images·paths·labels에 보관하며 진행률을 알립니다."""
        try:
            if not self.image_dir.is_dir():
                raise ValueError(f"이미지 폴더를 찾을 수 없습니다. {self.image_dir}")
            if not self.label_dir.is_dir():
                raise ValueError(f"라벨 폴더를 찾을 수 없습니다. {self.label_dir}")
            if self.images is None:
                self.images = sorted(
                    path for depth in range(IMAGE_SCAN_DEPTH + 1)
                    for path in self.image_dir.glob('*/' * depth + '*')
                    if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
                )
            previous = -1
            for i, img in enumerate(self.images, 1):
                if self.isInterruptionRequested():
                    return
                path = self.label_dir / img.relative_to(self.image_dir).with_suffix(".txt")
                if path.is_file():
                    self.paths[img] = path
                    self.labels[img] = load_labels(img, path)
                percent = i * 100 // len(self.images)
                if percent != previous:
                    self.progress.emit(percent)
                    previous = percent
        except (OSError, ValueError) as exc:
            self.error = str(exc)
