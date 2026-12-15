from pathlib import Path
import random
import torch
from PIL import Image
from torch.utils.data import Dataset
from src.core.label_io import Label

class LabelingDataset(Dataset):
    def __init__(self, image_paths: list[Path], label_paths: dict[Path, list[Label]], transforms = None):
        super().__init__()
        self.image_paths = image_paths
        self.labels = label_paths
        self.seed = 42
        self.transforms = transforms

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image, target = self.load_item(index)
        image, target, _ = self.transforms(image, target, self)
        return image, target

    def load_item(self, index: int):
        """Mosaic 변환을 위한 __getitem__과 분리된 함수"""
        img_path = self.image_paths[index]
        image = Image.open(img_path).convert("RGB")
        height, width = image.shape[:2]
        _label = self.labels[image] if image in self.labels else []
        if _label == []:
            target = {
                "image_id": torch.Tensor([index]),
                "boxes": torch.Tensor([], dtype=torch.float32),
                "labels": torch.tensor([], dtype=torch.int64),
                "area": torch.tensor([], dtype=torch.float32),
                "orig_size": torch.tensor([width, height])
            }
        else:
            boxes = []
            area = []
            labels = []
            for lbl in _label:
                label_idx, class_id, bbox = lbl
                boxes.append(bbox)
                area.append(boxes[2] * boxes[3])
                labels.append(class_id)
            target = {
                "image_id": torch.Tensor([index]),
                "boxes": torch.Tensor(boxes, dtype=torch.float32),
                "labels": torch.Tensor(labels, dtype=torch.int64),
                "area": torch.Tensor(area, dtype=torch.float32),
                "orig_size": torch.Tensor([width, height])
            }
        return image, target

    def set_epoch(self, epoch: int):
        self._epoch = epoch

    @property
    def epoch(self):
        return self._epoch
