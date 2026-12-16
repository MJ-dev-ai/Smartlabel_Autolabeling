"""가중치 다운로드 없이 버전 전환을 시험하는 합성 금속 이미지 전용 검출기."""
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from faster_coco_eval import COCOeval_faster
from PIL import Image

from src.core.dataset_bank import LabelingDataset
from src.core.label_io import save_labels


class SampleDetector:
    """어두운 연결 영역을 찾고 박스 안의 결함 면적 비율로 긁힘과 찍힘을 구분합니다."""

    def __init__(self):
        self.config = SimpleNamespace(runtime=SimpleNamespace(output_dir=None))
        self.centers = np.array([.06, .66])

    @classmethod
    def from_checkpoint(cls, path):
        model = cls()
        model.centers = torch.load(path, map_location="cpu", weights_only=True)["centers"].numpy()
        return model

    def predict(self, images, confidence=.5, **kwargs):
        mask = (np.asarray(images.convert("L")) < 96).astype(np.uint8)
        _, _, components, _ = cv2.connectedComponentsWithStats(mask)
        boxes, classes, scores = [], [], []
        for x, y, w, h, area in components[1:]:
            if area < 60:
                continue
            distances = abs(self.centers - area / max(w, h) ** 2)
            cls = int(distances.argmin())
            score = float(1 - distances[cls])
            if score >= confidence:
                boxes.append([x, y, x+w, y+h])
                classes.append(cls)
                scores.append(score)
        return [dict(boxes=torch.tensor(boxes).reshape(-1, 4), labels=torch.tensor(classes),
                     scores=torch.tensor(scores))]

    def start_training_round(self, dataset_version: int, train_dataset: LabelingDataset,
                             val_dataset: LabelingDataset, *, output_dir=None):
        self.version = dataset_version
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config.runtime.output_dir = output_dir

    def fit(self, progress):
        output = self.config.runtime.output_dir
        folder = output / "labels"
        folder.mkdir(parents=True)
        values = [[], []]
        for dataset in (self.train_dataset, self.val_dataset):
            for path, labels in dataset.labels.items():
                save_labels(path, folder / path.with_suffix(".txt").name, labels)
                if dataset is self.val_dataset:
                    continue
                with Image.open(path) as image:
                    mask = np.asarray(image.convert("L")) < 96
                for _, cls, bbox in labels:
                    x, y, w, h = map(round, bbox)
                    values[cls].append(mask[y:y+h, x:x+w].sum() / max(w, h) ** 2)
        for cls, ratios in enumerate(values):
            if ratios:
                self.centers[cls] = np.mean(ratios)

        self.best_score = self.val()["coco_eval_bbox"][0]
        torch.save({"centers": torch.from_numpy(self.centers)}, output / f"best_v{self.version}.pth")
        progress(1, 1)

    def val(self):
        detections = []
        for idx, path in enumerate(self.val_dataset.image_paths):
            with Image.open(path) as image:
                result = self.predict(image)[0]
            for box, cls, score in zip(result["boxes"], result["labels"], result["scores"]):
                x, y, right, bottom = box.tolist()
                detections.append(dict(image_id=idx, category_id=int(cls), score=float(score),
                                       bbox=[x, y, right-x, bottom-y]))
        if not detections:
            return {"coco_eval_bbox": [0.]}
        gt = self.val_dataset.build_coco(2)
        evaluator = COCOeval_faster(gt, gt.loadRes(detections), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        return {"coco_eval_bbox": evaluator.stats}
