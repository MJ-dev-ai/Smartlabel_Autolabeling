from dataclasses import dataclass, field
from pathlib import Path
from random import Random

from PIL import Image

from src.core.label_io import Label
from src.core.dataset import LabelingDataset


@dataclass
class ImageRecord:
    image_path: Path
    image_size: tuple[int, int]
    labels: list[Label] = field(default_factory=list)
    is_normal: bool = False


@dataclass
class DatasetVersion:
    train_indices: list[int] = field(default_factory=list)
    val_indices: list[int] = field(default_factory=list)


class DatasetBank:
    def __init__(self, image_paths: list[Path], labels: dict[Path, list[Label]]):
        self.current_version = 0
        self._train: set[int] = set()
        self._val: set[int] = set()
        self.records: list[ImageRecord] = []
        self.versions: dict[int, DatasetVersion] = {self.current_version: DatasetVersion()}

        for idx, image_path in enumerate(image_paths):
            with Image.open(image_path) as image:
                image_size = image.size

            image_labels = labels.get(image_path, [])
            is_normal = image_path in labels and not image_labels

            self.records.append(
                ImageRecord(
                    image_path=image_path,
                    image_size=image_size,
                    labels=image_labels.copy(),
                    is_normal=is_normal,
                )
            )
            if image_labels:
                self.versions[0].train_indices.append(idx)

    def create_version(
        self,
        labels: dict[Path, list[Label]],
        *,
        validation_ratio: float = 0.2,
        seed: int = 42,
    ) -> int:
        """GUI의 전체 확정 라벨로 records를 갱신하고 새 버전 번호를 반환합니다.

        경로가 없으면 미라벨, 빈 목록이면 정상 이미지입니다.
        버전에는 학습·검증 인덱스만 남기고 라벨은 최신 값만 보관합니다.
        """
        if not 0 <= validation_ratio < 1:
            raise ValueError("검증 비율은 0 이상 1 미만이어야 합니다.")

        eligible = []
        for idx, record in enumerate(self.records):
            path = record.image_path
            record.labels = labels[path].copy() if path in labels else []
            record.is_normal = path in labels and not record.labels
            if record.labels or record.is_normal:
                eligible.append(idx)

        # V0는 참조 이미지 목록입니다. V1 이후에는 잠시 제외된 이미지도 소속을 유지합니다.
        assigned = self._train | self._val
        candidates = [i for i in eligible if i not in assigned]
        target = round(len(eligible) * validation_ratio)
        if validation_ratio and len(eligible) > 1:
            target = max(1, min(target, len(eligible) - 1))

        rng = Random(seed)
        rng.shuffle(candidates)
        if not self.current_version:
            references = set(self.versions[0].train_indices)
            candidates.sort(key=references.__contains__)

        # 결함 박스가 있는 이미지가 모두 검증용으로 배정되는 것을 방지합니다.
        if not any(self.records[i].labels for i in eligible if i in self._train):
            for i in reversed(candidates):
                if self.records[i].labels:
                    candidates.remove(i)
                    self._train.add(i)
                    break

        needed = max(0, target - len(self._val.intersection(eligible)))
        self._val.update(candidates[:needed])
        self._train.update(candidates[needed:])

        self.current_version += 1
        self.versions[self.current_version] = DatasetVersion(
            train_indices=[i for i in eligible if i in self._train],
            val_indices=[i for i in eligible if i in self._val],
        )
        return self.current_version

    def build_dataset(self, split: str = "train", transforms = None):
        version = self.versions[self.current_version]
        if not split in ("train", "val"):
            raise ValueError("{split}: 지원하지 않는 split입니다.")
        elif split == "train":
            indices = version.train_indices
        else:
            indices = version.val_indices

        image_paths = []
        labels = {}

        for idx in indices:
            record = self.records[idx]
            image_paths.append(record.image_path)
            labels[record.image_path] = record.labels

        return LabelingDataset(image_paths, labels, transforms)