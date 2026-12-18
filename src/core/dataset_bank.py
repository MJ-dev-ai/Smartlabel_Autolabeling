import json
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from faster_coco_eval import COCO
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

from src.core.label_io import Label, validate_label


class LabelingDataset(Dataset):
    def __init__(
        self, image_paths: list[Path], labels: dict[Path, list[Label]], transforms=None,
    ):
        """픽셀 라벨을 검증·복사하고 이미지 크기와 데이터 내용의 해시를 저장합니다."""
        super().__init__()
        self.image_paths = image_paths.copy()
        self.labels = {}
        self.image_sizes = {}
        for path in self.image_paths:
            with Image.open(path) as image:
                width, height = image.size
            self.image_sizes[path] = (width, height)
            self.labels[path] = [validate_label(label, width, height)
                                 for label in labels.get(path, [])]
        self.transforms = transforms
        self._epoch = 0
        self.signature = self.fingerprint()

    def fingerprint(self) -> str:
        """이미지 파일 내용·경로·라벨을 해시해 데이터셋 변경을 비교할 식별값을 반환합니다."""
        # 파일 내용까지 확인하여 같은 버전 번호의 다른 Bank로 재개하지 못하게 합니다.
        digest = sha256()
        for path in self.image_paths:
            digest.update(json.dumps(
                [str(path.resolve()), self.labels.get(path, [])], ensure_ascii=False,
            ).encode('utf-8'))
            file_digest = sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    file_digest.update(chunk)
            digest.update(file_digest.digest())
        return digest.hexdigest()

    def __len__(self):
        """데이터셋에 포함된 이미지 수를 반환합니다."""
        return len(self.image_paths)

    def __getitem__(self, index):
        """지정한 이미지와 정답 박스에 학습·검증 변환을 적용해 반환합니다."""
        image, target = self.load_item(index)
        if self.transforms is not None:
            image, target, _ = self.transforms(image, target, self)
        return image, target

    def load_item(self, index: int):
        """지정한 이미지를 PIL RGB로 읽고 픽셀 XYXY 박스·클래스·이미지 크기를 담은 정답 딕셔너리와 함께 반환합니다."""
        path = self.image_paths[index]
        with Image.open(path) as source:
            image = source.convert('RGB')
        width, height = image.size
        labels = self.labels.get(path, [])
        boxes, classes, areas = [], [], []
        for _, class_id, bbox in labels:
            x, y, w, h = bbox
            boxes.append((x, y, x + w, y + h))
            classes.append(class_id)
            areas.append(w * h)
        target = dict(
            image_id=torch.tensor([index]), idx=torch.tensor([index]),
            boxes=tv_tensors.BoundingBoxes(
                torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                format='XYXY', canvas_size=(height, width),
            ),
            labels=torch.tensor(classes, dtype=torch.int64),
            area=torch.tensor(areas, dtype=torch.float32),
            iscrowd=torch.zeros(len(labels), dtype=torch.int64),
            orig_size=torch.tensor([width, height]),
        )
        return image, target

    def build_coco(self, num_classes: int) -> COCO:
        """데이터셋의 이미지 정보와 정답 라벨을 COCO 평가 객체로 만들어 반환합니다."""
        images, annotations = [], []
        for index, path in enumerate(self.image_paths):
            width, height = self.image_sizes[path]
            images.append(dict(id=index, file_name=str(path), width=width, height=height))
            for _, class_id, bbox in self.labels.get(path, []):
                annotations.append(dict(
                    id=len(annotations) + 1, image_id=index, category_id=class_id,
                    bbox=list(bbox), area=bbox[2] * bbox[3], iscrowd=0,
                ))
        coco = COCO()
        coco.dataset = dict(images=images, annotations=annotations,
                            categories=[dict(id=i, name=str(i)) for i in range(num_classes)])
        coco.createIndex()
        return coco

    def set_epoch(self, epoch: int):
        """데이터 변환에서 참조할 현재 학습 epoch를 저장합니다."""
        self._epoch = epoch

    @property
    def epoch(self):
        """데이터 변환에서 사용하는 현재 학습 epoch를 반환합니다."""
        return self._epoch


@dataclass
class ImageRecord:
    image_path: Path
    labels: list[Label] = field(default_factory=list)
    is_normal: bool = False


@dataclass
class DatasetVersion:
    train_indices: list[int] = field(default_factory=list)
    val_indices: list[int] = field(default_factory=list)


class DatasetBank:
    def __init__(self, image_paths: list[Path], labels: dict[Path, list[Label]]):
        """이미지별 라벨 레코드와 초기 V0 분할을 만듭니다. 빈 라벨이 전달된 이미지는 정상으로 등록합니다."""
        self.current_version = 0
        self._train: set[int] = set()
        self._val: set[int] = set()
        self.records: list[ImageRecord] = []
        self.versions: dict[int, DatasetVersion] = {self.current_version: DatasetVersion()}

        for idx, image_path in enumerate(image_paths):
            image_labels = labels.get(image_path, [])
            is_normal = image_path in labels and not image_labels

            self.records.append(
                ImageRecord(
                    image_path=image_path,
                    labels=image_labels.copy(),
                    is_normal=is_normal,
                )
            )
            if image_labels or is_normal:
                self.versions[0].train_indices.append(idx)

    def restore_split(self, version: int, train: list[str], val: list[str]) -> None:
        """이전 실행의 분할을 파일 경로로 복원하고 현재 라벨을 사용합니다."""
        if self.current_version or type(version) is not int or version < 0:
            raise ValueError("초기 Bank에 복원할 데이터 버전을 확인하세요.")
        by_path = {record.image_path.resolve(): i for i, record in enumerate(self.records)}
        train_indices = {by_path[p] for path in train if (p := Path(path)) in by_path}
        val_indices = {by_path[p] for path in val if (p := Path(path)) in by_path}
        if train_indices & val_indices:
            raise ValueError("학습과 검증 이미지가 중복됩니다.")
        self._train, self._val = train_indices, val_indices
        self.current_version = version
        self.versions[version] = DatasetVersion(sorted(self._train), sorted(self._val))

    def split_paths(self) -> dict[str, list[str]]:
        """현재 학습·검증 분할의 이미지 경로를 문자열 목록으로 반환합니다."""
        return {
            "train": [str(self.records[i].image_path.resolve()) for i in sorted(self._train)],
            "val": [str(self.records[i].image_path.resolve()) for i in sorted(self._val)],
        }

    def create_version(
        self,
        labels: dict[Path, list[Label]],
        *,
        validation_ratio: float = 0.2,
        seed: int = 42,
        advance: bool = True,
    ) -> int:
        """누적 확정 라벨과 분할을 갱신합니다. 검수 승인분을 추가할 때 새 버전을 만듭니다.

        경로가 없으면 미라벨, 빈 목록이면 정상 이미지입니다.
        버전에는 학습·검증 인덱스만 남기고 라벨은 최신 값만 보관합니다.
        """
        if not 0 <= validation_ratio < 1:
            raise ValueError("검증 비율은 0 이상 1 미만이어야 합니다.")

        # 새로운 이미지를 검증한 뒤 등록하여 기존 분할 인덱스를 유지합니다.
        known = {record.image_path for record in self.records}
        additions = []
        for path in labels.keys() - known:
            additions.append(ImageRecord(path))
        self.records.extend(sorted(additions, key=lambda record: str(record.image_path)))

        eligible = []
        for idx, record in enumerate(self.records):
            path = record.image_path
            record.labels = labels[path].copy() if path in labels else []
            record.is_normal = path in labels and not record.labels
            if record.labels or record.is_normal:
                eligible.append(idx)

        # V0는 사용자가 라벨링한 초기 이미지 목록입니다. V1 이후에는 잠시 제외된 이미지도 소속을 유지합니다.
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

        if advance:
            self.current_version += 1
        self.versions[self.current_version] = DatasetVersion(
            train_indices=[i for i in eligible if i in self._train],
            val_indices=[i for i in eligible if i in self._val],
        )
        return self.current_version

    def build_dataset(
        self, split: str = "train", transforms=None, *, version: int | None = None,
    ) -> LabelingDataset:
        """지정 버전의 분할과 최신 라벨로 독립 Dataset 스냅샷을 생성합니다."""
        version_id = self.current_version if version is None else version
        if version_id not in self.versions:
            raise ValueError(f"데이터 버전이 없습니다: {version_id}")
        version = self.versions[version_id]
        if not split in ("train", "val"):
            raise ValueError(f"{split}: 지원하지 않는 split입니다.")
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
