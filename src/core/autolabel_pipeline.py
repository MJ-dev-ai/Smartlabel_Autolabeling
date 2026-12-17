"""
작성자: 장민규

Human-in-the-Loop 기반 오토라벨링 파이프라인입니다.

사용자가 직접 라벨링한 초기 데이터를 Visual Prompt로 활용하여 라벨 후보를 생성합니다.
이후 사용자 검수를 통해 확정된 라벨을 학습 데이터에 반영하고, 검출 모델의 학습과
오토라벨링을 반복하여 검출 성능을 점진적으로 개선합니다.

파이프라인 실행 순서:
    1. 초기 라벨 생성: 사용자 라벨을 참조하여 미라벨 이미지의 라벨 후보를 생성합니다.
    2. 사용자 검수: 생성된 라벨 후보를 승인, 반려 또는 수정합니다.
    3. 데이터셋 갱신: 검수 완료된 라벨을 반영하여 새로운 학습 데이터셋 버전을 생성합니다.
    4. 검출 모델 학습: 갱신된 데이터셋을 기반으로 모델을 학습하거나 재학습합니다.
    5. 오토라벨링: 학습된 검출 모델을 사용하여 미라벨 이미지의 라벨 후보를 생성합니다.

최초 실행 이후에는 2~5단계를 반복하며, 사용자가 승인한 라벨만 학습 데이터에 포함합니다.

사용 모델:
    - 초기 라벨 생성: PET-DINO (Visual Prompt)
    - 검출 모델 학습 및 오토라벨링: RT-DETRv4-S / M / L
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from math import ceil, isfinite
from pathlib import Path
from random import Random
from threading import Event

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PIL import Image
from torchvision.ops import batched_nms, clip_boxes_to_image

from config import config

from src.core.dataset_bank import DatasetBank, ImageRecord
from src.core.label_io import Label, create_review_csv, save_review_csv
from src.model.pet_dino.pet_dino import PETDINO
from src.model.rtdetr.build_config import RTDETRConfig
from src.model.rtdetr.rtdetr import RTDETRv4


@dataclass
class Prediction:
    image_idx: int
    class_id: int
    bbox: tuple[float, float, float, float]
    confidence: float | None
    state: str = "pending"


class AutolabelSequence(Enum):
    IDLE = auto()
    INITIALIZE = auto()
    READY = auto()
    PROMPT_GENERATE = auto()
    REVIEW = auto()
    TRAIN = auto()
    MODEL_GENERATE = auto()
    FINISH = auto()
    ERROR = auto()


S = AutolabelSequence
NEXT_STEPS = {
    S.IDLE: {S.INITIALIZE, S.READY},
    S.INITIALIZE: {S.READY},
    S.READY: {S.PROMPT_GENERATE, S.MODEL_GENERATE},
    S.PROMPT_GENERATE: {S.REVIEW},
    S.MODEL_GENERATE: {S.REVIEW},
    S.REVIEW: {S.TRAIN},
    S.TRAIN: {S.MODEL_GENERATE},
    S.ERROR: {S.INITIALIZE, S.READY},
    S.FINISH: set(),
}


class AutolabelPipeline(QObject):
    """App이 소유한 전용 스레드에서 한 단계씩 실행합니다."""

    step_started = Signal(AutolabelSequence)
    step_finished = Signal(AutolabelSequence, object)
    error_occurred = Signal(str)
    progress_changed = Signal(int, int)
    predictions_ready = Signal(int, object)
    review_completed = Signal(int, int)
    training_finished = Signal(object)
    dataset_updated = Signal(int, int)

    def __init__(self, actions: dict[AutolabelSequence, Callable[..., None]] | None = None) -> None:
        super().__init__()
        self._actions = dict(actions or {})
        self.prev_step = AutolabelSequence.IDLE
        self.available_steps = NEXT_STEPS[S.IDLE] | {S.FINISH}
        self.active_step: AutolabelSequence | None = None
        self.stop_requested = Event()
        self.random = Random(config.RANDOM_SEED)

        self.bank: DatasetBank | None = None
        self.pending_labels: dict[Path, list[Label]] = {}
        self.reviewed_images: set[Path] = set()
        self.pet_dino: PETDINO | None = None
        self.detector: RTDETRv4 | None = None
        self.best_version: int | None = None  # 현재 선택된 최고 모델 버전

    @property
    def running(self) -> bool:
        return self.active_step is not None

    def prepare_model(self, step: AutolabelSequence, options: dict):
        """작업 스레드에서 해당 단계에 필요한 모델만 로드합니다."""
        if step == S.PROMPT_GENERATE:
            return PETDINO(options["prompt_weights"], options["bert_path"])
        if step == S.MODEL_GENERATE:
            if self.detector is None:
                return RTDETRv4.from_checkpoint(options["weights"])
            self.detector.prepare_inference(options["weights"])
            return self.detector
        if step == S.TRAIN:
            cfg = RTDETRConfig.from_selection(**options["selection"])
            cfg.runtime.output_dir = options["output_dir"]
            cfg.runtime.seed = config.RANDOM_SEED
            cfg.train.loader.drop_last = False
            count = len(self.bank.versions[self.bank.current_version].train_indices)
            batch_size = min(cfg.train.loader.batch_size, count)
            batches = ceil(count / batch_size)
            previous_epochs = cfg.scheduler.total_epochs
            cfg.scheduler.total_epochs = min(config.TRAIN_MAX_EPOCHS, max(1, ceil(config.TRAIN_TARGET_STEPS / batches)))
            ratio = cfg.scheduler.total_epochs / previous_epochs
            cfg.scheduler.flat_epochs = int(cfg.scheduler.flat_epochs * ratio)
            cfg.scheduler.no_aug_epochs = int(cfg.scheduler.no_aug_epochs * ratio)
            if cfg.train.transforms.policy is not None:
                epochs = cfg.train.transforms.policy['epoch']
                cfg.train.transforms.policy['epoch'] = ([int(e * ratio) for e in epochs]
                                                         if isinstance(epochs, list) else int(epochs * ratio))
            if cfg.train.collate.stop_epoch is not None:
                cfg.train.collate.stop_epoch = int(cfg.train.collate.stop_epoch * ratio)
            cfg.train.collate.mixup_epochs = [int(e * ratio) for e in cfg.train.collate.mixup_epochs]
            match options["checkpoint"]:
                case "pretrained":
                    size = options["selection"]["model_size"]
                    weights = config.MODELS / f"RTv4-{size}-hgnet.pth"
                    if weights.is_file():
                        cfg.common.weights = weights
                case "scratch":
                    cfg.student.backbone["pretrained"] = False
                    cfg.common.weights = None
                case "custom":
                    cfg.common.weights = options["custom_weights"]
                case "previous":
                    if not options["weights"]:
                        raise ValueError("시작 가중치를 선택하세요.")
                    cfg.common.weights = options["weights"]
                    cfg.optimizer['lr'] *= config.RETRAIN_LR_RATIO
                    for group in cfg.common.optimizer_groups:
                        if 'lr' in group:
                            group['lr'] *= config.RETRAIN_LR_RATIO
                    if self.detector is not None and self.detector.reuse_for_training(cfg, options["weights"]):
                        return self.detector
            return RTDETRv4(cfg)
        raise ValueError(f"모델을 준비할 수 없는 단계입니다: {step.name}")


    def prepare_bank(self, image_paths: list[Path], labels: dict[Path, list[Label]]) -> None:
        """현재 사용자 라벨을 새 실행의 V0로 등록합니다."""
        self.bank = DatasetBank(image_paths, labels)
        self.random.seed(config.RANDOM_SEED)
        self.best_version = None

    def prepare_generation(self, image_paths, labels, options):
        """전체 이미지 대비 회차 비율만큼 미라벨 이미지를 선택합니다.

        generation_ratio는 0 초과 1 이하이며 모델 생성 회차에 적용합니다.
        초기 후보 생성은 기존 초기 확정 목표를 사용합니다.
        """
        if self.bank is None or (self.prev_step == S.READY and image_paths is not None):
            self.prepare_bank(image_paths, labels)
        targets = [i for i, r in enumerate(self.bank.records) if not r.labels and not r.is_normal]
        total = len(self.bank.records)
        if self.active_step == S.PROMPT_GENERATE:
            confirmed = total - len(targets)
            limit = max(0, ceil(total * config.INITIAL_LABEL_RATIO) - confirmed)
        else:
            ratio = options.get("generation_ratio", config.AUTOLABEL_ROUND_RATIO)
            if not 0 < ratio <= 1:
                raise ValueError("오토라벨링 이미지 비율은 0% 초과 100% 이하여야 합니다.")
            limit = ceil(total * ratio)
        targets = self.random.sample(targets, min(limit, len(targets)))
        if not targets:
            raise ValueError("추론할 미라벨 이미지가 없습니다.")
        self.pending_labels.clear()
        self.reviewed_images.clear()
        return targets

    @Slot(int, object, bool)
    def update_review_record(self, image_idx: int, record: ImageRecord, accepted: bool) -> None:
        """검수 승인·철회를 즉시 반영합니다. 버전과 분할은 회차 완료 시 확정합니다."""
        self.bank.update_record(image_idx, record)
        if accepted:
            self.reviewed_images.add(record.image_path)
        else:
            self.reviewed_images.discard(record.image_path)
        version = self.bank.versions[self.bank.current_version]
        count = len(version.train_indices) + len(version.val_indices) + len(self.reviewed_images)
        self.dataset_updated.emit(self.bank.current_version, count)

    def prepare_training(self):
        """학습·검증에 사용할 동일 버전의 데이터 스냅샷을 준비합니다."""
        version = self.bank.current_version
        train = self.bank.build_dataset("train", version=version)
        val = self.bank.build_dataset("val", version=version)
        if not len(train) or not len(val):
            raise ValueError("학습과 검증에 각각 한 장 이상의 확정 이미지가 필요합니다.")
        return version, train, val

    @Slot(AutolabelSequence, object, object, object)
    def run(self, step: AutolabelSequence, image_paths=None, labels=None, options=None) -> None:
        """단계별 준비 → 실행 → 결과 전송 → 상태 전환을 작업 스레드에서 수행합니다."""
        self.active_step = step
        options = options or {}
        try:
            self.step_started.emit(step)
            if self.stop_requested.is_set():
                raise InterruptedError("중지 요청")
            if step in (S.PROMPT_GENERATE, S.MODEL_GENERATE, S.TRAIN) and "review_csv" in options:
                path = options["review_csv"]
                if not path.exists():
                    paths = image_paths if image_paths is not None else [r.image_path for r in self.bank.records]
                    create_review_csv(path, options["image_root"], paths)
            match step:
                case S.IDLE | S.FINISH:
                    self.pending_labels.clear()
                    self.reviewed_images.clear()
                    self.bank = self.pet_dino = self.detector = None
                    self.best_version = None
                    self.predictions_ready.emit(-1, [])
                    self.dataset_updated.emit(0, 0)
                case S.INITIALIZE:
                    if action := self._actions.get(step):
                        action()
                case S.READY:
                    self.prepare_bank(image_paths, labels)
                    version = self.bank.versions[self.bank.current_version]
                    self.dataset_updated.emit(self.bank.current_version,
                                              len(version.train_indices) + len(version.val_indices))
                case S.ERROR:
                    pass
                case S.PROMPT_GENERATE:
                    targets = self.prepare_generation(image_paths, labels, options)
                    self.progress_changed.emit(0, len(targets))
                    self.predictions_ready.emit(-1, [])
                    self.pet_dino = self.prepare_model(step, options)
                    references = [(record.image_path, record.labels)
                                  for record in self.bank.records if record.labels]
                    self.pet_dino.prepare_prompts(references)
                    for current, idx in enumerate(targets, 1):
                        if self.stop_requested.is_set():
                            raise InterruptedError("후보 생성 중지")
                        record = self.bank.records[idx]
                        with Image.open(record.image_path) as image:
                            result = self.pet_dino.predict(
                                images=image, confidence=config.PET_DINO_CONFIDENCE,
                            )[0]
                            boxes, predictions = self.convert_predictions(
                                result, idx, image.size, options,
                            )
                        self.pending_labels[record.image_path] = boxes
                        self.predictions_ready.emit(idx, predictions)
                        self.progress_changed.emit(current, len(targets))
                case S.MODEL_GENERATE:
                    targets = self.prepare_generation(image_paths, labels, options)
                    self.progress_changed.emit(0, len(targets))
                    self.predictions_ready.emit(-1, [])
                    self.detector = self.prepare_model(step, options)
                    for current, idx in enumerate(targets, 1):
                        if self.stop_requested.is_set():
                            raise InterruptedError("후보 생성 중지")
                        record = self.bank.records[idx]
                        with Image.open(record.image_path) as image:
                            result = self.detector.predict(
                                images=image, confidence=options["confidence"],
                            )[0]
                            boxes, predictions = self.convert_predictions(
                                result, idx, image.size, options,
                            )
                        self.pending_labels[record.image_path] = boxes
                        self.predictions_ready.emit(idx, predictions)
                        self.progress_changed.emit(current, len(targets))
                case S.REVIEW:
                    if "review_rows" in options:
                        save_review_csv(options["review_csv"], options["review_rows"])
                    # 승인 시 이미 반영한 record의 분할과 버전만 확정합니다.
                    reviewed = {r.image_path: r.labels for r in self.bank.records
                                if r.labels or r.is_normal}
                    version = self.bank.create_version(
                        reviewed, validation_ratio=options["validation_ratio"], seed=options["seed"],
                        advance=bool(self.reviewed_images),
                    )
                    self.pending_labels.clear()
                    self.dataset_updated.emit(version, len(reviewed))
                    self.review_completed.emit(len(self.reviewed_images), version)
                case S.TRAIN:
                    if self.bank.current_version == 0:
                        confirmed = {r.image_path: r.labels for r in self.bank.records
                                     if r.labels or r.is_normal}
                        self.bank.create_version(confirmed, validation_ratio=options.get('validation_ratio', .2),
                                                 seed=config.RANDOM_SEED, advance=False)
                    version, train_dataset, val_dataset = self.prepare_training()
                    if "run_dir" in options:
                        output = options["output_dir"]
                        options["output_dir"] = output.with_name(f"{output.name}_v{version}")
                    self.detector = self.prepare_model(step, options)
                    self.detector.start_training_round(
                        version, train_dataset, val_dataset,
                        output_dir=options["output_dir"],
                    )
                    self.detector.fit(
                        progress=self.progress_changed.emit, should_stop=self.stop_requested.is_set,
                    )
                    if self.stop_requested.is_set():
                        raise InterruptedError("학습 중지")
                    best = options["output_dir"] / f"best_v{version}.pth"
                    self.detector.prepare_inference(best)
                    info = self.save_training_result(version, options)
                    self.training_finished.emit(info)
            self.prev_step = step
        except InterruptedError as exc:
            if not self.stop_requested.is_set():
                self.error_occurred.emit(f"{step.name} - {exc}")
            elif step in (S.PROMPT_GENERATE, S.MODEL_GENERATE) and self.pending_labels:
                # 완료한 이미지의 후보는 남겨 바로 검수할 수 있게 합니다.
                self.prev_step = step
            if step == S.TRAIN:
                # 중단된 배치의 가중치와 optimizer를 다음 학습에 재사용하지 않습니다.
                self.detector = None
        except Exception as exc:
            if step in (S.PROMPT_GENERATE, S.MODEL_GENERATE):
                self.pending_labels.clear()
                self.predictions_ready.emit(-1, [])
            self.error_occurred.emit(f"{step.name} - {exc}")
        finally:
            self.pet_dino = None
            self.active_step = None
            self.available_steps = set()
            if self.prev_step != S.FINISH:
                self.available_steps = NEXT_STEPS[self.prev_step] | {S.FINISH}
                if self.bank is not None and self.prev_step in (S.READY, S.REVIEW) and self.best_version is None:
                    confirmed = sum(bool(r.labels) or r.is_normal for r in self.bank.records)
                    target = ceil(len(self.bank.records) * config.INITIAL_LABEL_RATIO)
                    if confirmed < target:
                        self.available_steps.add(S.PROMPT_GENERATE)
                    else:
                        self.available_steps.discard(S.PROMPT_GENERATE)
                        if confirmed >= 2:
                            self.available_steps.add(S.TRAIN)
                if self.prev_step != S.IDLE:
                    self.available_steps.add(S.IDLE)
            if step == S.FINISH:
                QThread.currentThread().quit()
            else:
                self.step_finished.emit(self.prev_step, frozenset(self.available_steps))

    def convert_predictions(self, result, image_idx: int, image_size, options) -> tuple[list[Label], list[Prediction]]:
        """모델이 confidence로 선별한 박스를 클리핑·NMS 후 XYWH로 변환합니다."""
        width, height = image_size
        boxes = clip_boxes_to_image(result["boxes"].float(), (height, width))
        scores, classes = result["scores"].float(), result["labels"].long()
        keep = batched_nms(boxes, scores, classes, options["iou"])
        labels, predictions = [], []
        for i in keep.tolist():
            x, y, right, bottom = boxes[i].tolist()
            class_id = int(classes[i])
            if not 0 <= class_id < len(options["classes"]):
                raise ValueError(f"프로젝트에 없는 클래스 ID입니다: {class_id}")
            if right > x and bottom > y:
                bbox = (x, y, right - x, bottom - y)
                predictions.append(Prediction(image_idx, class_id, bbox, float(scores[i])))
                labels.append((len(labels), class_id, bbox))
        return labels, predictions

    def save_training_result(self, version: int, options: dict) -> dict:
        """이번 학습 회차의 best 가중치와 검증 결과를 기록합니다."""
        output = self.detector.config.runtime.output_dir
        score = float(self.detector.best_score)
        if not isfinite(score):
            raise ValueError("검증 점수를 확인하세요.")
        weights = output / f"best_v{version}.pth"
        size = options["selection"]["model_size"]
        best_version, best_score = version, score

        info = dict(
            project=options["project"], classes=options["classes"], size=size,
            reviewed_images=[str(path) for path in sorted(self.reviewed_images)],
            dataset_version=version, split=self.bank.split_paths(),
            score=score, best_score=best_score,
            best_version=best_version,
            weights=str(weights.relative_to(options["run_dir"].parent if "run_dir" in options else output.parent)),
        )
        temporary = output / "detector.json.tmp"
        temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output / "detector.json")
        self.best_version = best_version
        return info
