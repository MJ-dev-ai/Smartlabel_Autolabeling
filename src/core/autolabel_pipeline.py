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
    FULL_LABELING = auto()
    FINISH = auto()
    ERROR = auto()


S = AutolabelSequence
NEXT_STEPS = {
    S.IDLE: {S.INITIALIZE, S.READY},
    S.INITIALIZE: {S.READY},
    S.READY: {S.PROMPT_GENERATE},
    S.PROMPT_GENERATE: {S.REVIEW},
    S.MODEL_GENERATE: {S.REVIEW},
    S.REVIEW: {S.TRAIN},
    S.TRAIN: {S.MODEL_GENERATE, S.FULL_LABELING},
    S.ERROR: {S.INITIALIZE, S.READY},
    S.FINISH: set(),
}


class AutolabelPipeline(QObject):
    """App이 소유한 전용 스레드에서 한 단계씩 실행합니다."""

    step_started = Signal(AutolabelSequence)
    step_finished = Signal(AutolabelSequence, object)
    error_occurred = Signal(str)
    progress_changed = Signal(int, int)
    predictions_ready = Signal(object, int)
    review_completed = Signal(int, int)
    training_finished = Signal(object)
    full_labels_ready = Signal(int, object, str)
    full_labeling_finished = Signal(object)
    dataset_updated = Signal(int, int)

    def __init__(self, actions: dict[AutolabelSequence, Callable[..., None]] | None = None) -> None:
        """오토라벨링 단계, 중지 요청, Bank와 모델을 보관할 작업 객체를 초기화합니다."""
        super().__init__()
        self._actions = dict(actions or {})
        self.prev_step = AutolabelSequence.IDLE
        self.available_steps = NEXT_STEPS[S.IDLE] | {S.FINISH}
        self.stop_requested = Event()
        self.random = Random(config.RANDOM_SEED)

        self.bank: DatasetBank | None = None
        self.pending_labels: dict[Path, list[Label]] = {}
        self.reviewed_images: set[Path] = set()
        self.pet_dino: PETDINO | None = None
        self.detector: RTDETRv4 | None = None

    def prepare_model(self, step: AutolabelSequence, options: dict):
        """단계에 맞는 모델을 생성하거나 기존 모델에 추론 가중치·학습 설정을 적용합니다."""
        if step == S.PROMPT_GENERATE:
            if self.pet_dino is None:
                return PETDINO(options["prompt_weights"], options["bert_path"])
            return self.pet_dino
        # 검수 동안 유지한 PET-DINO는 RT-DETR 작업으로 전환할 때 해제합니다.
        self.pet_dino = None
        if step in (S.MODEL_GENERATE, S.FULL_LABELING):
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
            if options["weights"]:
                cfg.common.weights = options["weights"]
                cfg.optimizer['lr'] *= config.RETRAIN_LR_RATIO
                for group in cfg.common.optimizer_groups:
                    if 'lr' in group:
                        group['lr'] *= config.RETRAIN_LR_RATIO
                if self.detector is not None and self.detector.reuse_for_training(cfg, options["weights"]):
                    return self.detector
            else:
                size = options["selection"]["model_size"]
                cfg.common.weights = config.MODELS / f"RTv4-{size}-hgnet.pth"
            self.detector = None
            return RTDETRv4(cfg)
        raise ValueError(f"모델을 준비할 수 없는 단계입니다: {step.name}")


    def reset_bank(self, image_paths: list[Path], labels: dict[Path, list[Label]]) -> None:
        """새 이미지 작업의 V0 Bank를 만들고 이미지 선택 난수 시드를 초기화합니다."""
        self.bank = DatasetBank(image_paths, labels)
        self.random.seed(config.RANDOM_SEED)

    def select_generation_targets(self, step: AutolabelSequence, options: dict) -> list[int]:
        """Bank 미확정 이미지에서 이번 회차의 추론 대상 인덱스를 무작위로 선택합니다.

        generation_ratio는 0 초과 1 이하이며 모델 생성 회차에 적용합니다.
        초기 생성은 초기 확정 목표를 사용합니다. Bank와 이전 회차의 후보는 변경하지 않습니다.
        """
        targets = [i for i, r in enumerate(self.bank.records) if not r.labels and not r.is_normal]
        total = len(self.bank.records)
        if step == S.PROMPT_GENERATE:
            confirmed = total - len(targets)
            limit = max(0, ceil(total * config.INITIAL_LABEL_RATIO) - confirmed)
        else:
            ratio = options.get("generation_ratio", config.AUTOLABEL_ROUND_RATIO)
            if not 0 < ratio <= 1:
                raise ValueError("오토라벨링 이미지 비율은 0% 초과 100% 이하여야 합니다.")
            limit = ceil(total * ratio)
        targets = self.random.sample(targets, min(limit, len(targets)))
        if not targets and step != S.FULL_LABELING:
            raise ValueError("추론할 미라벨 이미지가 없습니다.")
        return targets

    @Slot(int, object, bool)
    def update_review_record(self, image_idx: int, record: ImageRecord, accepted: bool) -> None:
        """해당 이미지의 Bank 레코드를 승인·철회 결과로 교체하고 현재 확정 이미지 수를 알립니다."""
        self.bank.records[image_idx] = record
        if accepted:
            self.reviewed_images.add(record.image_path)
        else:
            self.reviewed_images.discard(record.image_path)
        count = sum(bool(r.labels) or r.is_normal for r in self.bank.records)
        self.dataset_updated.emit(self.bank.current_version, count)

    @Slot(AutolabelSequence, object, object, object)
    def run(self, step: AutolabelSequence, image_paths=None, labels=None, options=None) -> None:
        """App이 요청한 오토라벨링 단계 하나를 실행합니다.

        step에 따라 Bank 초기화, 라벨 후보 생성, 검수 결과 확정, 검출 모델 학습,
        전체 자동 라벨링 또는 종료를 처리합니다. 처리 결과와 오류는 시그널로
        전달하고, 작업이 끝나면 완료 단계와 다음에 실행할 수 있는 단계를 알립니다."""
        options = dict(options or {})
        next_step = self.prev_step
        generation_started = training_in_progress = False
        full_summary = None
        try:
            self.step_started.emit(step)
            if self.stop_requested.is_set() and step not in (S.IDLE, S.FINISH):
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
                    self.predictions_ready.emit([], -1)
                    self.dataset_updated.emit(0, 0)
                case S.INITIALIZE:
                    if action := self._actions.get(step): action()
                case S.READY:
                    self.reset_bank(image_paths, labels)
                    version = self.bank.versions[self.bank.current_version]
                    self.dataset_updated.emit(self.bank.current_version, len(version.train_indices) + len(version.val_indices))
                case S.ERROR:
                    pass
                case S.PROMPT_GENERATE | S.MODEL_GENERATE | S.FULL_LABELING:
                    full = step == S.FULL_LABELING
                    if self.bank is None:
                        self.reset_bank(image_paths, labels)
                    elif self.prev_step == S.READY and labels is not None:
                        # READY 이후 수정한 수동 라벨만 반영하고 Bank와 난수 상태는 유지합니다.
                        self.bank.create_version(labels, validation_ratio=0, seed=config.RANDOM_SEED, advance=False)
                        self.dataset_updated.emit(0, len(self.bank.versions[0].train_indices))
                    if full:
                        options["generation_ratio"] = 1.0
                        full_summary = dict(status="running", processed=0, confirmed=0, auto_labeled=0, auto_empty=0)
                        for idx, record in enumerate(self.bank.records):
                            if record.image_path in labels:
                                record.labels = labels[record.image_path].copy()
                                record.is_normal = not record.labels
                            if record.labels or record.is_normal:
                                self.full_labels_ready.emit(idx, record.labels.copy(), "confirmed")
                                full_summary["confirmed"] += 1
                        full_summary["processed"] = full_summary["confirmed"]
                    targets = self.select_generation_targets(step, options)
                    self.pending_labels.clear()
                    self.reviewed_images.clear()
                    self.predictions_ready.emit([], -1)
                    generation_started = True
                    self.progress_changed.emit(0, len(targets))
                    if targets:
                        if step == S.PROMPT_GENERATE:
                            self.pet_dino = self.prepare_model(step, options)
                            references = [(r.image_path, r.labels) for r in self.bank.records if r.labels]
                            self.pet_dino.prepare_prompts(references)
                            model, confidence = self.pet_dino, config.PET_DINO_CONFIDENCE
                        else:
                            self.detector = self.prepare_model(step, options)
                            model, confidence = self.detector, options["confidence"]
                    for current, idx in enumerate(targets, 1):
                        if self.stop_requested.is_set():
                            raise InterruptedError("후보 생성 중지")
                        record = self.bank.records[idx]
                        with Image.open(record.image_path) as image:
                            result = model.predict(images=image, confidence=confidence)[0]
                            boxes, predictions = self.convert_predictions(result, idx, image.size, options)
                        self.pending_labels[record.image_path] = boxes
                        if full:
                            state = "auto_labeled" if boxes else "auto_empty"
                            full_summary[state] += 1
                            full_summary["processed"] += 1
                        if full and not options["review"]:
                            self.full_labels_ready.emit(idx, boxes, state)
                        else:
                            self.predictions_ready.emit(predictions, idx)
                        self.progress_changed.emit(current, len(targets))
                    if full and not options["review"]:
                        # 검수 생략은 이번 검출 결과 전체 승인입니다. 기존 확정 레코드는 유지합니다.
                        for idx in targets:
                            record = self.bank.records[idx]
                            boxes = self.pending_labels[record.image_path]
                            self.bank.records[idx] = ImageRecord(record.image_path, boxes, not boxes)
                        self.reviewed_images.update(self.pending_labels)
                case S.REVIEW:
                    pass
                case S.TRAIN:
                    if self.bank.current_version == 0:
                        confirmed = {r.image_path: r.labels for r in self.bank.records
                                     if r.labels or r.is_normal}
                        self.bank.create_version(confirmed, validation_ratio=options.get('validation_ratio', .2),
                                                 seed=config.RANDOM_SEED, advance=False)
                    version = self.bank.current_version
                    train_dataset = self.bank.build_dataset("train", version=version)
                    val_dataset = self.bank.build_dataset("val", version=version)
                    if not len(train_dataset) or not len(val_dataset):
                        raise ValueError("학습과 검증에 각각 한 장 이상의 확정 이미지가 필요합니다.")
                    if "run_dir" in options:
                        output = options["output_dir"]
                        options["output_dir"] = output.with_name(f"{output.name}_v{version}")
                    training_in_progress = True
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
                    training_in_progress = False
                    info = self.save_training_metadata(version, options)
                    self.training_finished.emit(info)
            if step == S.REVIEW or (step == S.FULL_LABELING and not options["review"]):
                if "review_rows" in options:
                    save_review_csv(options["review_csv"], options["review_rows"])
                # 승인 시 이미 반영한 record의 분할과 버전만 확정합니다.
                reviewed = {r.image_path: r.labels for r in self.bank.records
                            if r.labels or r.is_normal}
                version = self.bank.create_version(
                    reviewed, validation_ratio=options.get("validation_ratio", .2), seed=options.get("seed", config.RANDOM_SEED),
                    advance=bool(self.reviewed_images),
                )
                if options.get("finalize"):
                    for idx, record in enumerate(self.bank.records):
                        if record.image_path in self.reviewed_images:
                            self.full_labels_ready.emit(idx, record.labels.copy(), "confirmed")
                self.pending_labels.clear()
                self.dataset_updated.emit(version, len(reviewed))
                if step == S.REVIEW:
                    self.review_completed.emit(len(self.reviewed_images), version)
        except InterruptedError as exc:
            if full_summary is not None:
                full_summary["status"] = "stopped" if self.stop_requested.is_set() else "failed"
            if not self.stop_requested.is_set():
                self.error_occurred.emit(f"{step.name} - {exc}")
            if generation_started and step in (S.PROMPT_GENERATE, S.MODEL_GENERATE) and self.pending_labels:
                next_step = step
            if training_in_progress:
                self.detector = None
        except Exception as exc:
            if full_summary is not None:
                full_summary["status"] = "failed"
            if generation_started and step in (S.PROMPT_GENERATE, S.MODEL_GENERATE):
                self.pending_labels.clear()
                self.predictions_ready.emit([], -1)
            if training_in_progress:
                # 실패한 학습의 가중치·optimizer는 다음 실행에서 재사용하지 않습니다.
                self.detector = None
            self.error_occurred.emit(f"{step.name} - {exc}")
        else:
            if step != S.FULL_LABELING:
                next_step = step
            else:
                full_summary["status"] = "completed"
                if not options["review"]:
                    next_step = S.REVIEW

        # 전체 검수는 중지·실패하더라도 이번 실행에서 생성한 후보부터 검수합니다.
        if full_summary is not None:
            self.full_labeling_finished.emit(full_summary)
        if step == S.FULL_LABELING and options["review"] and generation_started and self.pending_labels:
            next_step = S.MODEL_GENERATE
        self.prev_step = next_step
        self.available_steps = NEXT_STEPS[next_step].copy()
        if next_step != S.FINISH:
            self.available_steps.add(S.FINISH)
            if next_step != S.IDLE:
                self.available_steps.add(S.IDLE)
            if next_step == S.READY:
                confirmed = sum(bool(r.labels) or r.is_normal for r in self.bank.records)
                target = ceil(len(self.bank.records) * config.INITIAL_LABEL_RATIO)
                if confirmed >= target:
                    self.available_steps.discard(S.PROMPT_GENERATE)
                    if confirmed >= 2:
                        self.available_steps.add(S.TRAIN)
        if step == S.FINISH:
            QThread.currentThread().quit()
        else:
            self.step_finished.emit(self.prev_step, frozenset(self.available_steps))

    def convert_predictions(self, result, image_idx: int, image_size, options) -> tuple[list[Label], list[Prediction]]:
        """모델의 검출 박스를 이미지 경계로 자르고 중복을 제거한 뒤 픽셀 XYWH 라벨과 검수 후보를 반환합니다."""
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

    def save_training_metadata(self, version: int, options: dict) -> dict:
        """가중치 경로·검증 점수·데이터 분할을 detector.json에 저장하고 기록을 반환합니다."""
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
        return info
