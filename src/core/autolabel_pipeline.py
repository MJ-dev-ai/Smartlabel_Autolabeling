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
from math import isfinite
from pathlib import Path
from random import choice, sample
from threading import Lock
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QThread, Signal, Slot

from src.core.label_io import Label

if TYPE_CHECKING:
    from src.core.dataset_bank import DatasetBank
    from src.model.pet_dino.pet_dino import PETDINO
    from src.model.rtdetr.rtdetr import RTDETRv4


class ReviewStatus(Enum):
    PENDING = auto()
    APPROVED = auto()
    REJECTED = auto()


@dataclass
class Prediction:
    image_idx: int
    class_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    status: ReviewStatus = ReviewStatus.PENDING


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
    step_finished = Signal(AutolabelSequence)
    error_occurred = Signal(str)
    progress_changed = Signal(int, int)
    predictions_ready = Signal(object)
    review_completed = Signal(object, int)
    training_finished = Signal(object)

    def __init__(self, actions: dict[AutolabelSequence, Callable[..., None]] | None = None) -> None:
        super().__init__()
        self._actions = dict(actions or {})
        self.prev_step = AutolabelSequence.IDLE
        self._lock = Lock()
        self.active_step: AutolabelSequence | None = None

        self.bank: DatasetBank | None = None
        self.pending_labels: dict[Path, list[Label]] = {}
        self.reviewed_images: list[Path] = []
        self.pet_dino: PETDINO | None = None
        self.detector: RTDETRv4 | None = None
        self.best_version: int | None = None  # 현재 선택된 최고 모델 버전
        self.best_score: float | None = None  # 선택된 모델의 mAP@50:95

    @property
    def running(self) -> bool:
        return self.active_step is not None

    def available_steps(self) -> set[AutolabelSequence]:
        if self.running or self.prev_step == S.FINISH:
            return set()
        steps = NEXT_STEPS[self.prev_step] | {S.FINISH}
        if self.prev_step != S.IDLE:
            steps.add(S.IDLE)
        return steps

    def request_step(self, step: AutolabelSequence) -> bool:
        """작업 큐에 넣기 전에 요청 하나만 수락합니다. 모델 로딩도 실행 시간에 포함합니다."""
        with self._lock:
            if step not in self.available_steps():
                return False
            self.active_step = step
            return True

    def finish_step(self, step: AutolabelSequence) -> None:
        with self._lock:
            self.prev_step = step
            self.active_step = None
        if step == S.FINISH:
            QThread.currentThread().quit()
        else:
            self.step_finished.emit(step)

    @Slot(str)
    def fail_step(self, message: str) -> None:
        with self._lock:
            self.active_step = None
        self.error_occurred.emit(message)

    @Slot(AutolabelSequence)
    @Slot(AutolabelSequence, object, object, object, object)
    def run(
        self, step: AutolabelSequence, model: PETDINO | RTDETRv4 | None = None,
        image_paths: list[Path] | None = None, labels: dict[Path, list[Label]] | None = None,
        options: dict | None = None,
    ) -> None:
        if step != self.active_step:
            return

        try:
            # 단계별 모델과 입력 데이터 준비
            options = options or {}
            action = self._actions.get(step)
            if step not in (S.IDLE, S.READY, S.ERROR, S.FINISH):
                self.step_started.emit(step)

            if step in (S.IDLE, S.FINISH):
                self.pending_labels.clear()
                self.reviewed_images.clear()
                self.bank = self.pet_dino = self.detector = None
                self.best_version = self.best_score = None

            if self.prev_step == S.READY and step in (S.PROMPT_GENERATE, S.MODEL_GENERATE):
                from src.core.dataset_bank import DatasetBank

                self.bank = DatasetBank(image_paths, labels)
                previous = options.get("previous") or {}
                if "split" in previous:
                    self.bank.restore_split(previous["dataset_version"], **previous["split"])
                    self.best_version = previous["best_version"]
                    self.best_score = previous["best_score"]

            if step == S.PROMPT_GENERATE:
                from PIL import Image

                self.pet_dino = model
                references = [record for record in self.bank.records if record.labels]
                if not references:
                    raise ValueError("초기 라벨이 있는 참조 이미지가 필요합니다.")
                reference = choice(references) if options.get("round_size") else references[0]
                with Image.open(reference.image_path) as image:
                    prompt_image = image.convert("RGB")
                prompt_labels = reference.labels.copy()
            elif step in (S.TRAIN, S.MODEL_GENERATE):
                self.detector = model
                if step == S.TRAIN:
                    version = self.bank.current_version
                    train_dataset = self.bank.build_dataset("train", version=version)
                    val_dataset = self.bank.build_dataset("val", version=version)
                    if not len(train_dataset) or not len(val_dataset):
                        raise ValueError("학습과 검증에 각각 한 장 이상의 확정 이미지가 필요합니다.")
                    previous_model = options.pop("previous_model", None)

            # 시퀀스 실행
            if step in (S.IDLE, S.READY, S.ERROR):
                pass
            elif step == S.INITIALIZE:
                if action is not None:
                    action()
            elif step == S.PROMPT_GENERATE:
                self.generate(self.pet_dino, options, prompt_image=prompt_image, labels=prompt_labels)
            elif step == S.REVIEW:
                if action is not None:
                    action()
                # 검수 완료 신호를 받으면 complete_review()에서 종료합니다.
                return
            elif step == S.TRAIN:
                previous_score = None
                if previous_model is not None:
                    previous_model.start_training_round(version, train_dataset, val_dataset)
                    previous_score = float(previous_model.val()["coco_eval_bbox"][0])
                    del previous_model
                self.detector.start_training_round(
                    dataset_version=version,
                    train_dataset=train_dataset,
                    val_dataset=val_dataset,
                    output_dir=self.detector.config.runtime.output_dir,
                )
                self.detector.fit(progress=self.progress_changed.emit)
                self.save_training_result(version, previous_score, options)
            elif step == S.MODEL_GENERATE:
                self.generate(self.detector, options)
            elif step == S.FINISH:
                self.finish_step(step)
                return
        except Exception as exc:
            self.fail_step(f"{step.name} - {exc}")
            return
        finally:
            # 다음 단계의 모델을 올리기 전에 학습 상태와 GPU 메모리 참조를 해제합니다.
            if step in (S.PROMPT_GENERATE, S.MODEL_GENERATE, S.TRAIN):
                self.pet_dino = self.detector = None

        self.finish_step(step)

    def generate(self, model: PETDINO | RTDETRv4, options: dict, **inputs) -> None:
        """미라벨 이미지의 검출 결과를 원본 픽셀 XYWH 후보로 전달합니다."""
        from PIL import Image
        from torchvision.ops import batched_nms, clip_boxes_to_image

        targets = [(i, r) for i, r in enumerate(self.bank.records) if not r.labels and not r.is_normal]
        if options.get("round_size"):
            targets = sample(targets, min(options["round_size"], len(targets)))
        if not targets:
            raise ValueError("추론할 미라벨 이미지가 없습니다.")
        pending = {}
        predictions = []
        for n, (idx, record) in enumerate(targets, 1):
            labels = pending[record.image_path] = []
            with Image.open(record.image_path) as image:
                result = model.predict(images=image.convert("RGB"), confidence=options["confidence"], **inputs)[0]
                boxes = clip_boxes_to_image(result["boxes"].float(), (image.height, image.width))
            scores, classes = result["scores"].float(), result["labels"].long()
            keep = batched_nms(boxes, scores, classes, options["iou"])
            for i in keep.tolist():
                x, y, right, bottom = boxes[i].tolist()
                class_id = int(classes[i])
                if not 0 <= class_id < len(options["classes"]):
                    raise ValueError(f"프로젝트에 없는 클래스 ID입니다: {class_id}")
                if right > x and bottom > y:
                    bbox = (x, y, right - x, bottom - y)
                    predictions.append(Prediction(idx, class_id, bbox, float(scores[i])))
                    labels.append((len(labels), class_id, bbox))
            self.progress_changed.emit(n, len(targets))
        self.pending_labels = pending
        self.predictions_ready.emit(predictions)

    def save_training_result(self, version: int, previous_score: float | None, options: dict) -> None:
        """동일 검증 분할에서 더 높은 AP를 기록한 모델을 다음 추론에 사용합니다."""
        output = self.detector.config.runtime.output_dir
        score = float(self.detector.best_score)
        if not isfinite(score) or (previous_score is not None and not isfinite(previous_score)):
            raise ValueError("검증 점수를 확인하세요.")
        weights = output / f"best_v{version}.pth"
        if not weights.is_file() or not weights.stat().st_size:
            raise FileNotFoundError(weights)
        size = options["selection"]["model_size"]
        best_version, best_score = version, score
        if previous_score is not None and previous_score >= score:
            weights = options["weights"]
            size = options["previous"]["size"]
            best_version = options["previous"].get("best_version")
            best_score = previous_score

        info = dict(
            project=options["project"], classes=options["classes"], size=size,
            sample=bool(options.get("sample_model")),
            reviewed_images=[str(path) for path in self.reviewed_images],
            dataset_version=version, split=self.bank.split_paths(),
            score=score, previous_score=previous_score, best_score=best_score,
            best_version=best_version, weights=str(weights.relative_to(output.parent)),
        )
        temporary = output / "detector.json.tmp"
        temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output / "detector.json")
        self.best_version, self.best_score = best_version, best_score
        self.training_finished.emit(info)

    @Slot(object, float, int)
    def complete_review(self, labels: dict[Path, list[Label]], validation_ratio: float, seed: int) -> None:
        if self.active_step != S.REVIEW:
            return
        try:
            # 추론 뒤 사용자가 직접 확정한 라벨을 우선합니다. 빈 목록은 정상입니다.
            approved = {path: boxes for path, boxes in self.pending_labels.items() if path not in labels}
            labels.update(approved)
            version = self.bank.create_version(labels, validation_ratio=validation_ratio, seed=seed)
        except Exception as exc:
            self.fail_step(f"REVIEW - {exc}")
            return
        self.reviewed_images = list(self.pending_labels)
        self.pending_labels.clear()
        self.review_completed.emit(approved, version)
        self.finish_step(S.REVIEW)
