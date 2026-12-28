"""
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

작성자: 장민규
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PIL import Image
from torchvision.ops import batched_nms, clip_boxes_to_image

from config import config

from src.core.prepare_pipeline import (
    apply_dataset_review, prepare_dataset, prepare_training_config, prepare_visual_prompts,
)
from src.core.dataset_bank import DatasetBank, DatasetRecords
from src.core.label_io import Label, create_review_csv
from src.model.pet_dino.pet_dino import PETDINO
from src.model.rtdetr.rtdetr import RTDETRv4


# ---------------------------------------------------------------------------
# 검출 후보
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    image_idx: int
    class_id: int
    bbox: tuple[float, float, float, float]
    confidence: float | None
    state: str = "pending"


# ---------------------------------------------------------------------------
# 파이프라인 단계와 전이
# ---------------------------------------------------------------------------
class AutolabelSequence(Enum):
    IDLE = auto()               # 초기 상태
    READY = auto()              # 모델 및 데이터셋 준비 완료
    PROMPT_GENERATE = auto()    # PET-DINO 기반 초기 라벨 후보 생성
    REVIEW = auto()             # 사용자 검수 및 새로운 데이터셋 버전 생성
    TRAIN = auto()              # RT-DETRv4 모델 학습
    MODEL_GENERATE = auto()     # 학습된 RT-DETRv4로 새로운 이미지에 결함 후보 생성
    FULL_LABELING = auto()      # 오토라벨링 종료 후 나머지 전체 이미지에 결함 후보 생성
    FINISH = auto()             # 사용자 검수를 마치고 오토라벨링 종료
    ERROR = auto()              # 에러 상태


S = AutolabelSequence
# 현재 Step에서 갈 수 있는 다음 Step의 종류
NEXT_STEPS = {
    S.IDLE: {S.IDLE, S.READY},
    S.READY: {S.PROMPT_GENERATE, S.TRAIN},
    S.PROMPT_GENERATE: {S.REVIEW},
    S.MODEL_GENERATE: {S.REVIEW},
    S.REVIEW: {S.TRAIN},
    S.TRAIN: {S.MODEL_GENERATE, S.FULL_LABELING},
    S.ERROR: {S.IDLE, S.READY},
    S.FINISH: set(),
}


# ---------------------------------------------------------------------------
# 오토라벨링 실행
# ---------------------------------------------------------------------------
class AutolabelPipeline(QObject):
    """
    오토라벨링 진행 파이프라인입니다.

    UI의 Signal을 받아 주어진 순서대로 오토라벨링을 수행합니다.
    각 단계는 AutolabelSequence로 관리되며, 단계를 마치면 결과를 UI에 전송합니다.
    """

    step_started = Signal(AutolabelSequence)
    step_finished = Signal(AutolabelSequence, object)
    error_occurred = Signal(str)
    progress_changed = Signal(int, int)
    predictions_ready = Signal(object, int)
    dataset_updated = Signal(int, int)
    full_labels_ready = Signal(int, object, str)
    review_completed = Signal(int, int)
    training_finished = Signal(object)
    full_labeling_finished = Signal(object)

    def __init__(self, actions: dict[AutolabelSequence, Callable[..., None]] | None = None) -> None:
        """
        오토라벨링 시 필요한 초기 변수를 선언합니다.
        모델과 같은 객체는 초기화하지 않고 UI의 입력을 기다립니다.
        """
        super().__init__()
        self._actions = dict(actions or {})
        self.prev_step = AutolabelSequence.IDLE
        self.available_steps = NEXT_STEPS[S.IDLE] | {S.FINISH}
        self.stop_requested = Event()

        self.bank: DatasetBank | None = None
        self.reviewed_images: set[Path] = set()
        self.pet_dino: PETDINO | None = None
        self.pet_dino_paths: tuple[Path, Path] | None = None
        self.detector: RTDETRv4 | None = None

    def prepare_dataset(
        self, step: AutolabelSequence, records: DatasetRecords | None = None,
        options: dict | None = None,
    ) -> None:
        """단계에 맞게 데이터셋을 갱신하고 확정 라벨과 분할 크기를 알립니다."""
        options = options or {}
        if step in (S.PROMPT_GENERATE, S.TRAIN):
            if self.bank is not None and (self.prev_step != S.READY or records is None):
                return
            if records is None:
                raise ValueError("데이터셋 초기화에 이미지 레코드가 필요합니다.")
            self.bank = prepare_dataset(records, options)
        elif step == S.REVIEW:
            if self.bank is None:
                raise ValueError("검수할 데이터셋이 필요합니다.")
            self.reviewed_images = apply_dataset_review(self.bank, records or {}, options)
            if options.get("finalize"):
                for idx, record in enumerate(self.bank.records):
                    if record.image_path in self.reviewed_images:
                        self.full_labels_ready.emit(idx, record.labels.copy(), "confirmed")
        else:
            return
        split = self.bank.current_split
        self.dataset_updated.emit(self.bank.current_version, len(split.train_indices) + len(split.val_indices))

    def prepare_pet_dino(self, options: dict) -> PETDINO:
        """PET-DINO를 준비하고 현재 확정 박스를 이번 추론의 시각 프롬프트로 등록합니다."""
        paths = (options["prompt_weights"], options["bert_path"])
        if self.pet_dino is None or self.pet_dino_paths != paths:
            self.pet_dino = None
            self.pet_dino = PETDINO(*paths)
            self.pet_dino_paths = paths
        prepare_visual_prompts(self.pet_dino, self.bank, options.get("prompt_margin", 0))
        return self.pet_dino

    # ---------------------------------------------------------------------------
    # RT-DETR 준비
    # ---------------------------------------------------------------------------
    def prepare_rtdetr(self, options: dict, *, train_size: int | None = None) -> RTDETRv4:
        """추론 가중치를 준비하거나, 학습 이미지 수에 맞춰 학습 회차의 모델을 구성합니다."""
        if train_size is None:
            if self.detector is None:
                self.detector = RTDETRv4.from_checkpoint(options["weights"])
            else:
                self.detector.prepare_inference(options["weights"])
            return self.detector

        cfg = prepare_training_config(options, train_size)
        if options["weights"] and self.detector is not None:
            if self.detector.reuse_for_training(cfg, options["weights"]):
                return self.detector
        self.detector = None
        self.detector = RTDETRv4(cfg)
        return self.detector

    @Slot(AutolabelSequence, object, object)
    def run(self, step: AutolabelSequence, records: DatasetRecords | None = None, options=None) -> None:
        """요청받은 한 단계를 실행하고, 결과와 다음에 요청할 수 있는 단계를 알립니다."""
        options = dict(options or {})
        next_step = self.prev_step
        generated: dict[Path, list[Label]] = {}
        training_in_progress = False
        full_summary = None
        try:
            self.step_started.emit(step)
            if self.stop_requested.is_set() and step not in (S.IDLE, S.FINISH):
                raise InterruptedError("중지 요청")
            if step in (S.PROMPT_GENERATE, S.MODEL_GENERATE, S.TRAIN) and "review_csv" in options:
                path = options["review_csv"]
                if not path.exists():
                    paths = list(records) if records is not None else [r.image_path for r in self.bank.records]
                    create_review_csv(path, options["image_root"], paths)
            match step:
                case S.IDLE:
                    self.pet_dino = self.detector = None
                    self.reviewed_images.clear()
                    self.bank = None
                    self.predictions_ready.emit([], -1)
                    self.dataset_updated.emit(0, 0)
                    if (action := self._actions.get(S.IDLE)) is not None:
                        next_step = S.ERROR
                        action()

                case S.PROMPT_GENERATE:
                    self.prepare_dataset(step, records, options)
                    targets = self.bank.select_generation_targets(options.get("initial_ratio", config.INITIAL_LABEL_RATIO))
                    if not targets:
                        raise ValueError("추론할 미라벨 이미지가 없습니다.")
                    self.detector = None
                    model = self.prepare_pet_dino(options)
                    confidence = options.get("prompt_confidence", config.PET_DINO_CONFIDENCE)
                    self._predict_images(model, targets, generated, confidence, options)

                case S.REVIEW:
                    self.pet_dino = self.detector = None
                    self.prepare_dataset(step, records, options)
                    self.review_completed.emit(len(self.reviewed_images), self.bank.current_version)

                case S.TRAIN:
                    self.pet_dino = None
                    self.prepare_dataset(step, records, options)
                    train_dataset = self.bank.build_dataset("train")
                    val_dataset = self.bank.build_dataset("val")
                    if not len(train_dataset) or not len(val_dataset):
                        raise ValueError("학습과 검증에 각각 한 장 이상의 확정 이미지가 필요합니다.")
                    version = self.bank.current_version
                    if "run_dir" in options:
                        output = options["output_dir"]
                        options["output_dir"] = output.with_name(f"{output.name}_v{version}")
                    training_in_progress = True
                    model = self.prepare_rtdetr(options, train_size=len(train_dataset))
                    model.start_training_round(
                        version, train_dataset, val_dataset,
                        output_dir=options["output_dir"],
                    )
                    model.fit(
                        progress=self.progress_changed.emit, should_stop=self.stop_requested.is_set,
                    )
                    if self.stop_requested.is_set():
                        raise InterruptedError("학습 중지")
                    best = options["output_dir"] / f"best_v{version}.pth"
                    model.prepare_inference(best)
                    training_in_progress = False
                    info = self.save_training_metadata(version, options)
                    self.training_finished.emit(info)

                case S.MODEL_GENERATE:
                    if self.bank is None:
                        raise ValueError("후보 생성 또는 학습 단계에서 준비한 데이터셋이 필요합니다.")
                    targets = self.bank.select_generation_targets(options.get("generation_ratio", config.AUTOLABEL_ROUND_RATIO))
                    if not targets:
                        raise ValueError("추론할 미라벨 이미지가 없습니다.")
                    self.pet_dino = None
                    model = self.prepare_rtdetr(options)
                    self._predict_images(model, targets, generated, options["confidence"], options)

                case S.FULL_LABELING:
                    if self.bank is None:
                        raise ValueError("후보 생성 또는 학습 단계에서 준비한 데이터셋이 필요합니다.")
                    if records:
                        self.bank.create_version(records, validation_ratio=options.get("validation_ratio", .2),
                                                 seed=options.get("seed", config.RANDOM_SEED), advance=False)
                    full_summary = dict(status="running", processed=0, confirmed=0, auto_labeled=0, auto_empty=0)
                    for idx, record in enumerate(self.bank.records):
                        if record.labels or record.is_normal:
                            self.full_labels_ready.emit(idx, record.labels.copy(), "confirmed")
                            full_summary["confirmed"] += 1
                    full_summary["processed"] = full_summary["confirmed"]
                    targets = self.bank.select_generation_targets(1.0)
                    self.pet_dino = None
                    if targets:
                        model = self.prepare_rtdetr(options)
                        self._predict_images(model, targets, generated, options["confidence"], options, full_summary)
                    else:
                        self.detector = None
                    if not options["review"]:
                        # 검수 생략은 이번 검출 결과 전체 승인입니다. 기존 확정 레코드는 유지합니다.
                        records = {path: ("승인", boxes) for path, boxes in generated.items()}
                        self.prepare_dataset(S.REVIEW, records=records, options=options)

                case S.FINISH:
                    self.pet_dino = self.detector = None
                    self.reviewed_images.clear()
                    self.bank = None
                    self.predictions_ready.emit([], -1)
                    self.dataset_updated.emit(0, 0)

                case S.ERROR:
                    self.pet_dino = self.detector = None
        except Exception as exc:
            stopped = isinstance(exc, InterruptedError) and self.stop_requested.is_set()
            if training_in_progress:
                self.detector = None
            if stopped:
                self.step_finished.emit(self.prev_step, frozenset(self.available_steps))
                return
            if full_summary is not None:
                full_summary["status"] = "failed"
            if step in (S.PROMPT_GENERATE, S.MODEL_GENERATE) and isinstance(exc, InterruptedError) and generated:
                next_step = step
            self.error_occurred.emit(f"{step.name} - {exc}")
        else:
            if step != S.FULL_LABELING:
                next_step = step
            else:
                full_summary["status"] = "completed"
                if not options["review"]:
                    next_step = S.REVIEW

        # 전체 검수는 실제로 남은 후보가 있을 때만 시작합니다.
        if full_summary is not None:
            self.full_labeling_finished.emit(full_summary)
        if step == S.FULL_LABELING and options["review"] and generated:
            next_step = S.MODEL_GENERATE
        self.prev_step = next_step
        self.available_steps = NEXT_STEPS[next_step].copy()
        if next_step != S.FINISH:
            self.available_steps.add(S.FINISH)
            if next_step != S.IDLE:
                self.available_steps.add(S.IDLE)
        if step == S.FINISH:
            QThread.currentThread().quit()
        else:
            self.step_finished.emit(self.prev_step, frozenset(self.available_steps))

    # ---------------------------------------------------------------------------
    # 이미지 추론과 후보 변환
    # ---------------------------------------------------------------------------
    def _predict_images(
        self, model: PETDINO | RTDETRv4, targets: list[int], generated: dict[Path, list[Label]],
        confidence: float,
        options: dict, full_summary: dict | None = None,
    ) -> None:
        """이미지마다 진행률을 갱신하고, 회차가 끝나면 생성 결과를 UI에 전달합니다."""
        review_results: list[tuple[int, list[Prediction]]] = []
        publish = True
        try:
            for current, idx in enumerate(targets, 1):
                if self.stop_requested.is_set():
                    raise InterruptedError("후보 생성 중지")
                record = self.bank.records[idx]
                with Image.open(record.image_path) as image:
                    result = model.predict(images=image, confidence=confidence)[0]
                    boxes, predictions = self.convert_predictions(result, idx, image.size, options)
                generated[record.image_path] = boxes
                if full_summary is not None:
                    state = "auto_labeled" if boxes else "auto_empty"
                    full_summary[state] += 1
                    full_summary["processed"] += 1
                if full_summary is None or options["review"]:
                    review_results.append((idx, predictions))
                self.progress_changed.emit(current, len(targets))
            if self.stop_requested.is_set():
                raise InterruptedError("후보 생성 중지")
        except Exception as exc:
            publish = not self.stop_requested.is_set() and (full_summary is not None or isinstance(exc, InterruptedError))
            raise
        finally:
            if publish:
                for idx, predictions in review_results:
                    self.predictions_ready.emit(predictions, idx)
            if publish and full_summary is not None and not options["review"]:
                for idx in targets:
                    path = self.bank.records[idx].image_path
                    if path in generated:
                        boxes = generated[path]
                        self.full_labels_ready.emit(idx, boxes, "auto_labeled" if boxes else "auto_empty")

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

    # ---------------------------------------------------------------------------
    # 학습 결과 기록
    # ---------------------------------------------------------------------------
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
