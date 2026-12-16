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
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from PySide6.QtCore import QObject, QThread, Signal, Slot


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

    def __init__(self, actions: dict[AutolabelSequence, Callable[[], None]] | None = None) -> None:
        super().__init__()
        self._actions = dict(actions or {})
        self.prev_step = AutolabelSequence.IDLE
        self.running = False

    @Slot(AutolabelSequence)
    def run(self, step: AutolabelSequence) -> None:
        seq = AutolabelSequence
        if self.running or self.prev_step == seq.FINISH:
            return
        if step == seq.FINISH:
            self.prev_step = step
            QThread.currentThread().quit()
            return

        if step not in NEXT_STEPS[self.prev_step] and step != seq.IDLE:
            return

        self.running = True
        if step in (seq.IDLE, seq.READY, seq.ERROR):
            pass
        else:
            self.step_started.emit(step)
            try:
                action = self._actions.get(step)
                if action is not None:
                    action()
                elif step not in (seq.INITIALIZE, seq.REVIEW):
                    raise RuntimeError(f"{step.name} 작업 함수가 연결되지 않았습니다.")
            except Exception as exc:
                # 실패한 작업은 완료 처리하지 않아 같은 단계부터 재시도할 수 있습니다.
                self.running = False
                self.error_occurred.emit(f"{step.name} - {exc}")
                return
            if step == seq.REVIEW:
                # 검수 결과가 데이터 뱅크에 반영될 때까지 다른 작업을 받지 않습니다.
                return

        self.running = False
        self.prev_step = step
        self.step_finished.emit(step)

    @Slot()
    def complete_review(self) -> None:
        if self.running and self.prev_step in (AutolabelSequence.PROMPT_GENERATE, AutolabelSequence.MODEL_GENERATE):
            self.running = False
            self.prev_step = AutolabelSequence.REVIEW
            self.step_finished.emit(self.prev_step)
