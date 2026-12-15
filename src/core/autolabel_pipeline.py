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
from threading import Event, Lock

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


class AutolabelPipeline(QThread):
    """요청된 작업 하나만 실행합니다. 대기 중에는 스레드를 재우고 요청을 쌓지 않습니다.

    actions의 함수는 작업 스레드에서 동기 실행합니다. UI 변경은 Signal로 전달합니다.
    검수 화면은 step_started(REVIEW)에서 열고 검수 후 review_finished를 보냅니다.
    """

    step_changed = Signal(AutolabelSequence)
    step_started = Signal(AutolabelSequence)
    step_finished = Signal(AutolabelSequence)
    review_finished = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        actions: dict[AutolabelSequence, Callable[[], None]] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._actions = dict(actions or {})
        self._lock = Lock()
        self._event = Event()
        self._review_done = Event()
        self._closing = False
        self.cur_step = AutolabelSequence.IDLE
        self._available: set[AutolabelSequence] = set()
        self.step_changed.connect(self.change_step)
        self.review_finished.connect(self.complete_review)
        self.num_records = 0

    def set_inputs(
        self,
        *,
        reference_count: int,
        trainable_count: int,
        pending_count: int,
        has_model: bool,
    ) -> None:
        """데이터 변경 시 참조 박스 수, 확정 이미지 수, 검수 대기 수, 모델 유무를 갱신합니다."""
        available = set()
        if reference_count > 0:
            available.add(AutolabelSequence.PROMPT_GENERATE)
        if pending_count > 0:
            available.add(AutolabelSequence.REVIEW)
        elif trainable_count >= 2 and reference_count > 0:
            available.add(AutolabelSequence.TRAIN)
        if has_model:
            available.add(AutolabelSequence.MODEL_GENERATE)
        with self._lock:
            self._available = available

    def _allowed_steps(self) -> set[AutolabelSequence]:
        if self._closing:
            return set()
        steps = {AutolabelSequence.FINISH}
        if self.cur_step in (AutolabelSequence.IDLE, AutolabelSequence.ERROR):
            steps.add(AutolabelSequence.INITIALIZE)
        elif self.cur_step == AutolabelSequence.READY:
            steps.update(self._available)
        return steps

    @property
    def allowed_steps(self) -> set[AutolabelSequence]:
        """GUI가 버튼 활성화에 사용할 수 있는 현재 요청 목록입니다."""
        with self._lock:
            return self._allowed_steps()

    @Slot(AutolabelSequence)
    def change_step(self, step: AutolabelSequence) -> bool:
        """전환 가능한 요청만 수락합니다. 종료 요청은 진행 중인 작업이 끝난 뒤 처리합니다."""
        with self._lock:
            if step not in self._allowed_steps():
                return False
            if step == AutolabelSequence.FINISH:
                self._closing = True
                self._review_done.set()
                if self.cur_step not in (
                    AutolabelSequence.IDLE,
                    AutolabelSequence.READY,
                    AutolabelSequence.ERROR,
                ):
                    return True
            if step == AutolabelSequence.REVIEW:
                self._review_done.clear()
            self.cur_step = step
            self._event.set()
            return True

    @Slot()
    def complete_review(self) -> None:
        """검수 중에만 GUI의 완료 이벤트를 반영합니다."""
        with self._lock:
            if self.cur_step == AutolabelSequence.REVIEW:
                self._review_done.set()

    def run(self) -> None:
        """작업이 끝나면 READY로 복귀하고 다음 요청을 기다립니다."""
        while True:
            self._event.wait()
            with self._lock:
                self._event.clear()
                step = self.cur_step

            self.step_started.emit(step)
            error = None
            try:
                action = self._actions.get(step)
                if action is not None:
                    action()
                elif step in (
                    AutolabelSequence.PROMPT_GENERATE,
                    AutolabelSequence.TRAIN,
                    AutolabelSequence.MODEL_GENERATE,
                ):
                    raise RuntimeError(f"{step.name} 작업 함수가 연결되지 않았습니다.")
                if step == AutolabelSequence.REVIEW:
                    self._review_done.wait()
            except Exception as exc:
                error = f"{step.name} - {exc}"

            with self._lock:
                cancelled = self._closing and step == AutolabelSequence.REVIEW
                if step == AutolabelSequence.FINISH:
                    if error:
                        self.cur_step = AutolabelSequence.ERROR
                elif self._closing:
                    self.cur_step = AutolabelSequence.FINISH
                    self._event.set()
                else:
                    self.cur_step = AutolabelSequence.ERROR if error else AutolabelSequence.READY

            if error:
                self.error_occurred.emit(error)
            elif not cancelled:
                self.step_finished.emit(step)
            if step == AutolabelSequence.FINISH:
                return
