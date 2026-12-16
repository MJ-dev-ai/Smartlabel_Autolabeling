from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtWidgets import QApplication

from src.core.autolabel_pipeline import NEXT_STEPS, AutolabelPipeline, AutolabelSequence
from src.ui.mainwindow import MainWindow


class App(QApplication):
    """GUI 요청을 작업 스레드에 전달하고 실행 결과를 화면에 반영합니다."""

    _run_step = Signal(AutolabelSequence)
    _complete_review = Signal()

    def __init__(self, argv, pipeline_actions=None):
        super().__init__(argv)
        self.window = MainWindow()
        self._actions = dict(pipeline_actions or {})
        self.window.connected_steps = set(self._actions)
        self.window.step_requested.connect(self.request_step)
        self.window.review_finished.connect(self.complete_review)
        self.aboutToQuit.connect(self.shutdown)
        self.start_pipeline()
        self.window.update_labeling_panel()

    def start_pipeline(self) -> None:
        self.pipeline_thread = QThread(self)
        self.pipeline = AutolabelPipeline(self._actions)
        self.pipeline.moveToThread(self.pipeline_thread)
        self.pipeline_thread.finished.connect(self.pipeline.deleteLater)
        self._run_step.connect(self.pipeline.run)
        self._complete_review.connect(self.pipeline.complete_review)
        self.pipeline.step_finished.connect(self.on_step_finished)
        self.pipeline.error_occurred.connect(self.on_pipeline_error)
        self.pipeline_thread.start()

    @Slot()
    def shutdown(self) -> None:
        if self.window.prev_step == AutolabelSequence.FINISH:
            return
        if self.window.pipeline_busy:
            # 창 닫기를 거치지 않고 Qt 이벤트 루프가 종료되는 경우에도 작업을 기다립니다.
            self.pipeline_thread.quit()
            self.pipeline_thread.wait()
        else:
            self.request_step(AutolabelSequence.FINISH)

    @Slot(AutolabelSequence)
    def request_step(self, step: AutolabelSequence) -> None:
        # 작업 중 들어온 요청은 작업 스레드의 이벤트 큐에 넣지 않습니다.
        window = self.window
        seq = AutolabelSequence
        if window.pipeline_busy:
            return
        if window.prev_step == seq.FINISH:
            if step != seq.IDLE:
                return
            self.start_pipeline()
        elif step not in (seq.IDLE, seq.FINISH) and step not in NEXT_STEPS[window.prev_step]:
            return

        window.pipeline_busy = True
        window.update_labeling_panel()
        self._run_step.emit(step)
        if step == seq.FINISH:
            self.pipeline_thread.wait()
            self.pipeline_thread.deleteLater()
            self.on_step_finished(step)

    @Slot()
    def complete_review(self) -> None:
        if self.window.pipeline_busy and self.window.prev_step in (
            AutolabelSequence.PROMPT_GENERATE, AutolabelSequence.MODEL_GENERATE
        ):
            self._complete_review.emit()

    @Slot(AutolabelSequence)
    def on_step_finished(self, step: AutolabelSequence) -> None:
        self.window.prev_step = step
        self.window.pipeline_busy = False
        self.window.work_state_lbl.setText(step.name)
        if step == AutolabelSequence.TRAIN:
            self.window.find_trained_model()
        else:
            self.window.update_labeling_panel()

    @Slot(str)
    def on_pipeline_error(self, message: str) -> None:
        self.window.log("ERROR", message)
        self.window.pipeline_busy = False
        self.window.work_state_lbl.setText(self.window.prev_step.name)
        self.window.update_labeling_panel()
