from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog

from config import config
from src.core.autolabel_pipeline import AutolabelPipeline, AutolabelSequence
from src.core.dataset_bank import ImageRecord
from src.ui.mainwindow import MainWindow


class App(QApplication):
    """GUI 요청을 작업 스레드에 전달하고 실행 결과를 화면에 반영합니다."""

    _run_step = Signal(AutolabelSequence, object, object, object)
    _review_record = Signal(int, object, bool)

    def __init__(self, argv, pipeline_actions=None):
        super().__init__(argv)
        self.window = MainWindow()
        self.window.installEventFilter(self)
        self._actions = dict(pipeline_actions or {})
        self.prompt_weights = config.PET_DINO_WEIGHTS
        self.bert_path = config.PET_DINO_BERT
        self.window.step_requested.connect(self.request_step)
        self.window.inputs_changed.connect(self.on_inputs_changed)
        self.window.stop_autolabeling_btn.clicked.connect(self.stop_pipeline)
        self.window.review_submitted.connect(
            lambda: self.request_step(AutolabelSequence.REVIEW, finish_review=True),
        )
        self.window.review_changed.connect(self.on_review_changed)
        self.aboutToQuit.connect(self.shutdown)
        self.start_pipeline()
        self.on_inputs_changed()
        self.window.update_labeling_panel()

    def start_pipeline(self) -> None:
        self.run_dir: Path | None = None
        self.completed_step = AutolabelSequence.IDLE
        self.pending_step: AutolabelSequence | None = None
        self.pipeline_thread = QThread(self)
        self.pipeline = AutolabelPipeline(self._actions)
        self.pipeline.moveToThread(self.pipeline_thread)
        self.pipeline_thread.finished.connect(self.pipeline.deleteLater)
        self._run_step.connect(self.pipeline.run)
        self._review_record.connect(self.pipeline.update_review_record)
        self.pipeline.step_finished.connect(self.on_step_finished)
        self.pipeline.progress_changed.connect(self.window.update_progress)
        self.pipeline.predictions_ready.connect(self.on_predictions_ready)
        self.pipeline.review_completed.connect(self.window.apply_review)
        self.pipeline.training_finished.connect(self.window.show_training_result)
        self.pipeline.dataset_updated.connect(self.on_dataset_updated)
        self.pipeline.error_occurred.connect(self.on_pipeline_error)
        self.window.available_steps = frozenset(self.pipeline.available_steps)
        self.pipeline_thread.start()

    def eventFilter(self, watched, event):
        if watched is self.window and event.type() == QEvent.Type.Close and self.pending_step is not None:
            self.window.log("WARNING", "현재 작업이 완료된 후 종료할 수 있습니다.")
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    @Slot()
    def shutdown(self) -> None:
        if self.completed_step == AutolabelSequence.FINISH:
            return
        if self.pending_step is not None:
            # 창 닫기를 거치지 않고 Qt 이벤트 루프가 종료되는 경우에도 작업을 기다립니다.
            self.pipeline_thread.quit()
            self.pipeline_thread.wait()
        else:
            self.request_step(AutolabelSequence.FINISH)

    @Slot(AutolabelSequence)
    def request_step(self, step: AutolabelSequence, finish_review: bool = False) -> None:
        # 작업 중 들어온 요청은 작업 스레드의 이벤트 큐에 넣지 않습니다.
        window = self.window
        seq = AutolabelSequence
        if window.reviewing and step != seq.REVIEW:
            return
        if self.completed_step == seq.FINISH and step == seq.IDLE:
            self.start_pipeline()
            self.on_step_finished(seq.IDLE, self.window.available_steps)
            return
        if self.pending_step is not None or step not in window.available_steps:
            return
        if step == seq.REVIEW and not finish_review:
            if window.predictions:
                window.review("start")
                return
            window.log("INFO", "검수할 후보가 없어 기존 확정 데이터로 진행합니다.")
        images = labels = None
        options = {}
        needs_model = step in (seq.PROMPT_GENERATE, seq.TRAIN, seq.MODEL_GENERATE)
        if needs_model:
            options = dict(weights=window.trained_model_path, project=str(window.project_path),
                           classes=window.class_names.copy(),
                           confidence=window.confidence_slider.value() / 100, iou=window.iou_slider.value() / 100,
                           seed=config.RANDOM_SEED)
            if step == seq.MODEL_GENERATE:
                percent, accepted = QInputDialog.getDouble(
                    window, "오토라벨링 이미지 개수",
                    f"전체 {len(window.image_paths):,}장 중 처리할 비율 (%)\n"
                    f"Bank 미확정 이미지 {len(window.image_paths) - window.bank_image_count:,}장 이내로 처리합니다.",
                    config.AUTOLABEL_ROUND_RATIO * 100, 0.1, 100.0, 1,
                )
                if not accepted:
                    return
                options["generation_ratio"] = percent / 100
            if step == seq.PROMPT_GENERATE:
                if not self.prompt_weights.is_file():
                    path, _ = QFileDialog.getOpenFileName(window, "PET-DINO 가중치 선택", str(config.PET_DINO_WEIGHTS.parent), "*.pth *.pt")
                    if not path:
                        return
                    self.prompt_weights = Path(path)
                if not self.bert_path.is_dir():
                    path = QFileDialog.getExistingDirectory(window, "BERT 모델 폴더 선택", str(config.PET_DINO_BERT.parent))
                    if not path:
                        return
                    self.bert_path = Path(path)
                options.update(prompt_weights=self.prompt_weights, bert_path=self.bert_path)
            if self.completed_step == seq.READY:
                images = window.image_paths.copy()
                labels = {path: boxes.copy() for path, boxes in window.labels.items()}
            if step == seq.TRAIN:
                options["selection"] = dict(
                    mode=window.training_mode_cmb.currentData(),
                    model_size=window.model_cmb.currentData(),
                    imgsz=window.image_size_cmb.currentData(),
                    classes=window.class_names.copy(),
                )
                options["checkpoint"] = window.checkpoint_cmb.currentData()
                if options["checkpoint"] == "custom":
                    path, _ = QFileDialog.getOpenFileName(window, "시작 가중치 선택", str(config.MODELS), "*.pth *.pt")
                    if not path:
                        return
                    options["custom_weights"] = Path(path)

            if self.run_dir is None:
                folder = window.model_path_le.text().strip()
                if not folder:
                    window.log("WARNING", "모델 저장 폴더를 선택하세요.")
                    return
                run_dir = Path(folder) / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
                try:
                    run_dir.mkdir(parents=True, exist_ok=False)
                except (OSError, ValueError) as exc:
                    window.log("ERROR", f"작업 폴더 생성 실패: {exc}")
                    return
                self.run_dir = run_dir
            options["run_dir"] = self.run_dir
            options["review_csv"] = self.run_dir / "review_results.csv"
            options["image_root"] = Path(window.image_path_le.text().strip()).resolve()
            if step == seq.TRAIN:
                options["output_dir"] = self.run_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")

        if step == seq.READY:
            images = window.image_paths.copy()
            labels = {path: boxes.copy() for path, boxes in window.labels.items()}
        if step in (seq.PROMPT_GENERATE, seq.MODEL_GENERATE, seq.TRAIN):
            runtime = window.training_modes[window.training_mode_cmb.currentData()].runtime
            options.update(validation_ratio=runtime.validation_ratio, seed=config.RANDOM_SEED)
        if step == seq.REVIEW:
            runtime = window.training_modes[window.training_mode_cmb.currentData()].runtime
            options = dict(validation_ratio=runtime.validation_ratio, seed=config.RANDOM_SEED)
            if window.reviewing:
                root = Path(window.image_path_le.text().strip()).resolve()
                options["review_csv"] = self.run_dir / "review_results.csv"
                options["review_rows"] = window.review_csv_rows(root)
            window.review_wgt.setEnabled(False)
            window.files_tv.setEnabled(False)
            window.image_canvas.setEnabled(False)
            window.prev_image_btn.setEnabled(False)
            window.next_image_btn.setEnabled(False)
        # GUI 스레드가 요청을 예약한 뒤 입력을 잠그므로 중복 클릭이 큐에 쌓이지 않습니다.
        self.pipeline.stop_requested.clear()
        self.pending_step = step
        window.available_steps = frozenset()
        window.set_input_controls_enabled(False)
        window.stop_autolabeling_btn.setEnabled(needs_model)
        if needs_model:
            window.work_state_lbl.setText("TRAINING" if step == seq.TRAIN else "AUTO_LABELING")
            window.processed_images_title_lbl.setText("학습 Epoch" if step == seq.TRAIN else "처리 이미지")
            window.update_progress(0, 0)
        self._run_step.emit(step, images, labels, options)
        if step == seq.FINISH:
            self.pipeline_thread.wait()
            self.pipeline_thread.deleteLater()
            self.on_step_finished(step, frozenset())

    @Slot()
    def stop_pipeline(self) -> None:
        """작업 스레드의 이벤트 큐를 기다리지 않고 안전한 중지 지점에 요청합니다."""
        if self.pending_step not in (
            AutolabelSequence.PROMPT_GENERATE, AutolabelSequence.MODEL_GENERATE,
            AutolabelSequence.TRAIN,
        ):
            return
        self.pipeline.stop_requested.set()
        self.window.stop_autolabeling_btn.setEnabled(False)
        self.window.stop_autolabeling_btn.setText("중지 중…")
        self.window.log("INFO", "중지 요청 · 현재 처리 완료를 기다립니다.")

    @Slot(int, object)
    def on_review_changed(self, image_idx: int, labels: list | None) -> None:
        """승인 라벨을 record로 만들어 Bank 소유 스레드로 즉시 전달합니다."""
        record = ImageRecord(
            image_path=self.window.image_paths[image_idx],
            labels=labels.copy() if labels is not None else [],
            is_normal=labels == [],
        )
        self._review_record.emit(image_idx, record, labels is not None)

    @Slot(int, int)
    def on_dataset_updated(self, version: int, count: int) -> None:
        self.window.dataset_version = version
        self.window.bank_image_count = count
        self.window.log("INFO", f"V{version} · 누적 이미지 {count}장")

    @Slot(int, object)
    def on_predictions_ready(self, image_idx: int, predictions: list) -> None:
        """작업 스레드의 이미지별 후보를 GUI 스레드에서 반영합니다."""
        self.window.set_predictions(predictions, image_idx)

    @Slot(AutolabelSequence, object)
    def on_step_finished(self, step: AutolabelSequence, available_steps: frozenset) -> None:
        self.pending_step = None
        self.completed_step = step
        if step in (AutolabelSequence.IDLE, AutolabelSequence.READY, AutolabelSequence.FINISH):
            self.run_dir = None
        self.window.stop_autolabeling_btn.setEnabled(False)
        self.window.stop_autolabeling_btn.setText("중지")
        if self.pipeline.stop_requested.is_set():
            self.window.log("INFO", "작업 중지 완료 · 완료된 후보와 저장된 체크포인트는 유지됩니다.")
        self.window.available_steps = available_steps
        self.window.review_wgt.setEnabled(True)
        self.window.files_tv.setEnabled(True)
        self.window.image_canvas.setEnabled(True)
        if self.window.reviewing:
            # Bank 반영 실패 시 편집·승인 상태를 유지하고 완료를 재시도합니다.
            self.window.filter_frm.setEnabled(True)
            self.window.work_state_lbl.setText("REVIEW")
            self.window.update_navigation()
            return
        self.window.set_input_controls_enabled(True)
        self.window.work_state_lbl.setText(step.name)
        if step in (AutolabelSequence.IDLE, AutolabelSequence.FINISH):
            self.window.set_predictions([])
            self.window.processed_images_title_lbl.setText("처리 이미지")
            self.window.update_progress(0, 0)
        if step == AutolabelSequence.TRAIN:
            self.window.find_trained_model()
        else:
            self.window.update_labeling_panel()
        if step == AutolabelSequence.IDLE:
            self.on_inputs_changed()

    @Slot()
    def on_inputs_changed(self) -> None:
        """초기 입력이 준비된 사건에서만 Bank 준비를 요청합니다."""
        window = self.window
        if (self.pending_step is None and AutolabelSequence.READY in window.available_steps
                and window.project_path is not None and window.image_paths
                and window.reference_count > 0):
            self.request_step(AutolabelSequence.READY)

    @Slot(str)
    def on_pipeline_error(self, message: str) -> None:
        self.window.log("ERROR", message)
