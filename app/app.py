from datetime import datetime
from pathlib import Path
from random import choice

from PySide6.QtCore import QEvent, QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QFileDialog

from config import config
from src.core.autolabel_pipeline import AutolabelPipeline, AutolabelSequence
from src.model.rtdetr.build_config import RTDETRConfig
from src.ui.mainwindow import MainWindow


class ModelLoader(QObject):
    """GUI에서 확정한 설정으로 작업 스레드에서 모델을 만든 뒤 Pipeline에 전달합니다."""

    prepared = Signal(AutolabelSequence, object, object, object, object)
    error_occurred = Signal(str)

    def __init__(self, pet_dino_factory):
        super().__init__()
        self.pet_dino_factory = pet_dino_factory

    @Slot(AutolabelSequence, object, object, object)
    def load(self, step, options, images, labels):
        try:
            if options.get("sample_model"):
                detector = options["sample_model"]
                if step == AutolabelSequence.MODEL_GENERATE:
                    model = detector.from_checkpoint(options["weights"])
                else:
                    model = detector()
                    if step == AutolabelSequence.TRAIN:
                        model.config.runtime.output_dir = options["output_dir"]
                        if options["weights"]:
                            options["previous_model"] = detector.from_checkpoint(options["weights"])
            elif step == AutolabelSequence.PROMPT_GENERATE:
                if self.pet_dino_factory:
                    model = self.pet_dino_factory()
                else:
                    from src.model.pet_dino.pet_dino import PETDINO

                    model = PETDINO(options["prompt_weights"], options["bert_path"])
            else:
                from src.model.rtdetr.rtdetr import RTDETRv4

                if step == AutolabelSequence.MODEL_GENERATE:
                    model = RTDETRv4.from_checkpoint(options["weights"])
                else:
                    cfg = RTDETRConfig.from_selection(**options["selection"])
                    cfg.runtime.output_dir = options["output_dir"]
                    if options["checkpoint"] == "pretrained":
                        if options["selection"]["model_size"] == "M" and config.RTDETR_M_WEIGHTS.is_file():
                            cfg.common.weights = config.RTDETR_M_WEIGHTS
                    elif options["checkpoint"] == "scratch":
                        cfg.student.backbone["pretrained"] = False
                        cfg.common.weights = None
                    elif options["checkpoint"] == "custom":
                        cfg.common.weights = options["custom_weights"]
                    elif options["checkpoint"] == "previous":
                        if not options["weights"]:
                            raise ValueError("시작 가중치를 선택하세요.")
                        cfg.common.weights = options["weights"]
                    model = RTDETRv4(cfg)
                    if options["weights"]:
                        options["previous_model"] = RTDETRv4.from_checkpoint(options["weights"])
        except Exception as exc:
            self.error_occurred.emit(f"{step.name} - {exc}")
            return
        self.prepared.emit(step, model, images, labels, options)


class App(QApplication):
    """GUI 요청을 작업 스레드에 전달하고 실행 결과를 화면에 반영합니다."""

    _run_step = Signal(AutolabelSequence)
    _load_model = Signal(AutolabelSequence, object, object, object)
    _complete_review = Signal(object, float, int)

    def __init__(self, argv, pipeline_actions=None, *, pet_dino_factory=None, sample=False):
        if sample:
            # Windows에서는 샘플의 네이티브 라이브러리를 작업 스레드 시작 전에 로드합니다.
            from app.sample_data import ROOT, create_sample
            from app.sample_model import SampleDetector

            create_sample()
        super().__init__(argv)
        self.window = MainWindow(sample=sample)
        self.window.installEventFilter(self)
        self._actions = dict(pipeline_actions or {})
        self._pet_dino_factory = pet_dino_factory
        self.prompt_weights = config.PET_DINO_WEIGHTS
        self.bert_path = config.BERT_PATH
        self.window.step_requested.connect(self.request_step)
        self.window.review_finished.connect(self.complete_review)
        self.aboutToQuit.connect(self.shutdown)
        self.start_pipeline()
        if sample:
            self.sample_model = SampleDetector
            self.window.load_folder(ROOT / "images", self.window.sample_labels_dir or ROOT / "initial")
            if self.window.labels:
                self.window.show_image(self.window.image_paths.index(choice(list(self.window.labels))))
        self.window.update_labeling_panel()

    def start_pipeline(self) -> None:
        self.pipeline_thread = QThread(self)
        self.model_loader = ModelLoader(self._pet_dino_factory)
        self.model_loader.moveToThread(self.pipeline_thread)
        self.pipeline_thread.finished.connect(self.model_loader.deleteLater)
        self.pipeline = AutolabelPipeline(self._actions)
        self.pipeline.moveToThread(self.pipeline_thread)
        self.pipeline_thread.finished.connect(self.pipeline.deleteLater)
        self._run_step.connect(self.pipeline.run)
        self._load_model.connect(self.model_loader.load)
        self.model_loader.prepared.connect(self.pipeline.run)
        self.model_loader.error_occurred.connect(self.pipeline.fail_step)
        self._complete_review.connect(self.pipeline.complete_review)
        self.pipeline.step_finished.connect(self.on_step_finished)
        self.pipeline.progress_changed.connect(self.window.update_progress)
        self.pipeline.predictions_ready.connect(self.window.set_predictions)
        self.pipeline.review_completed.connect(self.window.apply_review)
        self.pipeline.training_finished.connect(self.window.show_training_result)
        self.pipeline.error_occurred.connect(self.on_pipeline_error)
        self.window.available_steps = self.pipeline.available_steps()
        self.pipeline_thread.start()

    def eventFilter(self, watched, event):
        if watched is self.window and event.type() == QEvent.Type.Close and self.pipeline.running:
            self.window.log("WARNING", "현재 작업이 완료된 후 종료할 수 있습니다.")
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    @Slot()
    def shutdown(self) -> None:
        if self.pipeline.prev_step == AutolabelSequence.FINISH:
            return
        if self.pipeline.running:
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
        if self.pipeline.prev_step == seq.FINISH and step == seq.IDLE:
            self.start_pipeline()
            self.on_step_finished(seq.IDLE)
            return
        if step not in self.pipeline.available_steps():
            return
        images = labels = None
        needs_model = step in (seq.PROMPT_GENERATE, seq.TRAIN, seq.MODEL_GENERATE)
        if needs_model:
            options = dict(weights=window.trained_model_path, project=str(window.project_path),
                           classes=window.class_names.copy(), previous=window.trained_model_info,
                           confidence=window.confidence_slider.value() / 100, iou=window.iou_slider.value() / 100)
            if window.sample:
                from app.sample_data import ROUND_SIZE

                options.update(sample_model=self.sample_model, round_size=ROUND_SIZE)
            elif step == seq.PROMPT_GENERATE and not self._pet_dino_factory:
                if not self.prompt_weights.is_file():
                    path, _ = QFileDialog.getOpenFileName(window, "PET-DINO 가중치 선택", str(config.MODELS), "*.pth")
                    if not path:
                        return
                    self.prompt_weights = Path(path)
                if not self.bert_path.is_dir():
                    path = QFileDialog.getExistingDirectory(window, "BERT 모델 폴더 선택", str(config.MODELS))
                    if not path:
                        return
                    self.bert_path = Path(path)
                options.update(prompt_weights=self.prompt_weights, bert_path=self.bert_path)
            if self.pipeline.prev_step == seq.READY:
                images = window.image_paths.copy()
                labels = {path: boxes.copy() for path, boxes in window.labels.items()}
            if step == seq.TRAIN:
                options["selection"] = dict(
                    mode=window.training_mode_cmb.currentData(),
                    model_size=window.model_cmb.currentData(),
                    imgsz=window.image_size_cmb.currentData(),
                    classes=window.class_names.copy(),
                )
                folder = window.model_path_le.text().strip()
                if not folder:
                    window.log("WARNING", "모델 저장 폴더를 선택하세요.")
                    return
                options["output_dir"] = Path(folder) / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
                options["checkpoint"] = window.checkpoint_cmb.currentData()
                if options["checkpoint"] == "custom":
                    path, _ = QFileDialog.getOpenFileName(window, "시작 가중치 선택", str(config.MODELS), "*.pth *.pt")
                    if not path:
                        return
                    options["custom_weights"] = Path(path)

        if not self.pipeline.request_step(step):
            return
        window.set_input_controls_enabled(False)
        if needs_model:
            window.work_state_lbl.setText("TRAINING" if step == seq.TRAIN else "AUTO_LABELING")
            window.update_progress(0, 0)
            self._load_model.emit(step, options, images, labels)
        else:
            self._run_step.emit(step)
            if step == seq.REVIEW:
                self.complete_review()
        if step == seq.FINISH:
            self.pipeline_thread.wait()
            self.pipeline_thread.deleteLater()
            self.on_step_finished(step)

    @Slot()
    def complete_review(self) -> None:
        if self.pipeline.active_step == AutolabelSequence.REVIEW:
            runtime = self.window.training_modes[self.window.training_mode_cmb.currentData()].runtime
            labels = {path: boxes.copy() for path, boxes in self.window.labels.items()}
            self._complete_review.emit(labels, runtime.validation_ratio, runtime.seed)

    @Slot(AutolabelSequence)
    def on_step_finished(self, step: AutolabelSequence) -> None:
        self.window.available_steps = self.pipeline.available_steps()
        self.window.set_input_controls_enabled(True)
        self.window.work_state_lbl.setText(step.name)
        if step in (AutolabelSequence.IDLE, AutolabelSequence.FINISH):
            self.window.set_predictions([])
            self.window.update_progress(0, 0)
        if step == AutolabelSequence.TRAIN:
            self.window.find_trained_model()
        else:
            self.window.update_labeling_panel()

    @Slot(str)
    def on_pipeline_error(self, message: str) -> None:
        self.window.log("ERROR", message)
        self.window.set_input_controls_enabled(True)
        self.window.work_state_lbl.setText(self.pipeline.prev_step.name)
        self.window.update_labeling_panel()
