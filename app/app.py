import csv
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QFileDialog

from config import config
from src.core.autolabel_pipeline import AutolabelPipeline, AutolabelSequence
from src.ui.mainwindow import MainWindow


class App(QApplication):
    """GUI 요청을 작업 스레드에 전달하고 실행 결과를 화면에 반영합니다."""

    _run_step = Signal(AutolabelSequence, object, object, object)

    def __init__(self, argv, pipeline_actions=None):
        super().__init__(argv)
        self.window = MainWindow()
        self.window.installEventFilter(self)
        self._actions = dict(pipeline_actions or {})
        self.prompt_weights = config.PET_DINO_WEIGHTS
        self.bert_path = config.PET_DINO_BERT
        self.window.step_requested.connect(self.request_step)
        self.window.stop_autolabeling_btn.clicked.connect(self.stop_pipeline)
        self.window.review_submitted.connect(
            lambda approved: self.request_step(AutolabelSequence.REVIEW, approved),
        )
        self.aboutToQuit.connect(self.shutdown)
        self.start_pipeline()
        self.window.update_labeling_panel()

    def start_pipeline(self) -> None:
        self.run_dir: Path | None = None
        self.pipeline_thread = QThread(self)
        self.pipeline = AutolabelPipeline(self._actions)
        self.pipeline.moveToThread(self.pipeline_thread)
        self.pipeline_thread.finished.connect(self.pipeline.deleteLater)
        self._run_step.connect(self.pipeline.run)
        self.pipeline.step_finished.connect(self.on_step_finished)
        self.pipeline.progress_changed.connect(self.window.update_progress)
        self.pipeline.predictions_ready.connect(self.on_predictions_ready)
        self.pipeline.review_completed.connect(self.window.apply_review)
        self.pipeline.training_finished.connect(self.window.show_training_result)
        self.pipeline.dataset_updated.connect(self.on_dataset_updated)
        self.pipeline.error_occurred.connect(self.on_pipeline_error)
        self.window.available_steps = self.pipeline.available_steps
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
    def request_step(self, step: AutolabelSequence, approved: dict | None = None) -> None:
        # 작업 중 들어온 요청은 작업 스레드의 이벤트 큐에 넣지 않습니다.
        window = self.window
        seq = AutolabelSequence
        if window.reviewing and step != seq.REVIEW:
            return
        if self.pipeline.prev_step == seq.FINISH and step == seq.IDLE:
            self.start_pipeline()
            self.on_step_finished(seq.IDLE)
            return
        if step not in self.pipeline.available_steps:
            return
        if step == seq.REVIEW and approved is None:
            if window.predictions:
                window.review("start")
                return
            window.log("INFO", "검수할 후보가 없어 기존 확정 데이터로 진행합니다.")
            approved = {}
        images = labels = None
        options = {}
        needs_model = step in (seq.PROMPT_GENERATE, seq.TRAIN, seq.MODEL_GENERATE)
        if needs_model:
            options = dict(weights=window.trained_model_path, project=str(window.project_path),
                           classes=window.class_names.copy(), previous=window.trained_model_info,
                           confidence=window.confidence_slider.value() / 100, iou=window.iou_slider.value() / 100,
                           seed=config.RANDOM_SEED)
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
                    self.create_review_csv(run_dir / "review_results.csv")
                except (OSError, ValueError) as exc:
                    window.log("ERROR", f"작업 폴더 또는 CSV 생성 실패: {exc}")
                    return
                self.run_dir = run_dir
            options["run_dir"] = self.run_dir
            if step == seq.TRAIN:
                options["output_dir"] = self.run_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")

        if step == seq.READY:
            images = window.image_paths.copy()
            labels = {path: boxes.copy() for path, boxes in window.labels.items()}
            options["previous"] = window.trained_model_info
        if step in (seq.PROMPT_GENERATE, seq.MODEL_GENERATE, seq.TRAIN):
            runtime = window.training_modes[window.training_mode_cmb.currentData()].runtime
            options.update(validation_ratio=runtime.validation_ratio, seed=config.RANDOM_SEED)
        if step == seq.REVIEW:
            if window.reviewing:
                try:
                    self.save_review_csv(self.run_dir / "review_results.csv")
                except (OSError, ValueError, csv.Error) as exc:
                    window.log("ERROR", f"검수 CSV 저장 실패: {exc}")
                    return
            runtime = window.training_modes[window.training_mode_cmb.currentData()].runtime
            labels = approved
            options = dict(validation_ratio=runtime.validation_ratio, seed=config.RANDOM_SEED)
            window.review_wgt.setEnabled(False)
            window.image_canvas.setEnabled(False)
            window.prev_image_btn.setEnabled(False)
            window.next_image_btn.setEnabled(False)
        # GUI 스레드가 요청을 예약한 뒤 입력을 잠그므로 중복 클릭이 큐에 쌓이지 않습니다.
        self.pipeline.stop_requested.clear()
        self.pipeline.active_step = step
        self.pipeline.available_steps = set()
        window.available_steps = set()
        window.set_input_controls_enabled(False)
        window.stop_autolabeling_btn.setEnabled(needs_model)
        if needs_model:
            window.work_state_lbl.setText("TRAINING" if step == seq.TRAIN else "AUTO_LABELING")
            window.update_progress(0, 0)
        self._run_step.emit(step, images, labels, options)
        if step == seq.FINISH:
            self.pipeline_thread.wait()
            self.pipeline_thread.deleteLater()
            self.on_step_finished(step)

    def create_review_csv(self, path: Path) -> None:
        """전체 이미지의 상대경로와 빈 박스 정보로 검수 CSV를 생성합니다."""
        image_root = Path(self.window.image_path_le.text().strip()).resolve()
        image_paths = [image.resolve().relative_to(image_root).as_posix()
                       for image in self.window.image_paths]
        fields = ["image_path", "box_id", "class_id", "confidence", "state",
                  "original_x", "original_y", "original_w", "original_h",
                  "final_x", "final_y", "final_w", "final_h"]
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({"image_path": image} for image in image_paths)

    def save_review_csv(self, path: Path) -> None:
        """확정한 이미지의 박스별 검수 결과를 교체하고 다른 이미지 기록은 유지합니다."""
        window = self.window
        root = Path(window.image_path_le.text().strip()).resolve()
        reviewed = {image.resolve().relative_to(root).as_posix(): image
                    for image in window.review_status}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = [row for row in reader if row["image_path"] not in reviewed]
        for relative, image in reviewed.items():
            current = {record.label[0]: record.label for record in window.review_labels[image]}
            records = []
            for box_id, candidate in window.review_candidates[image].items():
                label = current.get(box_id)
                # 추가 후 취소한 박스는 검출 후보도, 최종 추가 라벨도 아닙니다.
                if candidate.confidence is None and label is None:
                    continue
                row = dict(image_path=relative, box_id=box_id,
                           class_id=label[1] if label is not None else candidate.class_id,
                           confidence=candidate.confidence, state=candidate.state)
                if candidate.confidence is not None:
                    row.update(zip(("original_x", "original_y", "original_w", "original_h"), candidate.bbox))
                if label is not None:
                    row.update(zip(("final_x", "final_y", "final_w", "final_h"), label[2]))
                records.append(row)
            rows.extend(records or [{"image_path": relative}])
        temporary = path.with_suffix(".csv.tmp")
        try:
            with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @Slot()
    def stop_pipeline(self) -> None:
        """작업 스레드의 이벤트 큐를 기다리지 않고 안전한 중지 지점에 요청합니다."""
        if self.pipeline.active_step not in (
            AutolabelSequence.PROMPT_GENERATE, AutolabelSequence.MODEL_GENERATE,
            AutolabelSequence.TRAIN,
        ):
            return
        self.pipeline.stop_requested.set()
        self.window.stop_autolabeling_btn.setEnabled(False)
        self.window.stop_autolabeling_btn.setText("중지 중…")
        self.window.log("INFO", "중지 요청 · 현재 처리 완료를 기다립니다.")

    @Slot(int, int)
    def on_dataset_updated(self, version: int, count: int) -> None:
        self.window.dataset_version = version
        self.window.bank_image_count = count
        self.window.log("INFO", f"V{version} · 누적 이미지 {count}장")

    @Slot(int, object)
    def on_predictions_ready(self, image_idx: int, predictions: list) -> None:
        """작업 스레드의 이미지별 후보를 GUI 스레드에서 반영합니다."""
        self.window.set_predictions(predictions, image_idx)

    @Slot(AutolabelSequence)
    def on_step_finished(self, step: AutolabelSequence) -> None:
        if step in (AutolabelSequence.IDLE, AutolabelSequence.READY, AutolabelSequence.FINISH):
            self.run_dir = None
        self.window.stop_autolabeling_btn.setEnabled(False)
        self.window.stop_autolabeling_btn.setText("중지")
        if self.pipeline.stop_requested.is_set():
            self.window.log("INFO", "작업 중지 완료 · 완료된 후보와 저장된 체크포인트는 유지됩니다.")
        self.window.available_steps = self.pipeline.available_steps
        self.window.review_wgt.setEnabled(True)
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
            self.window.update_progress(0, 0)
        if step == AutolabelSequence.TRAIN:
            self.window.find_trained_model()
        else:
            self.window.update_labeling_panel()

    @Slot(str)
    def on_pipeline_error(self, message: str) -> None:
        self.window.log("ERROR", message)
