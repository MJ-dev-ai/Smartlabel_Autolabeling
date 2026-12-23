from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from config import config
from src.core.autolabel_pipeline import AutolabelPipeline, AutolabelSequence
from src.core.dataset_bank import ImageRecord
from src.ui.mainwindow import MainWindow


class App(QApplication):
    """GUI 요청을 작업 스레드에 전달하고 실행 결과를 화면에 반영합니다."""

    _run_step = Signal(AutolabelSequence, object, object, object)
    _review_record = Signal(int, object, bool)

    def __init__(self, argv, pipeline_actions=None):
        """라벨링 창을 만들고 사용자 요청·검수 결과·종료 동작을 작업 스레드와 연결합니다."""
        super().__init__(argv)
        self.window = MainWindow()
        self.window.image_canvas.selection_changed.connect(self.sync_overview_selection)
        editor = self.window.image_canvas
        for signal in (editor.label_add_requested, editor.label_delete_requested,
                       editor.label_updated, editor.label_class_changed, editor.labels_changed):
            signal.connect(self.sync_overview_labels)
        self.window.review_region_requested.connect(self.window.review_canvas.highlight_review_region)
        self.window.review_region_requested.connect(editor.fit_region)
        for canvas in (self.window.review_canvas, self.window.image_canvas):
            canvas.grid_size = self.window.grid_size
            self.window.review_mode_changed.connect(
                lambda mode, canvas=canvas: setattr(canvas, "review_mode", mode)
            )
        self.window.installEventFilter(self)
        self._actions = dict(pipeline_actions or {})
        self._shutting_down = False
        self.prompt_weights = config.PET_DINO_WEIGHTS
        self.bert_path = config.PET_DINO_BERT
        self.window.step_requested.connect(self.request_step)
        self.window.inputs_changed.connect(self.on_inputs_changed)
        self.window.stop_autolabeling_btn.clicked.connect(self.request_pipeline_stop)
        self.window.review_submitted.connect(
            lambda: self.request_step(AutolabelSequence.REVIEW, finish_review=True),
        )
        self.window.review_changed.connect(self.on_review_changed)
        self.aboutToQuit.connect(self.shutdown)
        self.start_pipeline()
        self.on_inputs_changed()
        self.window.update_labeling_panel()

    @Slot(list)
    def sync_overview_labels(self, labels: list) -> None:
        """편집 캔버스에서 바뀐 박스 목록을 열린 검수 화면에 반영합니다."""
        self.window.update_image_info(len(labels))
        if not self.window.review_canvas.isHidden():
            self.window.review_canvas.display_labels(labels)

    @Slot(list)
    def sync_overview_selection(self, label_ids: list[int]) -> None:
        """편집 캔버스의 선택 목록으로 검수 캔버스의 강조 표시를 갱신합니다."""
        canvas = self.window.review_canvas
        canvas._selected_label_ids = list(label_ids)
        canvas._update_selection_markers()

    def start_pipeline(self) -> None:
        """오토라벨링 작업 객체와 전용 스레드를 생성하고 GUI와 결과 시그널을 연결합니다."""
        self.run_dir: Path | None = None
        self.completed_step = AutolabelSequence.IDLE
        self.pending_step: AutolabelSequence | None = None
        self.step_failed = False
        self.pipeline_thread = QThread(self)
        self.pipeline = AutolabelPipeline(self._actions)
        self.pipeline.moveToThread(self.pipeline_thread)
        self.pipeline_thread.finished.connect(self.pipeline.deleteLater)
        self._run_step.connect(self.pipeline.run)
        self._review_record.connect(self.pipeline.update_review_record)
        self.pipeline.step_finished.connect(self.on_step_finished)
        self.pipeline.progress_changed.connect(self.window.update_progress)
        self.pipeline.predictions_ready.connect(self.window.set_predictions)
        self.pipeline.review_completed.connect(self.window.finish_review)
        self.pipeline.training_finished.connect(self.window.show_training_result)
        self.pipeline.full_labels_ready.connect(self.window.apply_full_labels)
        self.pipeline.full_labeling_finished.connect(self.window.show_full_labeling_result)
        self.pipeline.dataset_updated.connect(self.on_dataset_updated)
        self.pipeline.error_occurred.connect(self.on_pipeline_error)
        self.window.available_steps = frozenset(self.pipeline.available_steps)
        self.pipeline_thread.start()

    def eventFilter(self, watched, event):
        """오토라벨링 작업이 실행 중이면 창 닫기를 막고 완료 후 종료하도록 안내합니다."""
        return super().eventFilter(watched, event)

    @Slot()
    def shutdown(self) -> None:
        """앱 종료 시 작업에 중지를 요청하고 FINISH를 예약한 뒤 자원 정리와 스레드 종료를 기다립니다."""
        if self._shutting_down:
            return
        self._shutting_down = True
        if self.pipeline_thread is None:
            return
        # Qt 종료 경로에서는 UI의 요청 제한을 거치지 않고 작업 뒤에 FINISH를 예약합니다.
        self.pipeline.stop_requested.set()
        if self.pipeline_thread.isRunning():
            self._run_step.emit(AutolabelSequence.FINISH, None, None, {})
            self.pipeline_thread.wait()
            self.pipeline_thread.deleteLater()
            self.pipeline_thread = None

    @Slot(AutolabelSequence)
    def request_step(self, step: AutolabelSequence, finish_review: bool = False) -> None:
        # 작업 중 들어온 요청은 작업 스레드의 이벤트 큐에 넣지 않습니다.
        """버튼에서 요청한 작업의 입력과 옵션을 모아 파이프라인에 실행을 요청합니다.

        실행 중이거나 허용되지 않은 단계는 접수하지 않습니다. 필요한 선택 팝업을
        표시하고 입력을 잠근 뒤 이미지·라벨·옵션을 작업 스레드로 전달합니다."""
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
        if step == seq.PROMPT_GENERATE:
            window.prediction_source = "pet_dino"
        elif step in (seq.MODEL_GENERATE, seq.FULL_LABELING):
            window.prediction_source = "rtdetr"
        images = labels = None
        options = {}
        needs_model = step in (seq.PROMPT_GENERATE, seq.TRAIN, seq.MODEL_GENERATE)
        if needs_model:
            options = dict(weights=window.trained_model_path, project=str(window.project_path),
                           classes=window.class_names.copy(),
                           confidence=window.confidence_slider.value() / 100, iou=window.iou_slider.value() / 100)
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
                labels = {path: boxes.copy() for path, boxes in window.labels.items()
                          if path not in window.auto_labeled_images}
            if step == seq.TRAIN:
                options["selection"] = dict(
                    mode=window.training_mode_cmb.currentData(),
                    model_size=window.model_cmb.currentData(),
                    imgsz=window.image_size_cmb.currentData(),
                    classes=window.class_names.copy(),
                )
                if window.trained_model_path and window.trained_size != options["selection"]["model_size"]:
                    options["weights"] = None

            if self.run_dir is None:
                run_dir = config.RUNS / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
                try:
                    run_dir.mkdir(parents=True, exist_ok=False)
                except (OSError, ValueError) as exc:
                    window.autolabel_status_lbl.setText(f"오토라벨링 작업 폴더 생성 실패 · {exc}")
                    window.log("ERROR", f"작업 폴더 생성 실패: {exc}")
                    return
                self.run_dir = run_dir
            options["run_dir"] = self.run_dir
            options["review_csv"] = self.run_dir / "review_results.csv"
            options["image_root"] = Path(window.image_path_le.text().strip()).resolve()
            if step == seq.TRAIN:
                options["output_dir"] = self.run_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")

        if step == seq.FULL_LABELING:
            dialog = QMessageBox(window)
            dialog.setWindowTitle("라벨링 종료")
            dialog.setText("나머지 전체 이미지를 자동 라벨링한 뒤 검수할까요?")
            dialog.setInformativeText(
                "기존 확정 라벨은 유지합니다. 현재 Confidence와 IoU를 적용하며, "
                "결과는 저장 버튼으로 저장합니다."
            )
            review_btn = dialog.addButton("전체 검수", QMessageBox.AcceptRole)
            skip_btn = dialog.addButton("검수 없이 완료", QMessageBox.ActionRole)
            dialog.addButton("취소", QMessageBox.RejectRole)
            dialog.exec()
            if dialog.clickedButton() not in (review_btn, skip_btn):
                return
            window.final_review = dialog.clickedButton() == review_btn
            images = window.image_paths.copy()
            labels = {path: boxes.copy() for path, boxes in window.labels.items()
                      if path not in window.auto_labeled_images}
            options = dict(weights=window.trained_model_path, classes=window.class_names.copy(),
                           confidence=window.confidence_slider.value() / 100,
                           iou=window.iou_slider.value() / 100, review=window.final_review)
            needs_model = True
            window.image_canvas.setEnabled(False)
        if step == seq.READY:
            images = window.image_paths.copy()
            labels = {path: boxes.copy() for path, boxes in window.labels.items()
                          if path not in window.auto_labeled_images}
        if step in (seq.PROMPT_GENERATE, seq.MODEL_GENERATE, seq.TRAIN, seq.FULL_LABELING):
            runtime = window.training_modes[window.training_mode_cmb.currentData()].runtime
            options.update(validation_ratio=runtime.validation_ratio, seed=config.RANDOM_SEED)
        if step == seq.REVIEW:
            runtime = window.training_modes[window.training_mode_cmb.currentData()].runtime
            options = dict(validation_ratio=runtime.validation_ratio, seed=config.RANDOM_SEED)
            options["finalize"] = window.final_review
            if window.reviewing and not window.final_review:
                root = Path(window.image_path_le.text().strip()).resolve()
                options["review_csv"] = self.run_dir / "review_results.csv"
                options["review_rows"] = window.build_review_csv_rows(root)
            window.review_wgt.setEnabled(False)
            window.files_tv.setEnabled(False)
            window.image_canvas.setEnabled(False)
            window.prev_image_btn.setEnabled(False)
            window.next_image_btn.setEnabled(False)
        # GUI 스레드가 요청을 예약한 뒤 입력을 잠그므로 중복 클릭이 큐에 쌓이지 않습니다.
        self.pipeline.stop_requested.clear()
        self.pending_step = step
        self.step_failed = False
        status = {
            seq.READY: "참조 라벨로 오토라벨링을 준비하는 중입니다.",
            seq.PROMPT_GENERATE: "초기 라벨 후보를 생성하는 중입니다.",
            seq.REVIEW: "검수 결과를 반영하는 중입니다.",
            seq.TRAIN: "검출 모델을 학습하는 중입니다.",
            seq.MODEL_GENERATE: "학습한 모델로 라벨 후보를 생성하는 중입니다.",
            seq.FULL_LABELING: "남은 이미지 전체를 자동 라벨링하는 중입니다.",
            seq.FINISH: "오토라벨링을 종료합니다.",
        }.get(step)
        if status:
            window.autolabel_status_lbl.setText(status)
        window.available_steps = frozenset()
        window.set_input_controls_enabled(False)
        window.update_labeling_panel()
        window.stop_autolabeling_btn.setEnabled(needs_model)
        if needs_model:
            window.work_state_lbl.setText("TRAINING" if step == seq.TRAIN else "AUTO_LABELING")
            window.processed_images_title_lbl.setText("학습 Epoch" if step == seq.TRAIN else "처리 이미지")
            window.update_progress(0, 0)
        self._run_step.emit(step, images, labels, options)
        if step == seq.FINISH:
            self.pipeline_thread.wait()
            self.pipeline_thread.deleteLater()
            self.pipeline_thread = None
            self.on_step_finished(step, frozenset())

    @Slot()
    def request_pipeline_stop(self) -> None:
        """현재 후보 생성·전체 라벨링·학습 작업에 중지 요청을 보내고 중지 버튼을 잠급니다."""
        if self.pending_step not in (
            AutolabelSequence.PROMPT_GENERATE, AutolabelSequence.MODEL_GENERATE,
            AutolabelSequence.TRAIN, AutolabelSequence.FULL_LABELING,
        ):
            return
        self.pipeline.stop_requested.set()
        self.window.stop_autolabeling_btn.setEnabled(False)
        self.window.stop_autolabeling_btn.setText("중지 중…")
        self.window.autolabel_status_lbl.setText("중지 요청 · 현재 작업이 끝나기를 기다리는 중입니다.")
        self.window.log("INFO", "중지 요청 · 현재 처리 완료를 기다립니다.")

    @Slot(int, object)
    def on_review_changed(self, image_idx: int, labels: list | None) -> None:
        """승인 라벨 또는 승인 철회를 ImageRecord로 만들어 Bank 작업 스레드에 전달합니다."""
        record = ImageRecord(
            image_path=self.window.image_paths[image_idx],
            labels=labels.copy() if labels is not None else [],
            is_normal=labels == [],
        )
        self._review_record.emit(image_idx, record, labels is not None)

    @Slot(int, int)
    def on_dataset_updated(self, version: int, count: int) -> None:
        """Bank에서 받은 데이터셋 버전과 확정 이미지 수를 창에 반영하고 로그에 표시합니다."""
        self.window.dataset_version = version
        self.window.bank_image_count = count
        self.window.log("INFO", f"V{version} · 누적 이미지 {count}장")

    @Slot(AutolabelSequence, object)
    def on_step_finished(self, step: AutolabelSequence, available_steps: frozenset) -> None:
        """작업 종료 후 실행 가능 버튼과 입력을 복원하고, 전체 검수를 선택했으면 검수 화면을 엽니다."""
        finished = self.pending_step
        self.pending_step = None
        self.completed_step = step
        if finished in (AutolabelSequence.IDLE, AutolabelSequence.FINISH):
            self.run_dir = None
        self.window.stop_autolabeling_btn.setEnabled(False)
        self.window.stop_autolabeling_btn.setText("중지")
        if self.pipeline.stop_requested.is_set():
            self.window.autolabel_status_lbl.setText("오토라벨링 작업을 중지했습니다.")
            self.window.log("INFO", "작업 중지 완료 · 완료된 후보와 저장된 체크포인트는 유지됩니다.")
        elif finished is not None and not self.step_failed:
            seq = AutolabelSequence
            if finished in (seq.PROMPT_GENERATE, seq.MODEL_GENERATE):
                status = f"후보 생성 완료 · 검수 대기 {self.window.prediction_count:,}개"
            else:
                status = {
                    seq.IDLE: ("오토라벨링 대기 · 참조 라벨을 준비해 주세요."
                               if self.window.image_paths else "이미지 폴더를 열어주세요."),
                    seq.READY: "오토라벨링 준비 완료",
                    seq.REVIEW: "검수 결과 반영 완료",
                    seq.TRAIN: "검출 모델 학습 완료",
                    seq.FULL_LABELING: "전체 이미지 자동 라벨링 완료",
                    seq.FINISH: "오토라벨링 종료",
                }.get(finished)
            if status:
                self.window.autolabel_status_lbl.setText(status)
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
        if finished != AutolabelSequence.FULL_LABELING and step in (AutolabelSequence.IDLE, AutolabelSequence.FINISH):
            self.window.processed_images_title_lbl.setText("처리 이미지")
            self.window.update_progress(0, 0)
        if finished == step == AutolabelSequence.TRAIN:
            self.window.select_trained_model()
        else:
            self.window.update_labeling_panel()
        if finished == AutolabelSequence.FULL_LABELING:
            self.window.update_navigation()
            if self.window.final_review and self.window.predictions:
                self.window.review("start")
            else:
                self.window.final_review = False
        elif step == AutolabelSequence.IDLE:
            self.on_inputs_changed()

    @Slot()
    def on_inputs_changed(self) -> None:
        """프로젝트·이미지·참조 라벨이 준비되고 READY 실행이 가능하면 Bank 초기화를 요청합니다."""
        window = self.window
        if (self.pending_step is None and AutolabelSequence.READY in window.available_steps
                and window.project_path is not None and window.image_paths
                and window.reference_count > 0):
            self.request_step(AutolabelSequence.READY)

    @Slot(str)
    def on_pipeline_error(self, message: str) -> None:
        """작업 스레드에서 받은 오류 메시지를 앱의 오류 로그에 표시합니다."""
        self.step_failed = True
        self.window.autolabel_status_lbl.setText(f"오토라벨링 실패 · {message}")
        self.window.log("ERROR", message)
