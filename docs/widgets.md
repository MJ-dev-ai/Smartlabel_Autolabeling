# MainWindow 위젯 목록

[MainWindow](../src/ui/mainwindow.py)는 [MainUI](../src/ui/main_ui.py)를 상속합니다. 생성자에서 `super().__init__()`이 끝나면 아래 이름으로 위젯에 직접 접근할 수 있습니다. 새 위젯도 `MainUI`에서 `self.이름`으로 만들면 같은 방식으로 사용할 수 있습니다.

```python
# MainWindow 메서드 안에서 사용
# 클래스 선택 연결은 connect_ui()에 이미 있습니다.
class_id = self.class_cmb.currentIndex()
self.log_message_lbl.setText("검수 준비 완료")
```

클래스 선택 시그널은 `connect_ui()`에서 `image_canvas.set_drawing_class`에 연결합니다. 표의 용도는 화면에서 각 위젯이 맡는 역할이며, 일부 버튼의 실행 로직은 아직 구현 전입니다.

## 프로젝트별 콤보박스

[stl_config.yml](../config/projects/stl_config.yml)의 `combos`에서 검출 모델, 학습 모드, 입력 해상도를 지정합니다. 각 항목의 `options` 순서대로 표시하고 `default` 값을 선택합니다. 표시명을 따로 지정할 때는 선택값을 키로, 표시명을 값으로 작성합니다.

프로젝트를 열 때 `RTDETRConfig.from_selection()`으로 모드·모델·해상도 조합을 확인합니다.
Fast는 S, Default는 M, Accurate는 L로 자동 설정하며 검출 모델 콤보박스는 비활성화합니다. 모델 설정은
`externals/RT-DETRv4/configs/defaults.yml`에 모드별 YAML을 병합합니다.

App은 실행 시점에 화면 값을 복사해 [AutolabelPipeline과 RTDETRv4](rtdetr_api.md)에 전달합니다.
추론 시 처리 이미지와 후보 개수, 학습 시 Epoch 진행률을 표시합니다.
검수 시작 버튼은 후보가 있는 이미지의 검수 모드로 전환합니다. 이미지 승인 즉시 App이 ImageRecord로 변환해 Bank에 반영합니다. 검수 완료는 CSV 저장과 분할·버전 확정을 수행합니다. 일반 편집 라벨은 파일 저장 경로를 사용합니다. 후보가 없는 이미지는 자동으로 정상 확정하지 않습니다. 초기 후보는 전체의 2% 목표에서 부족한 수, 이후 추론은 시작 대화상자의 비율(기본 3%)만큼 Bank의 미확정 이미지에서 선택합니다.

## 상태와 자원의 소유권

- App은 GUI 스레드에서 요청 접수(`pending_step`)와 완료 상태 스냅샷(`completed_step`)을 관리합니다. 중복 요청은 큐에 넣기 전에 차단합니다.
- Pipeline은 작업 스레드에서 실행 상태·허용 단계·Bank를 소유합니다. 완료 시 `step_finished(step, frozenset(available_steps))`로 스냅샷을 전달합니다. App은 실행 중 Pipeline의 상태 필드를 직접 읽거나 쓰지 않습니다. 취소 Event만 스레드 간 공유합니다.
- Window의 `available_steps`, `dataset_version`, `bank_image_count`는 작업 결과를 표시하는 값입니다. 화면 갱신 함수는 상태 전이를 요청하지 않습니다. 초기 입력 변경 사건은 App의 `on_inputs_changed()`로 연결합니다.
- 검수 후보는 이미지 인덱스로 보관하고 해당 이미지 결과만 교체합니다. Canvas는 박스 ID 발급을 소유하며 Window는 `reserve_label_ids()`로 삭제된 후보 ID를 예약합니다.
- 모델 객체는 가중치 로드와 학습 자원 정리를 소유합니다. Pipeline은 모델의 optimizer·EMA·scheduler 필드를 직접 변경하지 않습니다.

## 이름 규칙

- Python 속성은 `self.open_project_btn`, Qt의 `objectName`은 `openProjectBtn`처럼 작성합니다. 이름 끝에는 위젯 타입을 붙입니다.
- [MainUI](../src/ui/main_ui.py)는 화면 구성이 끝나면 공개 속성 이름에서 Qt 이름을 자동으로 만듭니다. 최상위 창은 `mainWgt`입니다.
- 버튼은 `btn`, 라벨은 `lbl`, 콤보 박스는 `cmb`, 한 줄 입력창은 `le`, 실수 입력창은 `dsb`, 진행률 막대는 `pgb`를 씁니다.
- 프레임은 `frm`, 일반 위젯은 `wgt`, 스크롤 영역은 `sa`, 분할 창은 `spl`, 표는 `tv`, 단축키는 `sc`를 씁니다. 사용자 정의 캔버스는 `canvas`, 표 데이터 모델은 `model`을 씁니다.

## 상단 도구 모음

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.app_logo_lbl` | `appLogoLbl` | `QLabel` | 앱 로고 |
| `self.open_project_btn` | `openProjectBtn` | `QPushButton` | 프로젝트 열기 |
| `self.open_image_folder_btn` | `openImageFolderBtn` | `QPushButton` | 이미지 폴더 선택 |
| `self.open_label_folder_btn` | `openLabelFolderBtn` | `QPushButton` | 라벨 폴더 선택 |
| `self.save_labels_btn` | `saveLabelsBtn` | `QPushButton` | 라벨 저장 |
| `self.prev_image_btn` | `prevImageBtn` | `QPushButton` | 이전 이미지 |
| `self.image_position_lbl` | `imagePositionLbl` | `QLabel` | 현재 이미지 번호와 전체 이미지 수 |
| `self.next_image_btn` | `nextImageBtn` | `QPushButton` | 다음 이미지 |
| `self.zoom_out_btn` | `zoomOutBtn` | `QPushButton` | 축소 |
| `self.zoom_level_lbl` | `zoomLevelLbl` | `QLabel` | 현재 확대율 |
| `self.zoom_in_btn` | `zoomInBtn` | `QPushButton` | 확대 |
| `self.fit_image_btn` | `fitImageBtn` | `QPushButton` | 이미지 전체를 화면에 맞추기 |
| `self.open_settings_btn` | `openSettingsBtn` | `QPushButton` | 설정 버튼 (현재 연결된 동작 없음) |
| `self.top_divider_frm` | `topDividerFrm` | `QFrame` | 도구 모음 아래 구분선 |

## 중앙 작업 영역

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.main_spl` | `mainSpl` | `QSplitter` | 좌측 패널, 캔버스, 파일 탐색기 폭 조절 |
| `self.image_canvas` | `imageCanvas` | `ImageCanvas` | 이미지 표시 및 라벨 박스 편집 |
| `self.empty_image_lbl` | `emptyImageLbl` | `QLabel` | 이미지가 없을 때 표시할 안내문 |

중앙 `canvas_wgt` 안에 기존 캔버스와 검수 조작부가 배치됩니다. 검수 중에도 오른쪽 라벨링 영역은 사용할 수 있습니다. 파일 열기·저장·재검색·학습 설정·IoU는 잠그며 Confidence는 현재 이미지의 박스 표시만 갱신합니다. 파일 탐색기는 활성화하고 콤보박스를 ‘검수 이미지’로 고정해 검수 대상과 후보 라벨 수를 표시합니다. 목록 클릭으로 검수 이미지를 선택하며 편집·confidence 변경 시 현재 행의 표시 후보 수와 클래스별 수를 갱신합니다. 다른 이미지의 수는 해당 이미지를 열 때 새 confidence 기준으로 갱신합니다. 검수 종료 후 기존 검색어와 필터를 복원합니다.

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.canvas_wgt` | `canvasWgt` | `QWidget` | 캔버스와 검수 조작부 컨테이너 |
| `self.review_wgt` | `reviewWgt` | `QWidget` | 검수 중에만 표시하는 조작부 |
| `self.review_status_lbl` | `reviewStatusLbl` | `QLabel` | 이미지 위치와 승인·거절·미검수 수 |
| `self.review_approve_btn` | `reviewApproveBtn` | `QPushButton` | 현재 이미지 승인 record를 Bank로 전달하고 다음 미검수 이미지로 이동 |
| `self.review_reject_btn` | `reviewRejectBtn` | `QPushButton` | 현재 이미지 거절 후 다음 미검수 이미지로 이동 |
| `self.review_finish_btn` | `reviewFinishBtn` | `QPushButton` | 확정한 이미지의 CSV 저장 및 Bank 분할·버전 확정 |

이전·다음은 기존 버튼과 `move_image()`를 사용합니다. ↑/↓와 Page Up/Page Down으로도 이동합니다. 검수 중에는 검수 대상 목록, 일반 모드에서는 파일 필터 결과를 기준으로 이동합니다.

## 왼쪽 패널

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.controls_wgt` | `controlsWgt` | `QWidget` | 왼쪽 패널 전체 |
| `self.controls_sa` | `controlsSa` | `QScrollArea` | 설정 영역 스크롤 |
| `self.controls_content_wgt` | `controlsContentWgt` | `QWidget` | 스크롤 영역 내부 컨테이너 |

## 오토라벨링 실행과 검수

`config.RUNS` (`output/runs/`)에서 현재 프로젝트 경로와 클래스 목록이 일치하는 최근 학습 결과를 찾습니다. 정상 종료 후 생성된 `detector.json`과 가중치가 모두 있어야 해당 RT-DETRv4 모델을 표시합니다. 그 전에는 PET-DINO를 표시합니다. 학습 설정에서 다음에 학습할 모델을 바꿔도 현재 후보 생성 모델은 유지됩니다.

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.auto_labeling_frm` | `autoLabelingFrm` | `QFrame` | 오토라벨링 영역 |
| `self.toggle_auto_labeling_btn` | `toggleAutoLabelingBtn` | `QPushButton` | 오토라벨링 영역 접기와 펼치기 |
| `self.auto_labeling_body_wgt` | `autoLabelingBodyWgt` | `QWidget` | 오토라벨링 실행 본문 |
| `self.generation_model_lbl` | `generationModelLbl` | `QLabel` | 프로젝트에서 자동 선택한 후보 생성 모델 |
| `self.generation_hint_lbl` | `generationHintLbl` | `QLabel` | 미라벨 이미지 수 또는 다음 작업 |
| `self.generate_initial_labels_btn` | `generateInitialLabelsBtn` | `QPushButton` | 참조 박스 수 표시 및 PET-DINO 초기 후보 생성 |
| `self.review_hint_lbl` | `reviewHintLbl` | `QLabel` | 검수 대기 수 |
| `self.training_hint_lbl` | `trainingHintLbl` | `QLabel` | 학습 대상 이미지와 라벨 수 |
| `self.start_review_btn` | `startReviewBtn` | `QPushButton` | 검수 시작 |
| `self.start_retrain_btn` | `startRetrainBtn` | `QPushButton` | 학습 시작 |
| `self.start_auto_labeling_btn` | `startAutoLabelingBtn` | `QPushButton` | 학습 모델로 라벨 후보 생성 |

## 오토라벨링 설정

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.filter_frm` | `filterFrm` | `QFrame` | 라벨 후보 필터 |
| `self.toggle_filter_btn` | `toggleFilterBtn` | `QPushButton` | 후보 필터 접기와 펼치기 |
| `self.filter_body_wgt` | `filterBodyWgt` | `QWidget` | Confidence 및 IoU |
| `self.auto_settings_frm` | `autoSettingsFrm` | `QFrame` | 학습 설정 영역 |
| `self.toggle_auto_settings_btn` | `toggleAutoSettingsBtn` | `QPushButton` | 설정 접기와 펼치기 |
| `self.auto_settings_body_wgt` | `autoSettingsBodyWgt` | `QWidget` | 설정 본문 |
| `self.model_lbl` | `modelLbl` | `QLabel` | 검출 모델 항목명 |
| `self.model_cmb` | `modelCmb` | `QComboBox` | 학습 모드에 따른 RT-DETRv4 크기 표시 (직접 선택 비활성화) |
| `self.training_mode_cmb` | `trainingModeCmb` | `QComboBox` | 학습 모드 (Default/Fast/Accurate, 설정 오류가 있는 항목은 비활성화) |
| `self.image_size_cmb` | `imageSizeCmb` | `QComboBox` | 학습 및 검증 입력 해상도 |
| `self.model_path_lbl` | `modelPathLbl` | `QLabel` | 작업 저장 경로 항목명 |
| `self.model_path_le` | `modelPathLe` | `QLineEdit` | 고정 작업 저장 경로 표시 (읽기 전용) |
| `self.confidence_lbl` | `confidenceLbl` | `QLabel` | Confidence 항목명 |
| `self.confidence_slider` | `confidenceSlider` | `QSlider` | 신뢰도 조절 (0~100) |
| `self.confidence_value_lbl` | `confidenceValueLbl` | `QLabel` | 신뢰도 표시 (0.00~1.00) |
| `self.iou_lbl` | `iouLbl` | `QLabel` | IoU 항목명 |
| `self.iou_slider` | `iouSlider` | `QSlider` | IoU 조절 (0~100) |
| `self.iou_value_lbl` | `iouValueLbl` | `QLabel` | IoU 표시 (0.00~1.00) |

## 오토라벨링 결과

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.auto_results_frm` | `autoResultsFrm` | `QFrame` | 결과 패널 |
| `self.auto_results_title_lbl` | `autoResultsTitleLbl` | `QLabel` | 결과 제목 |
| `self.auto_progress_lbl` | `autoProgressLbl` | `QLabel` | 진행률 백분율 텍스트 |
| `self.auto_pgb` | `autoPgb` | `QProgressBar` | 진행률 막대 |
| `self.processed_images_title_lbl` | `processedImagesTitleLbl` | `QLabel` | 처리 이미지 항목명 |
| `self.processed_images_lbl` | `processedImagesLbl` | `QLabel` | 이번 추론의 처리 수/대상 수 또는 학습 epoch 진행률 |
| `self.generated_labels_title_lbl` | `generatedLabelsTitleLbl` | `QLabel` | 생성 라벨 항목명 |
| `self.generated_labels_lbl` | `generatedLabelsLbl` | `QLabel` | 생성된 라벨 수 |
| `self.pending_labels_title_lbl` | `pendingLabelsTitleLbl` | `QLabel` | 검수 대기 항목명 |
| `self.pending_labels_lbl` | `pendingLabelsLbl` | `QLabel` | 검수를 기다리는 라벨 수 |

결과 박스 아래 `stop_autolabeling_btn` (`stopAutolabelingBtn`, `QPushButton`)으로 생성·학습 중지를 요청합니다. 현재 이미지 또는 학습 배치 처리 후 중단하며, 중지 요청 후 버튼은 `중지 중…`으로 바뀝니다.

## 오른쪽 라벨링과 파일 탐색기

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.right_panel_wgt` | `rightPanelWgt` | `QWidget` | 오른쪽 패널 전체 |
| `self.labeling_frm` | `labelingFrm` | `QFrame` | 라벨링 영역 |
| `self.toggle_labeling_btn` | `toggleLabelingBtn` | `QPushButton` | 라벨링 영역 접기와 펼치기 |
| `self.labeling_body_wgt` | `labelingBodyWgt` | `QWidget` | 라벨링 설정 본문 |
| `self.class_cmb` | `classCmb` | `QComboBox` | 새 박스에 사용할 클래스 선택 |
| `self.class_info_lbl` | `classInfoLbl` | `QLabel` | 클래스 수와 이름 요약 |
| `self.cnr_filter_frm` | `cnrFilterFrm` | `QFrame` | CNR 필터 UI 영역 |
| `self.toggle_cnr_filter_btn` | `toggleCnrFilterBtn` | `QPushButton` | CNR 필터 영역 접기와 펼치기 |
| `self.cnr_filter_body_wgt` | `cnrFilterBodyWgt` | `QWidget` | CNR 필터 옵션 본문 |
| `self.cnr_filter_chk` | `cnrFilterChk` | `QCheckBox` | CNR 필터 사용 표시 |
| `self.cnr_mode_cmb` | `cnrModeCmb` | `QComboBox` | 픽셀 컬러맵 또는 이상 픽셀 표시 방식 |
| `self.cnr_sensitivity_spin` | `cnrSensitivitySpin` | `QDoubleSpinBox` | CNR 민감도 입력 |
| `self.cnr_margin_spin` | `cnrMarginSpin` | `QDoubleSpinBox` | 배경 링 두께 입력 |
| `self.explorer_frm` | `explorerFrm` | `QFrame` | 파일 탐색기 영역 |
| `self.toggle_explorer_btn` | `toggleExplorerBtn` | `QPushButton` | 파일 탐색기 접기와 펼치기 |
| `self.explorer_body_wgt` | `explorerBodyWgt` | `QWidget` | 파일 탐색기 본문 |
| `self.explorer_image_folder_btn` | `explorerImageFolderBtn` | `QPushButton` | 상단 이미지 폴더 버튼과 연결된 버튼 |
| `self.explorer_label_folder_btn` | `explorerLabelFolderBtn` | `QPushButton` | 상단 라벨 폴더 버튼과 연결된 버튼 |
| `self.image_path_le` | `imagePathLe` | `QLineEdit` | 선택한 이미지 폴더 경로 |
| `self.label_path_le` | `labelPathLe` | `QLineEdit` | 선택한 라벨 폴더 경로 |
| `self.file_search_le` | `fileSearchLe` | `QLineEdit` | 파일명 검색어 입력 |
| `self.file_filter_cmb` | `fileFilterCmb` | `QComboBox` | 라벨 유무 또는 클래스 필터 선택 |
| `self.files_tv` | `filesTv` | `QTableView` | 이미지별 라벨 현황 표 |
| `self.file_totals_lbl` | `fileTotalsLbl` | `QLabel` | 표시 이미지 수와 전체 라벨 수 요약 |
| `self.rescan_files_btn` | `rescanFilesBtn` | `QPushButton` | 파일 재검색 |
| `self.export_format_cmb` | `exportFormatCmb` | `QComboBox` | 라벨 로드·내보내기 형식 선택 |
| `self.export_btn` | `exportBtn` | `QPushButton` | 선택 형식으로 라벨 내보내기 |

이미지 폴더는 선택 폴더부터 하위 2단계까지 탐색합니다. YOLO/VOC는 이미지와 같은 상대경로의 TXT/XML 라벨을 연결하고, COCO/MOT는 선택한 단일 JSON/TXT 파일을 전체 이미지에 분배합니다. 모든 형식은 UI에 동일한 픽셀 XYWH 라벨 구조로 전달하며, `track_ids`는 MOT 로드 결과에만 존재합니다.

## 검수 완료 신호와 기록

`review_approve_btn` → `MainWindow.review("approve")` → `review_changed(image_idx, labels)` → `App.on_review_changed()` → `ImageRecord` → `Pipeline.update_review_record()` → `Bank.records[image_idx]` 교체 순서로 승인 즉시 반영합니다. Bank 변경은 작업 스레드에서 수행합니다. 승인 철회는 같은 경로로 미확정 record를 전달합니다.

`review_finish_btn` → `review_submitted()` → `App.request_step(REVIEW, finish_review=True)`는 승인 라벨을 다시 전달하지 않습니다. `MainWindow.build_review_csv_rows()`가 검수 결과의 독립 스냅샷을 만들고 Pipeline이 작업 스레드에서 `label_io.save_review_csv()`로 저장합니다. 전체 파일을 메모리에 적재하지 않고 임시 파일로 교체한 뒤 Bank의 분할·버전을 확정하고 일반 모드로 돌아갑니다. CSV 저장 실패 시 이미 승인한 record와 검수 화면을 유지하여 완료를 재시도합니다. 일반 모드의 `labels`, `saved_labels`, `modified_images`는 검수 승인으로 변경하지 않습니다.

`review_labels`는 현재 편집된 라벨과 원래 confidence를, `review_candidates`는 삭제된 후보를 포함한 원본 후보와 state를 보관합니다. 승인 후 편집하거나 표시 대상이 달라지면 재승인이 필요합니다. Ctrl+Z/Y로 편집 결과를 복원하면 원본과 다시 비교해 상태를 갱신합니다. CSV 필드는 [README](../README.md#작업-폴더와-검수-csv)를 참고하세요.

## 하단 상태 표시줄

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.status_bar_frm` | `statusBarFrm` | `QFrame` | 상태 표시줄 전체 |
| `self.work_state_lbl` | `workStateLbl` | `StatusLabel` | 현재 작업 상태 |
| `self.log_message_lbl` | `logMessageLbl` | `QLabel` | 안내 및 로그 메시지 |
| `self.project_name_lbl` | `projectNameLbl` | `QLabel` | 프로젝트 이름 |
| `self.image_summary_lbl` | `imageSummaryLbl` | `QLabel` | 이미지와 미저장 항목 요약 |
| `self.image_size_lbl` | `imageSizeLbl` | `QLabel` | 이미지 너비와 높이 |
| `self.cursor_position_lbl` | `cursorPositionLbl` | `QLabel` | 마우스 포인터의 이미지 좌표 |
| `self.zoom_status_lbl` | `zoomStatusLbl` | `QLabel` | 현재 확대율 |

## 관련 데이터, 단축키와 구분선 목록

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.files_model` | `filesModel` | `QStandardItemModel` | 파일 탐색기 표의 데이터 모델 |
| `self.fullscreen_sc` | `fullscreenSc` | `QShortcut` | F11 전체 화면 전환 |
| `self.escape_sc` | `escapeSc` | `QShortcut` | Esc 전체 화면 또는 최대화 해제 |
| `self.status_divider_frms` | `statusDivider1Frm` ~ `statusDivider6Frm` | `list[QFrame]` | 상태 표시줄의 세로 구분선 목록 |


### 파이프라인 상태와 자원 수명

`run()`은 작업 성공·중지·실패에 따라 완료 단계를 결정한 뒤 다음 실행 가능 단계를 계산합니다. 실패한 작업을 완료 단계로 올리지 않습니다. 초기화와 종료(`IDLE`, `FINISH`)에서 Bank·후보·모델을 정리합니다.

PET-DINO는 초기 후보 생성과 검수 동안 유지하며, RT-DETR 작업으로 전환할 때 해제합니다. RT-DETR는 구조가 호환되면 재사용하고, 실제 학습 시작 후 실패하거나 중지되면 다음 작업에 사용하지 않도록 해제합니다.

이미지 선택 함수는 Bank나 후보를 초기화하지 않습니다. Bank의 난수 시드는 새 이미지 작업을 준비할 때 초기화하고, 회차별 선택에서는 난수 상태를 이어 사용합니다. READY 이후 수정한 수동 라벨은 기존 V0 Bank에 반영합니다. 후보·승인 목록은 새 후보 생성 회차를 시작할 때 비웁니다.

작업 실패 시 기존 run 경로를 유지합니다. 앱이 작업 도중 종료되면 중지를 요청하고 작업 뒤에 FINISH를 예약해 자원을 정리한 후 스레드 종료를 기다립니다.


### 이미지 표시와 편집 상태

Window는 일반 라벨, 저장 기준, 실행 취소·다시 실행 이력과 자동 생성 여부를 관리합니다. Canvas는 그 라벨을 표시하고 드래그 중인 박스만 임시로 변경하며, 편집 완료 시 전체 라벨을 Window에 전달합니다. Canvas의 클래스 ID는 `_label_items`에서만 관리합니다.

`display_image()`는 이미지 파일을 읽고 화면에 맞춥니다. 같은 이미지에서 실행 취소·재실행하거나 검수 모드로 전환할 때는 `display_labels()`로 박스만 교체해 배율을 유지합니다. `clear_image()`는 이미지가 없는 화면으로 돌아갈 때 사용합니다. 드래그 중 Canvas가 비활성화되거나 선택 박스가 숨겨지면 미완료 변경을 취소합니다.

검수 Confidence는 회차 시작 값으로 이미지별 초기화한 뒤 각 이미지의 변경값을 유지합니다. 일반 라벨을 확정하면 후보 오버레이를 숨기고, 실행 취소로 미라벨 상태가 되면 후보를 다시 표시합니다. 로그 출력은 현재 작업 단계를 변경하지 않습니다.


전체 라벨링도 기존 후보 생성 루프를 사용하며 `generation_ratio=1.0`으로 미확정 이미지 전체를 선택합니다. 기존 확정 이미지는 검출하지 않습니다. 검수를 생략하면 이번 검출 결과를 모두 승인하고 기존 검수 완료 처리로 Bank의 분할·버전을 확정합니다. 중지·실패 시 처리한 미저장 라벨은 유지하되 전체 승인은 수행하지 않습니다. 파일 기록은 저장 버튼에서 수행합니다.
