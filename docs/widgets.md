# MainWindow 위젯 목록

[MainWindow](../src/ui/mainwindow.py)는 [MainUI](../src/ui/main_ui.py)를 상속합니다. 생성자에서 `super().__init__()`이 끝나면 아래 이름으로 위젯에 직접 접근할 수 있습니다. 새 위젯도 `MainUI`에서 `self.이름`으로 만들면 같은 방식으로 사용할 수 있습니다.

```python
# MainWindow 메서드 안에서 사용
self.class_cmb.currentIndexChanged.connect(self._select_class)
threshold = self.confidence_dsb.value()
self.log_message_lbl.setText("검수 준비 완료")
```

클래스 선택 시그널은 생성자에서 이미 연결합니다. 표의 용도는 화면에서 각 위젯이 맡는 역할이며, 일부 버튼의 실행 로직은 아직 구현 전입니다.

## 이름 규칙

- Python 속성은 `self.open_project_btn`, Qt의 `objectName`은 `openProjectBtn`처럼 작성합니다. 이름 끝에는 위젯 타입을 붙입니다.
- [MainUI._set_object_names()](../src/ui/main_ui.py)는 화면 구성이 끝나면 공개 속성 이름에서 Qt 이름을 자동으로 만듭니다. 최상위 창은 `mainWgt`입니다.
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
| `self.open_settings_btn` | `openSettingsBtn` | `QPushButton` | 설정 |
| `self.top_divider_frm` | `topDividerFrm` | `QFrame` | 도구 모음 아래 구분선 |

## 중앙 작업 영역

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.main_spl` | `mainSpl` | `QSplitter` | 좌측 패널, 캔버스, 파일 탐색기 폭 조절 |
| `self.image_canvas` | `imageCanvas` | `ImageCanvas` | 이미지 표시 및 라벨 박스 편집 |
| `self.empty_image_lbl` | `emptyImageLbl` | `QLabel` | 이미지가 없을 때 표시할 안내문 |

## 왼쪽 패널과 라벨링

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.controls_wgt` | `controlsWgt` | `QWidget` | 왼쪽 패널 전체 |
| `self.controls_sa` | `controlsSa` | `QScrollArea` | 설정 영역 스크롤 |
| `self.controls_content_wgt` | `controlsContentWgt` | `QWidget` | 스크롤 영역 내부 컨테이너 |
| `self.labeling_frm` | `labelingFrm` | `QFrame` | 라벨링 영역 |
| `self.toggle_labeling_btn` | `toggleLabelingBtn` | `QPushButton` | 라벨링 영역 접기와 펼치기 |
| `self.labeling_body_wgt` | `labelingBodyWgt` | `QWidget` | 라벨링 설정 본문 |
| `self.class_cmb` | `classCmb` | `QComboBox` | 새 박스에 사용할 클래스 선택 |
| `self.class_info_lbl` | `classInfoLbl` | `QLabel` | 클래스 수와 이름 요약 |

## 초기 라벨 생성과 검수

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.auto_labeling_frm` | `autoLabelingFrm` | `QFrame` | 오토라벨링 영역 |
| `self.toggle_auto_labeling_btn` | `toggleAutoLabelingBtn` | `QPushButton` | 오토라벨링 영역 접기와 펼치기 |
| `self.auto_labeling_body_wgt` | `autoLabelingBodyWgt` | `QWidget` | 오토라벨링 설정 본문 |
| `self.initial_labeling_title_lbl` | `initialLabelingTitleLbl` | `QLabel` | 초기 라벨 생성 단계 제목 |
| `self.backbone_info_lbl` | `backboneInfoLbl` | `QLabel` | 초기 모델과 백본 안내 |
| `self.generate_initial_labels_btn` | `generateInitialLabelsBtn` | `QPushButton` | 초기 라벨 생성 시작 |
| `self.review_pending_lbl` | `reviewPendingLbl` | `QLabel` | 사용자 검수 단계 제목과 대기 수 |
| `self.review_count_lbl` | `reviewCountLbl` | `QLabel` | 검수 처리 건수 |
| `self.review_pgb` | `reviewPgb` | `QProgressBar` | 검수 진행률 |
| `self.start_review_btn` | `startReviewBtn` | `QPushButton` | 검수 시작 |
| `self.review_actions_wgt` | `reviewActionsWgt` | `QWidget` | 검수 결정 버튼 모음 |
| `self.approve_btn` | `approveBtn` | `QPushButton` | 승인 |
| `self.reject_btn` | `rejectBtn` | `QPushButton` | 반려 |
| `self.skip_btn` | `skipBtn` | `QPushButton` | 보류 후 다음 항목으로 이동 |

## 재학습과 오토라벨링 실행

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.retrain_title_lbl` | `retrainTitleLbl` | `QLabel` | 재학습 단계 제목 |
| `self.model_lbl` | `modelLbl` | `QLabel` | 검출 모델 항목명 |
| `self.model_cmb` | `modelCmb` | `QComboBox` | 검출 모델 선택 |
| `self.model_path_lbl` | `modelPathLbl` | `QLabel` | 모델 저장 경로 항목명 |
| `self.model_path_le` | `modelPathLe` | `QLineEdit` | 모델 저장 폴더 경로 |
| `self.browse_model_folder_btn` | `browseModelFolderBtn` | `QPushButton` | 모델 저장 폴더 탐색 |
| `self.start_retrain_btn` | `startRetrainBtn` | `QPushButton` | 재학습 시작 |
| `self.auto_labeling_title_lbl` | `autoLabelingTitleLbl` | `QLabel` | 오토라벨링 단계 제목 |
| `self.confidence_lbl` | `confidenceLbl` | `QLabel` | Confidence 항목명 |
| `self.confidence_dsb` | `confidenceDsb` | `QDoubleSpinBox` | 신뢰도 임계값 |
| `self.iou_lbl` | `iouLbl` | `QLabel` | IoU 항목명 |
| `self.iou_dsb` | `iouDsb` | `QDoubleSpinBox` | IoU 임계값 |
| `self.start_auto_labeling_btn` | `startAutoLabelingBtn` | `QPushButton` | 오토라벨링 시작 |

## 오토라벨링 결과

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
| `self.auto_results_frm` | `autoResultsFrm` | `QFrame` | 결과 패널 |
| `self.auto_results_title_lbl` | `autoResultsTitleLbl` | `QLabel` | 결과 제목 |
| `self.auto_progress_lbl` | `autoProgressLbl` | `QLabel` | 진행률 백분율 텍스트 |
| `self.auto_pgb` | `autoPgb` | `QProgressBar` | 진행률 막대 |
| `self.processed_images_title_lbl` | `processedImagesTitleLbl` | `QLabel` | 처리 이미지 항목명 |
| `self.processed_images_lbl` | `processedImagesLbl` | `QLabel` | 처리한 이미지 수와 전체 이미지 수 |
| `self.generated_labels_title_lbl` | `generatedLabelsTitleLbl` | `QLabel` | 생성 라벨 항목명 |
| `self.generated_labels_lbl` | `generatedLabelsLbl` | `QLabel` | 생성된 라벨 수 |
| `self.pending_labels_title_lbl` | `pendingLabelsTitleLbl` | `QLabel` | 검수 대기 항목명 |
| `self.pending_labels_lbl` | `pendingLabelsLbl` | `QLabel` | 검수를 기다리는 라벨 수 |

## 오른쪽 파일 탐색기

| Python 속성 | Qt objectName | 타입 | 용도 |
| --- | --- | --- | --- |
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
| `self.class_names` | — | `list[str]` | 클래스 이름 목록 |
| `self.files_model` | `filesModel` | `QStandardItemModel` | 파일 탐색기 표의 데이터 모델 |
| `self.fullscreen_sc` | `fullscreenSc` | `QShortcut` | F11 전체 화면 전환 |
| `self.escape_sc` | `escapeSc` | `QShortcut` | Esc 전체 화면 또는 최대화 해제 |
| `self.status_divider_frms` | `statusDivider1Frm` ~ `statusDivider6Frm` | `list[QFrame]` | 상태 표시줄의 세로 구분선 목록 |
