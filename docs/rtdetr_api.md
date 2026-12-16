# RTDETRv4 실행 API

`RTDETRConfig`는 설정만, `RTDETRv4(nn.Module)`는 모델과 실행 객체를 관리합니다.
`AutolabelPipeline`은 같은 검출기로 학습·검증·검출을 순차 실행합니다.
UI의 직접 학습 연결은 끊어진 상태이며 학습 버튼도 비활성 상태입니다.

## 설정과 데이터

```python
from pathlib import Path
from src.core.dataset_bank import DatasetBank
from src.model.rtdetr.build_config import RTDETRConfig
from src.model.rtdetr.rtdetr import RTDETRv4

cfg = RTDETRConfig.from_selection('fast', 'S', 640, classes=['Scratch', 'Dent'])
# Default는 S/M/L, Fast는 S, Accurate는 L을 선택합니다.
# 필요한 직접 수정은 모드 선택 이후, 모델 생성 전에 수행합니다.
cfg.scheduler.total_epochs = 20
cfg.runtime.output_dir = Path('output/round_1')
bank = DatasetBank(image_paths, labels)  # labels: Path -> [(id, class_id, (x,y,w,h))]
cfg.runtime.dataset_version = bank.create_version(
    labels, validation_ratio=cfg.runtime.validation_ratio, seed=cfg.runtime.seed,
)
detector = RTDETRv4(cfg, bank=bank, device='cuda:0')
```

`RTDETRConfig()` 생성 시에는 파일을 읽거나 설정을 빌드하지 않습니다.
다음처럼 사용할 빌드 함수를 명시적으로 호출합니다.

```python
cfg = RTDETRConfig()
cfg.build_default_config()  # 기본 설정 전체 생성
# 또는 cfg.build_fast_config() / cfg.build_accurate_config()
```

Fast·Accurate는 먼저 `build_default_config()`를 실행하고 모드 YAML의 모델·증류
필드만 수정합니다. 각 빌드 호출은 이전 설정을 초기화하고 기본 YAML을 다시 읽습니다.
공통 fine-tuning YAML은 `build_fast_config(finetuning_yaml)`처럼 전달합니다.
기본값 → 추가 YAML → 모드의 모델·증류 필드 순서로 적용되므로 해당 필드를
직접 조정하려면 모드 빌드가 끝난 뒤 수정합니다.
S/M/L 설정은 fast.yml, medium.yml, accurate.yml에 모았습니다.
Teacher는 기본 DINOv3 ViT-B/16이며 증류 관련 계수는 모델별 YAML을 따릅니다.

생성자는 Config를 복사합니다. 생성 후 구조·클래스 수·해상도를 바꾸려면 새 검출기를
만듭니다. 생성자와 fit에는 mode 인자가 없으므로 설정을 다시 덮어쓰지 않습니다.

Bank 버전은 분할 인덱스만 보관하고 라벨은 최신 값을 사용합니다.
로더 생성 시 라벨 스냅샷을 복사합니다. 새 확정 이미지 경로도 create_version에서 등록합니다.
`dataset_version=None`이면 첫 로더 생성 시 현재 버전을 고정합니다.
외부 COCO JSON 경로 대신 Bank에서 검증 정답을 메모리로 구성합니다.

## 모델 호출

- `detector(tensor)`: 같은 device/dtype의 RGB BCHW [0,1] 입력에서 원시 출력을 반환합니다.
- `detector.predict(pil_image, confidence=.5)`: PIL 이미지 또는 목록을 받아 원본 픽셀
  XYXY boxes, labels, scores CPU Tensor 목록을 반환합니다. 기존 train/eval 모드를 복원합니다.
- `detector.fit()`: Config의 전체 epoch까지 학습합니다. 반복 호출은 마지막 완료 epoch 다음부터 실행합니다.
- `detector.val()`: 검증 손실, COCO AP, 정밀도·재현율을 반환합니다.

검증·검출은 EMA가 있으면 기본적으로 사용하며 use_ema=False로 Student를 선택합니다.
Teacher는 항상 eval 상태이고 Optimizer와 EMA에는 Student만 포함합니다.
한 인스턴스의 작업은 동시에 실행하지 않습니다.

## 파이프라인

```python
from src.core.autolabel_pipeline import AutolabelPipeline, AutolabelSequence as Step

pipeline = AutolabelPipeline(detector=detector)
pipeline.set_inputs(reference_count=2, trainable_count=10, pending_count=0, has_model=True)
pipeline.set_prediction_inputs([(record_index, image_path)])
pipeline.start()
pipeline.step_changed.emit(Step.INITIALIZE)
# step_finished(INITIALIZE)로 READY를 확인한 뒤 하나씩 요청합니다.
# pipeline.step_changed.emit(Step.TRAIN)          -> detector.fit()
# pipeline.step_changed.emit(Step.EVAL)           -> detector.val()
# pipeline.step_changed.emit(Step.MODEL_GENERATE) -> detector.predict()
# pipeline.step_changed.emit(Step.FINISH)         -> 취소 요청 후 종료
```

training_progress, evaluation_ready, predictions_ready 신호를 UI에서 받습니다.
검출 결과는 전달받은 이미지 인덱스를 유지하고 XYWH로 변환하며 PENDING 상태입니다.
자동으로 정답에 반영하지 않습니다. 검수 후 확정 라벨로 Bank 버전을 만들고,
READY 상태에서 다음 회차를 준비합니다.

```python
version = bank.create_version(confirmed_labels, validation_ratio=cfg.runtime.validation_ratio)
detector.start_training_round(version, output_dir=Path('output/round_2'))
# set_inputs를 갱신한 뒤 TRAIN 요청
```

새 회차는 Student·Teacher·Bank를 유지하고 Optimizer·Scheduler·EMA·로더·epoch를 초기화합니다.
output_dir 미지정 시 새 회차 파일은 저장하지 않습니다.
검수 중에는 set_inputs 갱신 후 review_finished를 보내 READY로 돌아옵니다.
PROMPT_GENERATE와 검수 결과의 Bank 반영은 호출 측 작업입니다.
actions에 지정한 콜백은 내장 작업보다 우선하므로 직접 실행과 중복 등록하지 않습니다.

## 저장·취소·재개

학습은 last.pth, AP 기준 best.pth, 주기별 checkpointNNNN.pth를 저장합니다.
설정, Student/EMA, Optimizer, Scaler, 증류 가중치, epoch, 난수 상태와 데이터 식별값을
포함합니다. Teacher와 Bank 자체는 별도 준비해야 합니다.

```python
checkpoint = Path('output/round_1/last.pth')
detector = RTDETRv4.from_checkpoint(checkpoint, bank=bank, device='cuda:0')
detector.fit(resume=checkpoint)
```

재개 시 설정·배치 수뿐 아니라 이미지 내용·경로·라벨·분할도 비교합니다.
검증 중 취소는 fit 재호출 시 해당 epoch의 검증부터 다시 실행합니다.
배치 중 취소는 체크포인트 재개 또는 명시적 새 회차가 필요합니다.
미완료 상태 저장은 거부하고 파일 저장은 임시 파일을 완성한 뒤 교체합니다.
다중 worker 증강의 내부 상태는 저장하지 않으므로 그 경우 비트 단위 동일 결과는 보장하지 않습니다.
외부 가중치는 같은 구조의 Config로 생성 후 load_weights를 사용합니다.

## 테스트

```powershell
python -m pip install -r requirements-dev.txt
$env:QT_QPA_PLATFORM='offscreen'
python -m pytest -q
```

CPU 작은 입력에서 실제 학습·검증·저장·재개와 두 회차 재사용을 검사합니다.
CUDA AMP와 실제 Teacher 가중치를 사용하는 전체 학습은 별도 실행 검증이 필요합니다.
