# RTDETRv4 실행 API

`RTDETRConfig`는 설정만, `RTDETRv4(nn.Module)`는 모델과 실행 객체를 관리합니다.
`AutolabelPipeline`이 DatasetBank를 관리합니다. READY에서는 모델을 만들지 않습니다.
App은 실행 요청 시 GUI 선택값을 복사합니다. ModelLoader가 작업 스레드에서 모델을 생성하면
Pipeline이 그 인스턴스의 `predict()`, `val()`, `fit()`을 직접 호출합니다.

초기 추론 시 Pipeline은 이미지 경로와 라벨로 Bank를 구성합니다. 검수 완료 시 확정 라벨로
새 버전을 만들고, TRAIN 요청 시 해당 버전의 학습·검증 데이터와 정수 버전을 전달합니다.
학습을 재시도해도 다음 검수 완료 전까지 데이터 버전은 유지됩니다.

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
detector = RTDETRv4(cfg, device='cuda:0')

# Pipeline이 담당하는 데이터 준비를 단독 실행 예제로 표시합니다.
bank = DatasetBank(image_paths, labels)
version = bank.create_version(
    labels, validation_ratio=cfg.runtime.validation_ratio, seed=cfg.runtime.seed,
)
detector.start_training_round(
    dataset_version=version,
    train_dataset=bank.build_dataset('train', version=version),
    val_dataset=bank.build_dataset('val', version=version),
    output_dir=cfg.runtime.output_dir,
)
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
`build_dataset()`이 라벨 스냅샷을 복사합니다. 새 확정 이미지 경로도 create_version에서 등록합니다.
검출기는 전달받은 데이터에 모델별 변환을 적용하고 검증 정답을 메모리로 구성합니다.

## 모델 호출

- `detector(tensor)`: 같은 device/dtype의 RGB BCHW [0,1] 입력에서 원시 출력을 반환합니다.
- `detector.predict(pil_image, confidence=.5)`: PIL 이미지 또는 목록을 받아 원본 픽셀
  XYXY boxes, labels, scores CPU Tensor 목록을 반환합니다. 기존 train/eval 모드를 복원합니다.
- `detector.fit()`: Config의 전체 epoch까지 학습합니다. 반복 호출은 마지막 완료 epoch 다음부터 실행합니다.
- `detector.val()`: 검증 손실, COCO AP, 정밀도·재현율을 반환합니다.

검증·검출은 EMA가 있으면 기본적으로 사용하며 use_ema=False로 Student를 선택합니다.
Teacher는 항상 eval 상태이고 Optimizer와 EMA에는 Student만 포함합니다.
한 인스턴스의 작업은 동시에 실행하지 않습니다.

## 저장·취소·재개

앱은 학습 요청마다 모델 저장 폴더에 `run_날짜_시간_마이크로초` 폴더를 만듭니다.
이전 선택 모델이 있으면 이번 검증 데이터로 다시 평가합니다. 신규 모델의 최고 mAP@50:95가
더 높을 때만 교체하며 동점이면 이전 모델을 유지합니다. 완료된 회차의 `detector.json`에는
선택된 가중치의 상대 경로, 모델 크기, 두 점수, 버전과 학습·검증 이미지 경로를 기록합니다.
다음 실행에서 이 기록으로 분할을 복원하며 라벨은 현재 파일과 화면의 확정값을 사용합니다.

학습은 마지막 상태를 `last.pth`에, AP 기준 최고 가중치를 학습 데이터셋 버전별로
`best_v{버전}.pth`에 저장합니다. 같은 폴더에서 V2와 V3를 학습하면
`best_v2.pth`와 `best_v3.pth`가 각각 남습니다. 주기별 저장 파일은 `checkpointNNNN.pth`입니다.
설정, Student/EMA, Optimizer, Scaler, 증류 가중치, epoch, 난수 상태와 데이터 식별값을
포함합니다. Teacher와 Bank 자체는 별도 준비해야 합니다.

```python
checkpoint = Path('output/round_1/last.pth')
detector = RTDETRv4.from_checkpoint(checkpoint, device='cuda:0')
version = detector.config.runtime.dataset_version
detector.start_training_round(
    dataset_version=version,
    train_dataset=bank.build_dataset('train', version=version),
    val_dataset=bank.build_dataset('val', version=version),
    output_dir=detector.config.runtime.output_dir,
)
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
