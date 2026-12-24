# RTDETRv4 실행 API

`RTDETRConfig`는 설정만, `RTDETRv4(nn.Module)`는 모델과 실행 객체를 관리합니다.
`AutolabelPipeline`이 DatasetBank를 관리합니다. 첫 후보 생성 또는 학습을 실행할 때는 모델을 만들지 않습니다.
App은 실행 요청 시 GUI 선택값을 복사합니다. Pipeline의 `prepare_model()`이 작업 스레드에서 필요한 모델을 준비하고, `run()`에서 `predict()`와 `fit()`을 직접 호출합니다. 검증은 `fit()` 내부의 설정된 주기에 수행합니다.

첫 후보 생성 또는 학습을 실행할 때 전체 이미지와 사용자 라벨을 Bank의 V0로 등록합니다. 검수 완료 시 Bank가 이미지별 상태를 확인해 승인된 라벨을 병합하고 분할과 버전을 확정합니다. 일반 모드의 파일 편집·저장은 Bank에 동기화하지 않습니다. TRAIN 요청 시 해당 버전의 학습·검증 데이터와 정수 버전을 전달합니다.
학습을 재시도해도 다음 검수 완료 전까지 데이터 버전은 유지됩니다.

## 설정과 데이터

```python
from pathlib import Path
from src.core.dataset_bank import DatasetBank
from src.core.build_config import RTDETRConfig
from src.model.rtdetr.rtdetr import RTDETRv4

cfg = RTDETRConfig.from_selection('fast', 'S', 640, classes=['Scratch', 'Dent'])
# Default는 S/M/L, Fast는 S, Accurate는 L을 선택합니다.
# 필요한 직접 수정은 모드 선택 이후, 모델 생성 전에 수행합니다.
cfg.scheduler.total_epochs = 20
cfg.runtime.output_dir = Path('output/round_1')
detector = RTDETRv4(cfg, device='cuda:0')

# Pipeline이 담당하는 데이터 준비를 단독 실행 예제로 표시합니다.
records = {path: ("승인", labels[path]) if path in labels else ("미검수", []) for path in image_paths}
bank = DatasetBank(records, validation_ratio=cfg.runtime.validation_ratio, seed=cfg.runtime.seed)
version = bank.current_version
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

## 앱의 학습량 조절

`RTDETRConfig`를 직접 생성하는 API와 달리, 앱의 TRAIN 준비에서는 누적 학습 이미지 전체를 사용하면서 다음 값을 조절합니다.

- `drop_last=False`로 마지막 작은 배치도 사용합니다.
- epoch는 `min(100, max(1, ceil(400 / 학습 배치 수)))`입니다.
- 학습률·증강 스케줄의 epoch 전환 지점은 새 길이에 비례해 조절합니다.
- 이전 학습 결과를 선택하면 기본 LR과 명시된 그룹별 LR에 0.25를 곱합니다. 회차마다 직전 LR을 다시 줄이지 않습니다.
- 이전 학습 결과 선택 시 `reuse_for_training(config, weights)`가 모델 구조·클래스·Teacher 설정을 비교하여 재사용 여부를 결정합니다. `start_training_round()`가 학습 상태를 초기화합니다. 사전 학습·직접 선택·무작위 초기화 선택은 기존 detector가 있어도 새 모델로 적용합니다.

이미지 샘플링은 후보 추론에만 적용합니다. 초기 목표는 전체 이미지의 2%, 이후 RT-DETR 추론은 시작 시 선택한 비율(기본 3%)이며 Bank에 확정된 이미지는 제외합니다. seed 42로 초기화한 난수 생성기를 회차 간 유지합니다. 이 정책은 `config/config.py`에서 관리합니다.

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

앱은 첫 모델 작업 시 `config.RUNS` (`output/runs/`) 아래에 `run_날짜_시간_마이크로초` 폴더를 만들고, 한 오토라벨링 작업 동안 유지합니다. 학습 결과는 그 아래 `run_학습시간_v{데이터셋 버전}`에 저장합니다. 검수 CSV는 바깥 run에 두며 [README의 저장 형식](../README.md#작업-폴더와-검수-csv)을 따릅니다.

현재 회차의 검증 점수가 개선되면 `best_v{버전}.pth`를 갱신합니다. 이전 회차 모델을 같은 검증 데이터로 다시 평가해 비교하는 기능은 없습니다. 학습 완료 후 이번 회차의 best를 기존 모델에 적용합니다. 기존 detector는 `prepare_inference(weights)`로 선택한 EMA 또는 Student 가중치를 적용하고 학습 자원을 정리합니다. 경로·수정 시각·크기가 같은 가중치가 이미 적용되어 있으면 재로드하지 않습니다. 학습·다른 가중치 로드 시 이 상태를 무효화합니다. detector가 없으면 `from_checkpoint()`로 생성합니다.

완료된 회차의 `detector.json`에는 프로젝트·클래스·모델 크기, 현재 회차의 score/best_score, 데이터셋 버전, train/val 경로, 가중치 상대경로를 기록합니다. 가중치 경로는 UI에서 선택한 모델 저장 루트 기준입니다. 새 실행의 Bank는 현재 초기 라벨로 V0부터 시작합니다. 이전 완료 모델은 가중치 선택에만 사용하며 저장된 데이터셋 버전을 복원하지 않습니다.

기본 검증 주기는 10 epoch, 체크포인트 주기는 5 epoch이며 마지막 epoch에는 둘 다 수행합니다. `last.pth`는 최근 저장 시점의 상태입니다. 주기별 파일은 `checkpointNNNN.pth`로, 번호는 0부터 시작하는 epoch 인덱스입니다. 같은 시점의 상태는 한 번 직렬화한 파일을 복사해 저장합니다. 검증하지 않은 epoch의 history에는 `val=None`이 들어갑니다.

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

앱의 중지 버튼은 현재 이미지 또는 학습 배치 처리가 끝나는 지점에서 중단합니다. 중지한 회차의 생성 후보는 폐기합니다. 이미 저장된 학습 체크포인트는 유지합니다. 앱에서 다시 학습하면 새 회차를 시작하며, 위 `fit(resume=...)` 예시는 직접 API를 사용하는 재개 방법입니다.

## 테스트

```powershell
python -m pip install pytest
$env:QT_QPA_PLATFORM='offscreen'
python -m pytest -q
```

테스트 파일이 있는 개발 작업 환경에서 실행합니다. `tests/`는 gitignore 대상이므로 저장소 체크아웃에 포함되지 않을 수 있습니다. 작은 입력의 학습·검증·저장·재개 및 검수 흐름 검증과 실제 데이터의 성능 평가는 구분합니다.
