# Human In the Loop Autolabeling

산업용 검사 이미지에서 결함 후보를 찾고, 작업자가 검수한 라벨로 검출 모델을 반복 학습하는 오토라벨링 도구입니다. **PET-DINO**에 소수의 라벨링 예시를 제공해 초기 후보를 만들고, 검수한 데이터로 **RT-DETRv4**를 학습해 다음 이미지의 결함 위치와 종류를 예측합니다.

> **개발 현황** · 초기 후보 생성, 학습·검증·추론을 작업 스레드에 연결했습니다. **검수 시작**에서 후보가 있는 이미지를 편집·승인·거절하고, **검수 완료**에서 승인한 이미지만 Bank의 새 버전에 추가합니다. 후보가 없는 이미지는 자동으로 정상 처리하지 않습니다.

## 1. 오토라벨링 개요

### 수동 라벨링의 부담

산업용 이미지에서 미세한 흠집이나 모양이 일정하지 않은 찍힘을 구분하려면 작업자의 판단이 필요합니다. 이미지가 늘어날수록 결함을 찾고 박스를 그리는 시간이 학습 데이터 구축 속도를 좌우합니다. [Extreme Clicking for Efficient Object Annotation](https://research.google/pubs/extreme-clicking-for-efficient-object-annotation/)에서 인용한 ILSVRC 사례에서는 고품질 박스 하나를 수동으로 만드는 데 약 35초가 걸렸습니다.

이 프로젝트에서는 모델이 먼저 결함 후보를 제시하고 작업자가 위치와 종류를 확인합니다. 빠진 결함은 직접 추가하고, 잘못 검출한 영역은 제거합니다. 이렇게 검수한 결과를 다음 학습에 활용합니다.

### 오토라벨링 기술과 적용 방향

| 과제 | 접근법 | 활용 방법 |
| --- | --- | --- |
| 초기 라벨 생성 | 텍스트 프롬프트 · Zero-shot | Grounding DINO 등에 검출 대상의 이름이나 특징을 입력해 후보를 찾습니다. |
| 초기 라벨 생성 | 시각적 프롬프트 · Few-shot | 말로 설명하기 어려운 결함은 소수의 라벨링 예시를 제시해 유사한 객체를 찾습니다. |
| 라벨 확장 | 특징 매칭 · 라벨 전파 | 사전 학습 모델의 특징을 직접 비교하거나, 유사한 샘플을 그래프로 연결해 라벨을 전파합니다. |
| 품질 관리 | 다중 모델 검증 · 불확실성 기반 검수 | 검출·분할 결과를 교차 확인하고 신뢰도가 낮거나 모델 간 판단이 다른 사례를 먼저 검수합니다. |
| 모델 학습 | 파운데이션 모델을 활용한 초기 데이터 구축 · Human-in-the-loop | 범용 모델의 예측을 사용자가 검수하고, 그 결과로 현장에 특화된 검출 모델을 반복 학습합니다. |
| 모델 고도화 | 준지도 학습 · 지속 학습 | 검수한 정답과 자동 생성한 의사 라벨을 함께 활용하거나, 새 결함을 학습할 때 이전 사례를 다시 학습합니다. |
| 산업용 결함 검출 | 이상 탐지 · 고해상도 분석 | 정상 패턴과 다른 영역을 찾고, 이미지 분할 처리나 다중 해상도 분석으로 작은 결함의 특징을 보존합니다. |

### 알고리즘 선정

초기 후보 생성에는 **PET-DINO의 시각적 프롬프트 검출**을 사용합니다. 작업자가 참조 이미지에 결함 박스와 클래스를 지정하면, 이를 예시로 다른 이미지의 후보를 찾습니다. 현재는 라벨이 있는 모든 참조 이미지의 박스를 특징으로 추출하고 클래스별로 집계해, 대상 이미지 추론에서 재사용합니다.

검수 데이터가 쌓이면 **RT-DETRv4**로 결함 위치와 클래스를 함께 예측합니다. 이후 검수에서 수정한 박스와 새로 발견한 결함을 학습 데이터에 반영합니다.

```mermaid
flowchart TD
    A[참조 이미지와 결함 박스 등록] --> B[PET-DINO 시각적 프롬프트 검출]
    B --> C[초기 박스 후보 생성]
    C --> D[사용자 검수 및 클래스 지정]
    D --> E[검수 완료 데이터로 RT-DETRv4 학습]
    E --> F[검증 세트로 성능 평가]
    F --> G[배포용 가중치 저장]
    F --> H[다음 이미지의 박스와 클래스 예측]
    H --> D
```

## 2. 오토라벨링 구현 계획

목표는 **소수의 수동 라벨 → 초기 후보 → 검수된 데이터 → 현장용 검출 모델**로 이어지는 반복 작업을 하나의 화면에서 수행하는 것입니다. 모델의 출력은 검수 대기 후보로 보관하고, 작업자가 확인한 이미지와 라벨만 다음 학습에 반영합니다. 아래는 완성할 작업 흐름이며, 현재 구현 범위와 후속 작업은 마지막 표에 구분했습니다.

### 1단계 · 프로젝트와 참조 데이터 준비

프로젝트별 클래스 목록을 확정하고 검사 이미지와 기존 YOLO 라벨을 불러옵니다. 작업자는 대표 결함이 있는 이미지를 골라 박스와 클래스를 지정합니다. [STL 설정 예시](config/projects/stl_config.yml)의 클래스는 Scratch와 Dent입니다.

참조 데이터, 검수 대기 후보, 학습에 사용할 확정 라벨을 구분해 관리합니다. 라벨 파일이 없는 이미지는 미라벨 상태로, 작업자가 정상임을 확인한 이미지는 빈 라벨로 기록합니다. **모델이 아무것도 검출하지 않았다는 이유만으로 정상 이미지로 확정하지 않습니다.**

### 2단계 · PET-DINO로 초기 후보 생성

참조 이미지와 결함 박스를 PET-DINO에 전달하고, 선택한 미라벨 이미지에서 위치·클래스·신뢰도를 얻습니다. 초기 확정 목표는 전체 이미지의 2%이며 PET-DINO는 기존 확정분을 뺀 부족분만 생성 대상으로 선택합니다. 이후 RT-DETR은 회차마다 전체 이미지의 3%를 남은 미라벨 이미지에서 선택합니다. 개수는 올림하고 남은 이미지 수로 제한합니다. 난수 생성기는 seed 42로 초기화하고 회차마다 이미지 인덱스를 샘플링하며 선택된 이미지만 추론합니다. 이미지마다 작업 스레드가 후보와 진행률을 보내며, App을 거쳐 캔버스에 점선 후보 박스를 표시합니다. 결과는 원본 이미지 좌표로 표시하고 기존 확정 라벨과 분리해 검수 대기열에 넣습니다.

참조 이미지 수에는 생성 대상의 회차 제한을 적용하지 않습니다. 모든 참조의 특징을 한 번 준비하고, 생성 대상에 재사용합니다. 빈 라벨의 정상 이미지는 시각적 박스 프롬프트에서 제외하며, 고해상도 타일 추론은 후속 작업입니다. 신뢰도 기준은 검수할 후보를 추리는 데 사용하며, 자동 승인 기준으로 사용하지 않습니다.

### 3단계 · 후보 검수와 정답 확정

검수 시작 시 이번 생성에서 confidence 기준을 통과한 후보가 있는 이미지만 표시합니다. 작업자는 기존 캔버스에서 박스를 추가·수정·삭제하고 이미지 전체를 승인하거나 거절합니다. 모든 박스를 삭제한 뒤 승인하면 정상 이미지로 확정합니다. 후보가 없는 이미지는 자동으로 정상 처리하지 않습니다.

검수 중에는 좌우 패널과 파일 열기·저장을 잠그고 기존 이전/다음 버튼으로 검수 이미지 사이를 이동합니다. 캔버스 하단의 승인·거절 버튼은 다음 미검수 이미지로 이동하며, 검수 완료는 중간에도 가능합니다. 임시 편집과 승인 상태는 메모리에 보관하며 승인 후 다시 편집하면 재승인이 필요합니다. 앱 종료 후 검수 재개와 불확실성 기반 정렬은 아직 지원하지 않습니다.

### 4단계 · 데이터셋 갱신과 RT-DETRv4 학습

사용자가 제공한 라벨 이미지를 DatasetBank의 V0로 등록합니다. 생성 결과는 후보로만 유지하고, 검수 완료 시 App을 통해 승인된 이미지의 라벨만 기존 확정 데이터에 추가해 V1, V2로 누적합니다. 거절·미검수 이미지는 포함하지 않으며 승인분이 없으면 버전 번호를 유지합니다. 기존 이미지의 분할을 유지하고 학습 시작 시 사용할 이미지와 라벨 스냅샷을 고정합니다.

학습 화면에서 모델 크기, 입력 해상도, 시작 가중치와 저장 위치를 선택합니다. 현재 설정은 Default에서 S/M/L 선택을 허용하고, Fast는 S, Accurate는 L로 정해집니다. 에포크·배치 크기 등 실제 실행값은 선택한 설정에서 읽어 실행 전에 보여주도록 연결합니다.

이전 작업의 **중단 지점 재개**와 새 라벨을 반영하는 **다음 학습 회차**를 구분합니다. 재개에는 동일한 데이터와 실행 상태를 사용하고, 새 회차에는 갱신된 데이터를 적용합니다. 체크포인트와 사용한 데이터·설정을 함께 식별할 수 있어야 합니다.

학습 중 검증은 10epoch마다, 체크포인트는 5epoch마다 실행하며 마지막 epoch에는 둘 다 실행합니다. Best 가중치는 검증 점수가 개선된 경우 갱신합니다. CUDA AMP 사용 시 Student·Teacher·검증 forward에 적용하고, warm-up은 설정값과 전체 학습 iteration의 5% 중 작은 값으로 제한합니다. 같은 시점의 체크포인트는 한 번 직렬화한 스냅샷을 복사해 저장합니다.

학습에는 bank의 검수 완료 누적 데이터 전체를 기존 train/val 분할로 사용하며 이미지 샘플링을 적용하지 않습니다. 마지막 작은 학습 배치도 유지합니다. epoch는 `min(100, max(1, ceil(400 / 학습 배치 수)))`로 계산합니다. 학습률과 증강 스케줄의 epoch 전환 시점도 새 길이에 비례해 조정합니다. 첫 학습은 기본 LR을 사용하며, 기존 detector 또는 이전 학습 가중치로 재학습하면 기본 LR의 1/4에서 시작합니다. 매 회차 이전 LR에서 다시 1/4로 줄이지 않습니다. 비율·업데이트 목표·최대 epoch·재학습 LR 배율은 `config/config.py`에서 관리합니다.

### 5단계 · 검증 후 다음 이미지에 적용

검증 세트에서 AP와 정밀도·재현율을 확인하고, 클래스별 누락과 오검출 사례를 함께 검토합니다. 비교할 때는 검증 이미지뿐 아니라 정답 라벨도 동일해야 하므로, 검증 정답이 바뀐 회차는 이전 점수와 구분해 기록합니다.

작업자가 사용할 모델을 선택하면 남은 미라벨 이미지의 후보 생성에 RT-DETRv4를 적용합니다. 새 예측도 같은 검수 과정을 거치며, 수정한 라벨로 다음 회차를 학습합니다. 모든 대상 이미지의 검수를 마치거나 작업자가 중단할 때까지 이 과정을 반복합니다.

```mermaid
%%{init: {"sequence": {"actorMargin": 24, "width": 110, "height": 40, "diagramMarginX": 24, "diagramMarginY": 8, "boxMargin": 18, "boxTextMargin": 4, "messageMargin": 16, "mirrorActors": false, "wrap": true}}}%%
sequenceDiagram
    actor User as 작업자
    participant App as 라벨링 앱
    participant Prompt as PET-DINO
    participant Bank as DatasetBank
    participant Det as RT-DETRv4
    User->>App: 참조·대상 이미지 등록<br/>박스·클래스 지정
    App->>Prompt: 참조 이미지·박스·클래스<br/>검출 대상 이미지 전달
    activate Prompt
    Prompt-->>App: 후보 박스·클래스·신뢰도 반환
    deactivate Prompt
    App-->>User: 검수 대기 후보 표시
    loop 검수 → 학습 → 재검출
        User->>App: 후보 수정·누락 추가<br/>정상 확인·검수 완료
        App->>Bank: 검수 완료 라벨 전달<br/>데이터셋 갱신 요청
        activate Bank
        Bank-->>App: 데이터셋 버전 반환
        deactivate Bank
        App->>Det: 데이터셋 버전·학습 설정 전달<br/>학습·검증 요청
        activate Det
        Det->>Bank: 지정 버전의 학습·검증 데이터 요청
        activate Bank
        Bank-->>Det: 학습·검증 데이터 반환
        deactivate Bank
        Det-->>App: 검증 지표·체크포인트 경로 반환
        deactivate Det
        App-->>User: 회차별 비교 결과 표시
        User->>App: 적용할 모델 선택
        App->>Det: 선택 모델·미라벨 이미지 전달<br/>검출 요청
        activate Det
        Det-->>App: 새 후보 박스·클래스·신뢰도 반환
        deactivate Det
        App-->>User: 다음 검수 대상 표시
    end
```

### 구현 순서와 완료 기준

| 순서 | 현재 기반 | 남은 작업 | 완료 기준 |
| --- | --- | --- | --- |
| 1. 초기 후보 표시 | PET-DINO 추론, 후보 좌표와 개수 집계 | 참조 이미지 직접 선택, 검수 화면에 후보 박스 표시 | 선택한 이미지에서 후보를 확인하고 기존 정답을 보존할 수 있음 |
| 2. 검수 결과 확정 | 후보 상태 타입, 라벨 편집·저장 | 검수 대기열, 이미지별 완료 상태, 확정 라벨 반영 | 미검수·반려 후보가 학습에 섞이지 않고 정상 이미지도 명시적으로 확정됨 |
| 3. 학습 실행 연결 | 검수 완료 후 학습·검증·체크포인트 저장, 진행률과 오류 표시 | 검수 화면 연결, 중지·재개 UI | 화면에서 학습을 실행하고 결과를 확인하며 실패 후 다시 시작할 수 있음 |
| 4. 반복 학습 연결 | 검증 점수 비교, 모델 선택, 다음 후보 생성, 회차별 결과 기록 | 검수 화면에서 반복 흐름 확인 | 초기 검수부터 재학습·재검수까지 두 회차를 연속 수행할 수 있음 |
| 5. 검수 효율 개선 | 기본 순환 연결 후 진행 | 우선순위 정렬, 여러 참조 이미지 활용, 타일 추론 | 동일 데이터에서 누락률과 이미지당 검수 시간을 비교할 수 있음 |

먼저 소규모 데이터로 전체 순환을 연결하고, 저장 후 재시작·추론 실패·학습 중지 시에도 확정 라벨과 완료된 체크포인트를 유지하는지 확인합니다. 이후 실제 검사 이미지에서 검출 품질과 검수 시간을 측정합니다.

## 3. 오토라벨링 앱

### 화면 실행

Windows x64에서 Python 3.13을 기준으로 프로젝트 루트에서 실행합니다. GUI와 프로젝트 설정 파일을 읽는 데 PySide6와 PyYAML이 필요합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "PySide6>=6.6,<7" "PyYAML>=6,<7"
.\.venv\Scripts\python.exe run.py
```

### PET-DINO · RT-DETRv4 공용 환경

현재 Windows에서 실행 확인한 조합은 **Python 3.11 · PyTorch 2.1.0+cu121 ·
TorchVision 0.16.0+cu121 · MMCV 2.1.0 · NumPy 1.26.4**입니다.
[requirements-petdino.txt](requirements-petdino.txt)에 공용 의존성과 공식 MMCV
wheel 주소를 고정했습니다. `accelerate`도 고정해 설치 중 PyTorch가 교체되는 것을 막습니다.

```powershell
conda create -n petdino python=3.11 -y
conda activate petdino
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate
conda activate petdino
python -m pip install -r requirements-petdino.txt
python -m pip check
python -c "import torch, mmcv; from mmcv.ops import MultiScaleDeformableAttention; print(torch.__version__, torch.version.cuda, mmcv.__version__)"
python run.py
```

이미 만든 `petdino` 환경은 활성화한 뒤 `python run.py`로 실행합니다.
기존 `requirements.txt`는 Python 3.13·PyTorch 2.8 계열이므로 이 환경에 덮어 설치하지
않습니다. PET-DINO의 수정된 `mmdet`은 `externals/PET-DINO`에서 사용하며 별도의
PyPI `mmdet`은 설치하지 않습니다. `mmcv-lite`로 대체할 수 없습니다.

RT-DETRv4 기본 학습은 DINOv3 teacher도 사용합니다. Teacher 가중치는 현재 설정 기준
`externals/RT-DETRv4/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`에 필요합니다.
모델 가중치는 pip가 설치하지 않습니다. PET-DINO·BERT와 RT-DETR S/M/L의 위치는
아래 모델 디렉터리 설명을 따릅니다.

### 자동 라벨 후보 생성

1. 프로젝트와 이미지 폴더를 열고 한 장 이상에 참조 박스를 그립니다. 참조 박스가 있는 모든 이미지와 각 이미지의 전체 박스를 사용합니다.
2. PET-DINO 추론에는 호환되는 MMCV와 MMEngine 환경이 필요합니다. 기본 경로인 `assets/model/pet_dino.pth`와 `assets/model/bert-base-uncased/`가 없으면 초기 후보 생성 시 파일과 폴더를 선택합니다.
3. Confidence는 RT-DETR 후보의 최소 신뢰도입니다. PET-DINO 초기 후보는 별도로 0.1 이상의 신뢰도만 남깁니다(`config/config.py`의 `PET_DINO_CONFIDENCE`). IoU는 같은 클래스의 중복 박스 제거 기준입니다. 미라벨 이미지만 처리하며 후보는 메모리에 보관합니다. 빈 TXT가 있는 정상 이미지와 기존 라벨은 유지합니다.
4. 모델 저장 폴더에 같은 프로젝트와 클래스의 완료 기록이 있으면 해당 기록에서 선택한 RT-DETRv4 가중치로 추론합니다.
5. RT-DETR은 전체 이미지의 3%에 해당하는 미라벨 이미지를 선택해 처리합니다. **검수 시작**을 누른 뒤 기존 이전/다음 버튼으로 이동하며 라벨을 편집하고 이미지별로 **승인** 또는 **거절**합니다. **검수 완료**를 누르면 승인분만 새 데이터셋 버전에 추가됩니다. 확정 라벨은 **저장**을 눌러 TXT 파일에 기록합니다.

**Default · M · 사전 학습 모델**을 선택하면 `assets/model/RTv4-M-hgnet.pth`가 있을 때 학습 초기화에 사용합니다. COCO와 프로젝트의 클래스 수가 다르면 크기가 일치하는 파라미터만 가져옵니다. 학습 결과의 기본 저장 위치는 `assets/model/weights/`입니다.

### 모델 파일 배치

모델 파일은 `assets/model/`에서 관리합니다. 기존 RT-DETR 가중치는
`assets/model/`에 두고, 학습 결과의 UI 기본 저장 경로는
`assets/model/weights/`입니다. 모델 바이너리와 BERT 파일은 Git에서 제외합니다.

```text
assets/model/
├── RTv4-S-hgnet.pth
├── RTv4-M-hgnet.pth
├── RTv4-L-hgnet.pth
├── pet_dino.pth
├── bert-base-uncased/
└── weights/
```

PET-DINO 체크포인트와 BERT 모델·토크나이저 파일은 별도로 준비해야 합니다.
`PETDINO()`는 위의 `pet_dino.pth`와 BERT 폴더를 기본으로 읽습니다.
다른 파일명을 쓰는 `.pt`·`.pth` 체크포인트는 `weights`로 직접 지정할 수 있습니다.
체크포인트는 선택한 PET-DINO 모델 설정과 호환되어야 합니다.

```python
from config.config import MODELS
from src.model.pet_dino.pet_dino import PETDINO

detector = PETDINO()  # 기본 PET-DINO 체크포인트와 BERT 경로
# detector = PETDINO(weights=MODELS / "custom.pt")
```

RT-DETR의 시작 가중치는 `cfg.common.weights = MODELS / "RTv4-S-hgnet.pth"`
처럼 선택한 모델 크기에 맞춰 지정합니다.

### 수동 라벨링

1. **프로젝트 열기**에서 `config/projects/stl_config.yml`을 선택합니다. 프로젝트를 변경해도 이미지, 라벨 경로와 미저장 편집은 유지됩니다.
2. **이미지 폴더**를 선택하면 같은 이름의 YOLO 검출 TXT를 함께 읽습니다. TXT가 별도 폴더에 있으면 **라벨 폴더**에서 지정하세요. 현재 라벨 폴더가 저장 위치입니다.
3. 클래스를 선택하고 이미지 위를 드래그해 박스를 그립니다. 테두리 드래그로 이동하고 핸들로 크기를 조정합니다. 박스를 우클릭하면 클래스 변경과 삭제가 가능합니다.
4. 파일명 앞에 `*`가 붙은 이미지가 저장 대상입니다. **저장**을 누르면 해당 TXT를 교체합니다. 원본을 보존하려면 작업 전에 라벨 폴더를 복사하고 복사본을 선택하세요.

파일 탐색기는 TXT가 없는 미라벨 이미지와 빈 TXT가 있는 정상 이미지를 구분합니다. 마지막 박스를 삭제한 뒤 저장하면 빈 TXT가 남습니다. 검색과 필터를 적용하면 합계와 이전·다음 이동은 표시된 행을 기준으로 동작합니다. 상단 이미지 번호는 전체 목록의 순서입니다.

| 단축키 | 동작 |
| --- | --- |
| Ctrl+S | 변경한 이미지의 라벨 일괄 저장 |
| Ctrl+Z / Ctrl+Y | 현재 이미지의 실행 취소 / 다시 실행 |
| Ctrl+Enter | 박스 없는 이미지를 정상으로 표시 |
| Page Up / Page Down | 이전 / 다음 이미지 |
| Ctrl+F / F5 | 파일명 검색 / 폴더 재검색 |
| Ctrl+0 / Ctrl+휠 | 화면 맞춤 / 확대·축소 |

설정에서 마지막 프로젝트와 폴더, 이미지 복원을 켤 수 있습니다. 설정은 `output/settings.ini`, 실행 기록은 `output/logs/smartlabel.log`에 저장합니다.

### 코드 구성과 구현 상태

| 파일 | 역할 및 현재 상태 |
| --- | --- |
| [run.py](run.py) | 메인 창을 열고 Qt 이벤트 루프를 시작합니다. |
| [main_ui.py](src/ui/main_ui.py) | 파일 탐색기, 라벨링, 검수, 재학습 화면을 구성합니다. 확대·축소, 화면 맞춤, 모델 저장 폴더 선택이 연결되어 있습니다. |
| [image_canvas.py](src/ui/image_canvas.py) | 이미지와 박스를 표시하고 마우스로 박스를 편집하는 기능을 제공합니다. |
| [pet_dino.py](src/model/pet_dino/pet_dino.py) | 참조 이미지와 박스를 받아 PET-DINO로 후보를 검출합니다. |
| [rtdetr.py](src/model/rtdetr/rtdetr.py) | RT-DETRv4 학습·검증·추론과 체크포인트 저장·복원을 제공합니다. |
| [mainwindow.py](src/ui/mainwindow.py) | 프로젝트와 폴더, 편집 이력, 저장 및 파일 탐색기를 관리합니다. |
| [src/core/](src/core/) | YOLO 파일 변환, 백그라운드 폴더 읽기, 로그 기록을 담당합니다. |

## 4. 오토라벨링 성능

현재 프로젝트 데이터로 측정한 성능 결과는 없습니다. PET-DINO의 초기 후보와 RT-DETRv4의 회차별 예측을 대상으로 검출 품질과 실제 검수 시간을 함께 평가할 계획입니다.

| 평가 항목 | 측정 방법 |
| --- | --- |
| 정밀도 | 전체 예측 박스 중 정답과 일치한 비율 `TP / (TP + FP)` |
| 재현율 | 전체 정답 박스 중 모델이 찾은 비율 `TP / (TP + FN)` |
| 검수 부담 | 이미지당 박스 수정·삭제·추가 횟수와 검수 소요 시간 |
| 반복 학습 효과 | 고정된 평가 세트에서 학습 회차별 정밀도, 재현율, 이미지당 추론 시간 비교 |

정답과 예측 박스는 IoU(교집합 면적을 합집합 면적으로 나눈 값) 임계값에 따라 일대일로 매칭합니다. 같은 정답에 대한 중복 검출은 오검출로 집계합니다. PET-DINO와 RT-DETRv4 모두 위치 기준 결과와 클래스까지 일치한 결과를 구분해 기록합니다.

## 참고문헌

- Papadopoulos 외, [Extreme Clicking for Efficient Object Annotation](https://research.google/pubs/extreme-clicking-for-efficient-object-annotation/), ICCV 2017.
- Gao 및 Wang, [One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection](https://arxiv.org/abs/2601.05552), 2026.
