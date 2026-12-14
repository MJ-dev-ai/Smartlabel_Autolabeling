# Human In the Loop Autolabeling

산업용 검사 이미지에서 결함 후보를 찾고, 작업자가 검수한 라벨로 검출 모델을 반복 학습하는 오토라벨링 도구입니다. **UniADet**으로 초기 결함 위치를 찾고, 검수한 데이터로 **RT-DETRv4**를 학습해 다음 이미지의 결함 위치와 종류를 예측하는 것이 목표입니다.

> **개발 현황** · 현재 PySide6 화면과 라벨 편집 캔버스가 구현되어 있습니다. 프로젝트 및 데이터 입출력, UniADet 추론, 검수 결과 저장, RT-DETRv4 학습·검증은 아직 연결되지 않았습니다.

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

초기에는 결함 종류별 학습 데이터가 적으므로 **DINOv3 백본을 사용하는 UniADet**으로 이상 영역을 찾도록 설계했습니다. [UniADet 논문](https://arxiv.org/abs/2601.05552)은 이미지의 이상 여부 판별과 픽셀 단위 이상 영역 분할을 분리합니다. 이 프로젝트에서는 분할 결과를 박스 후보로 변환하고 작업자가 Scratch, Dent 등의 클래스를 지정합니다.

검수 데이터가 쌓이면 **RT-DETRv4**로 결함 위치와 클래스를 함께 예측합니다. 이후 검수에서 수정한 박스와 새로 발견한 결함을 학습 데이터에 반영합니다.

```mermaid
flowchart TD
    A[사용자 샘플 등록] --> B[UniADet으로 이상 영역 탐지]
    B --> C[초기 박스 후보 생성]
    C --> D[사용자 검수 및 클래스 지정]
    D --> E[검수 완료 데이터로 RT-DETRv4 학습]
    E --> F[검증 세트로 성능 평가]
    F --> G[배포용 가중치 저장]
    F --> H[다음 이미지의 박스와 클래스 예측]
    H --> D
```

## 2. 오토라벨링 구현 계획

아래는 초기 라벨 생성부터 반복 학습까지의 처리 순서입니다.

```mermaid
sequenceDiagram
    actor User as 작업자
    participant App as 라벨링 앱
    participant Uni as UniADet
    participant Det as RT-DETRv4
    User->>App: 샘플과 검사 이미지 등록
    App->>Uni: 초기 이상 영역 탐지 요청
    Uni-->>App: 이상 영역 반환
    App-->>User: 영역을 박스로 변환해 표시
    loop 검수와 학습 반복
        User->>App: 박스 수정·추가·삭제 및 클래스 확정
        App->>Det: 검수 완료 데이터로 학습 및 검증 요청
        Det-->>App: 검증 지표와 모델 가중치 반환
        App->>Det: 다음 이미지 검출 요청
        Det-->>App: 박스, 클래스, 신뢰도 반환
        App-->>User: 검수 우선순위에 따라 후보 표시
    end
```

[STL 프로젝트 설정 예시](config/projects/stl_config.yml)는 Scratch와 Dent 두 클래스를 정의합니다. 아래 값은 구현 시 사용할 설정 예시이며 현재 UI에 자동 적용되지는 않습니다.

| 단계 | 설정 항목 | 예시 값 |
| --- | --- | --- |
| 초기 후보 추출 | 최소 박스 크기, 최소 면적, 최대 후보 수 | 4, 16, 100 |
| 검수 | 우선순위, 검수 한도 | 불확실성 우선, 100 |
| 학습 | 입력 크기, 배치 크기, 에포크, 검증 비율 | 640, 8, 100, 20% |
| 오토라벨링 | 신뢰도 임계값, 기존 라벨 덮어쓰기 | 0.50, 비활성화 |
| 고해상도 처리 | 타일 크기, 겹침 비율 | 640, 20% (기본 비활성화) |

[경로 설정](config/config.py)에서 모델 가중치는 `model/weights/`, 생성 라벨은 `output/labels/`, 실행 로그는 `output/logs/`로 지정합니다.

## 3. 오토라벨링 앱

### 화면 실행

Windows x64에서 Python 3.13을 기준으로 프로젝트 루트에서 실행합니다. GUI와 프로젝트 설정 파일을 읽는 데 PySide6와 PyYAML이 필요합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "PySide6>=6.6,<7" "PyYAML>=6,<7"
.\.venv\Scripts\python.exe run.py
```

모델 개발 환경까지 구성하려면 같은 가상환경에서 아래 명령을 실행합니다. [requirements.txt](requirements.txt)에 CUDA 12.8용 PyTorch와 torchvision이 포함되어 있습니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 코드 구성과 구현 상태

| 파일 | 역할 및 현재 상태 |
| --- | --- |
| [run.py](run.py) | 메인 창을 열고 Qt 이벤트 루프를 시작합니다. |
| [main_ui.py](src/ui/main_ui.py) | 파일 탐색기, 라벨링, 검수, 재학습 화면을 구성합니다. 확대·축소, 화면 맞춤, 모델 저장 폴더 선택이 연결되어 있습니다. |
| [image_canvas.py](src/ui/image_canvas.py) | 이미지와 박스를 표시하고 마우스로 박스를 편집하는 기능을 제공합니다. |
| [foundation_model.py](model/foundation_model.py) | UniADet 추론과 초기 후보 생성을 구현할 위치입니다. |
| [detection_model.py](model/detection_model.py) | RT-DETRv4 학습·검증과 추론을 구현할 위치입니다. |
| [src/core/](src/core/) | 데이터셋 처리, 학습 작업, UI 작업, 로깅을 위한 파일이 마련되어 있습니다. |

## 4. 오토라벨링 성능

현재 프로젝트 데이터로 측정한 성능 결과는 없습니다. UniADet의 공개 벤치마크는 [원 논문의 성능 비교표](https://arxiv.org/pdf/2601.05552)에서 확인할 수 있습니다. 프로젝트에서는 이상 영역을 박스로 변환한 이후의 검출 품질과 실제 검수 시간을 함께 평가할 계획입니다.

| 평가 항목 | 측정 방법 |
| --- | --- |
| 정밀도 | 전체 예측 박스 중 정답과 일치한 비율 `TP / (TP + FP)` |
| 재현율 | 전체 정답 박스 중 모델이 찾은 비율 `TP / (TP + FN)` |
| 검수 부담 | 이미지당 박스 수정·삭제·추가 횟수와 검수 소요 시간 |
| 반복 학습 효과 | 고정된 평가 세트에서 학습 회차별 정밀도, 재현율, 이미지당 추론 시간 비교 |

정답과 예측 박스는 IoU(교집합 면적을 합집합 면적으로 나눈 값) 임계값에 따라 일대일로 매칭합니다. 같은 정답에 대한 중복 검출은 오검출로 집계합니다. UniADet의 초기 후보는 위치만 평가하고, RT-DETRv4는 위치 기준 결과와 클래스까지 일치한 결과를 구분해 기록합니다.

## 참고문헌

- Papadopoulos 외, [Extreme Clicking for Efficient Object Annotation](https://research.google/pubs/extreme-clicking-for-efficient-object-annotation/), ICCV 2017.
- Gao 및 Wang, [One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection](https://arxiv.org/abs/2601.05552), 2026.
