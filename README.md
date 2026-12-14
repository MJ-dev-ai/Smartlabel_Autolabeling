# Human In the Loop Autolabeling

산업용 검사 이미지에서 결함 후보를 찾고, 작업자가 검수한 라벨로 검출 모델을 반복 학습하는 오토라벨링 도구입니다. **UniADet**으로 초기 결함 위치를 찾고, 검수한 데이터로 **RT-DETRv4**를 학습해 다음 이미지의 결함 위치와 종류를 예측하는 것이 목표입니다.

> **개발 현황** · 프로젝트 설정을 불러와 이미지별 YOLO 박스를 편집하고 저장할 수 있습니다. 초기 라벨 생성, 자동 검수 대기열, 모델 학습·추론은 아직 연결되지 않았습니다.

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

[STL 프로젝트 설정 예시](config/projects/stl_config.yml)는 Scratch와 Dent 두 클래스를 정의합니다. 프로젝트를 열면 클래스 목록, 모델 선택 항목, 신뢰도와 IoU가 화면에 반영됩니다.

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
| [foundation_model.py](model/foundation_model.py) | UniADet 추론과 초기 후보 생성을 구현할 위치입니다. |
| [detection_model.py](model/detection_model.py) | RT-DETRv4 학습·검증과 추론을 구현할 위치입니다. |
| [mainwindow.py](src/ui/mainwindow.py) | 프로젝트와 폴더, 편집 이력, 저장 및 파일 탐색기를 관리합니다. |
| [src/core/](src/core/) | YOLO 파일 변환, 백그라운드 폴더 읽기, 로그 기록을 담당합니다. |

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
