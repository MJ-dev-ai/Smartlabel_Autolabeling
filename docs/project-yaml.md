# 프로젝트 YAML 작성법

새 검사 프로젝트를 만들 때는 [stl_config.yml](../config/projects/stl_config.yml)을 복사해 이름과 클래스를 바꾼 뒤, 앱에서 **프로젝트 열기**로 선택합니다. 프로젝트 YAML은 이 작업에서 쓸 클래스, 폴더, 화면 기본값을 정합니다. 모델 구조를 바꾸려면 [RT-DETRv4 모델 프리셋](rtdetr-presets.md), 학습 기본값을 바꾸려면 [학습 YAML](rtdetr-training-yaml.md)을 참고하세요.

## 처음 만드는 프로젝트

```yaml
project: SurfaceInspection
num_classes: 2
classes:
  0: Scratch
  1: Dent
```

`project`는 화면에 표시할 이름입니다. 예시에서 라벨 파일의 클래스 ID `0`은 Scratch, `1`은 Dent를 뜻합니다. 결함 종류를 하나 추가하려면 `classes`에 `2: Crack`을 넣고 `num_classes`를 3으로 바꿉니다. 기존 라벨을 계속 사용할 때는 이미 쓰인 ID를 유지합니다. 학습한 모델을 불러올 때는 클래스 이름과 순서까지 모델과 일치해야 합니다.

## 작업 폴더 지정

`paths`의 상대 경로는 프로젝트 YAML이 있는 폴더를 기준으로 합니다.

```yaml
paths:
  projects: .
  images: ../../data/images
  exports: ../../output/labels
  runs: ../../output/runs
  logs: ../../output/logs
  models: ../../assets/model
  prompt_weights: ../../assets/model/pet_dino.pth
  bert_path: ../../assets/model/bert-base-uncased
```

| 키 | 앱에서 쓰는 위치 |
| --- | --- |
| `projects`, `images` | 각각 **프로젝트 열기**, **이미지 폴더**를 눌렀을 때 처음 표시할 폴더 |
| `exports` | **내보내기**에서 저장 위치를 고를 때 처음 표시할 폴더 |
| `runs` | 학습 체크포인트와 검수 결과 `review_results.csv`를 저장할 상위 폴더 |
| `logs` | 날짜별 실행 로그를 쓸 상위 폴더 |
| `models` | 새 학습을 시작할 때 `RTv4-M-hgnet.pth` 등의 가중치를 찾을 폴더 |
| `prompt_weights` | **초기 라벨 후보 생성**에 쓸 PET-DINO 가중치 파일 |
| `bert_path` | PET-DINO가 읽을 BERT 모델과 토크나이저 폴더 |

## 입력 해상도

```yaml
combos:
  image_size:
    default: 544
    options: [544, 640, 960]
```

이 프로젝트를 열면 **입력 해상도**에 544, 640, 960이 표시되고 544가 선택됩니다. 640 × 640으로 학습을 시작하려면 `default: 640`으로 바꿉니다. 새 해상도를 추가할 때는 `options`에 64 이상인 32의 배수를 정수로 넣습니다.

## 라벨링과 검수

```yaml
labeling:
  inside_margin: 8
  outside_margin: 4
  zoom_factor: 1.15
  interpolate: false
review:
  grid_default: 4
  grid_order: column
  view_margin: 32
  review_margin: 150
  user_view_margin: 32
  user_confidence: 0.5
```

| 항목 | 작성 기준 |
| --- | --- |
| `inside_margin`, `outside_margin` | 박스 경계를 선택할 때 허용할 안쪽·바깥쪽 거리(px). 각각 0~100입니다. |
| `zoom_factor`, `interpolate` | 휠 한 단계의 확대 배율(1.01~3)과 확대 시 보간 여부(`true` 또는 `false`)입니다. |
| `grid_default`, `grid_order` | 한 변의 칸 수(1~12)와 탐색 순서입니다. `column`은 세로 우선, `row`는 가로 우선입니다. |
| `view_margin`, `review_margin` | 확대 화면 여백과 라벨 검수 시 박스 주변에 표시할 여백(px)입니다. |
| `user_view_margin`, `user_confidence` | 오토라벨링 후보 검수의 화면 여백(px)과 기본 신뢰도 기준(0~1)입니다. |

## 영상 보정과 단축키

```yaml
effects:
  brightness: 0
  contrast: 1.0
  blur: {x_enabled: false, x: 3, y_enabled: false, y: 3}
  clahe: {enabled: false, clip: 0.0, clahe_tile: 8}
  directional_edge: {enabled: false, kernel: 3}
  bbox_mask: {enabled: false, threshold: 24, min_size: 3}
  cnr: {enabled: false, mode: colormap, sensitivity: 1.0, margin: 5}
shortcuts:
  save: ["Ctrl+S"]
  navigate_back: ["A"]
  navigate_forward: ["D"]
```

`effects`에는 프로젝트를 열 때 적용할 영상 보정값을 씁니다. 예를 들어 가로 블러는 `blur.x_enabled`로 켜고 `blur.x`로 커널 크기를 지정합니다. 단축키는 동작 ID 아래에 키 조합을 목록으로 적습니다. 지원하는 동작 ID와 기본 조합은 [기본 프로젝트의 shortcuts](../config/projects/stl_config.yml)를 참고하세요. 화면 테마는 **설정 → 프로젝트 환경 → 일반**에서 사용자별로 저장합니다.
