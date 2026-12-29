# RT-DETRv4 학습 YAML 작성법

학습 기본값은 `externals/RT-DETRv4/configs/defaults/` 아래에 있습니다. 배치 크기는 `data.yml`, 검증과 저장 주기는 `runtime.yml`, 학습률은 `optimizer.yml`에서 바꿉니다. [defaults.yml](../externals/RT-DETRv4/configs/defaults.yml)의 `__include__`가 이 파일들을 불러옵니다.

## 파일 구성과 병합 순서

| 파일 | 작성하는 내용 |
| --- | --- |
| [model.yml](../externals/RT-DETRv4/configs/defaults/model.yml) | 백본, 인코더, 디코더, 후처리. S/M/L별 차이는 [프리셋 문서](rtdetr-presets.md)를 참고하세요. |
| [data.yml](../externals/RT-DETRv4/configs/defaults/data.yml) | 학습·검증 데이터로더, 배치, 변환 목록, 배치 단위 증강 |
| [loss.yml](../externals/RT-DETRv4/configs/defaults/loss.yml) | 활성 손실 목록, 손실 가중치, 정답과 예측을 매칭할 때의 비용 |
| [optimizer.yml](../externals/RT-DETRv4/configs/defaults/optimizer.yml) | AdamW 기본 학습률·파라미터 그룹, 학습률 일정, 에폭 기준값 |
| [runtime.yml](../externals/RT-DETRv4/configs/defaults/runtime.yml) | 검증 비율·주기, 체크포인트 주기, AMP와 EMA |
| [evaluation.yml](../externals/RT-DETRv4/configs/defaults/evaluation.yml) | 평가 대상과 고정 임계값에서 정밀도·재현율을 계산하는 기준 |
| [teacher.yml](../externals/RT-DETRv4/configs/defaults/teacher.yml) | 증류에 사용할 교사 모델 설정 파일 선택 |

`__include__`의 경로는 그 항목을 적은 YAML 파일이 있는 폴더를 기준으로 씁니다. 목록 앞에서부터 읽고, 포함된 설정 위에 현재 파일의 값을 적용합니다. 같은 키의 딕셔너리는 하위 항목을 병합하고, 목록은 새 목록 전체로 교체합니다. 따라서 `transforms.ops`나 `optimizer.params`를 덮어쓸 때는 유지할 항목까지 함께 써야 합니다.

## 데이터와 검증 주기

예를 들어 학습 배치를 4장, 검증 배치를 8장으로 시작하려면 `data.yml`의 각 데이터로더에서 다음 값을 바꿉니다.

```yaml
train_dataloader:
  total_batch_size: 4
val_dataloader:
  total_batch_size: 8
```

학습할 이미지는 앱에서 **이미지 폴더**로 열고 검수합니다. 승인한 이미지는 학습용과 검증용으로 나뉩니다. 위 예시의 4와 8은 각 분할에서 **한 배치에 읽을 이미지 수**입니다.

`runtime.yml`에서 `validation_ratio`는 검증에 배정할 이미지 비율이고, `validation_freq`와 `checkpoint_freq`의 단위는 에폭입니다. 아래 값이면 5에폭에 체크포인트를 저장하고, 10에폭에는 검증과 저장을 모두 수행합니다. 마지막 에폭에도 두 작업을 수행합니다.

```yaml
validation_ratio: 0.2
validation_freq: 10
checkpoint_freq: 5
```

현재 작업의 **설정 → RT-DETR 설정**에서 배치 크기, 검증 비율, 저장 주기 등을 변경하면 해당 실행에는 화면에서 적용한 값이 우선합니다. 결과 폴더는 프로젝트의 `paths.runs` 아래에 회차별로 생성됩니다.

## 학습률과 손실

`optimizer.yml`에서 `optimizer.lr`는 기본 학습률, `optimizer.params`는 이름 패턴별 예외를 지정합니다. 예를 들어 기본 학습률과 백본 학습률을 다르게 두고 정규화 파라미터에는 가중치 감쇠를 적용하지 않으려면 다음처럼 작성합니다.

```yaml
optimizer:
  type: AdamW
  lr: 0.0004
  weight_decay: 0.0001
  params:
    - params: '^(?=.*backbone)(?!.*bn).*$'
      lr: 0.0002
    - params: '^(?=.*(?:norm|bn)).*$'
      weight_decay: 0.0
```

원본 설정의 키 이름은 `epoches`입니다. 앱은 실제 학습 이미지 수, 배치 크기, 목표 업데이트 수와 최대 에폭으로 이번 회차의 길이를 다시 계산합니다. 재학습 시에는 이전 가중치를 로드하고 재학습 배율을 학습률에 적용합니다. [학습 회차 설정 코드](../src/core/prepare_pipeline.py)

`loss.yml`에서는 `RTv4Criterion.losses`에 사용할 손실을 나열하고 `weight_dict`에 손실별 가중치를 둡니다. 예를 들어 `weight_dict.loss_bbox`는 박스 좌표 손실의 비중입니다. `matcher.weight_dict.cost_bbox`는 어느 예측을 어느 정답에 연결할지 결정할 때의 좌표 비용입니다.

## 평가 기준과 교사 모델

`evaluation.yml`의 다음 값은 검증 시 사용할 신뢰도 및 매칭 IoU 기준입니다. 작업 화면에서 오토라벨링 후보를 생성할 때 쓰는 Confidence·IoU는 화면의 슬라이더에서 지정합니다.

```yaml
val_conf_threshold: 0.5
val_match_iou_threshold: 0.5
```

`teacher.yml`은 사용할 프리셋을 포함합니다. 기본값은 아래와 같습니다.

```yaml
__include__:
  - ./teachers/dinov3_vitb16.yml
```

실제 모델 소스와 가중치 경로는 [dinov3_vitb16.yml](../externals/RT-DETRv4/configs/defaults/teachers/dinov3_vitb16.yml)의 `teacher_model.dinov3_repo_path`와 `dinov3_weights_path`에 작성합니다. 앱은 이 두 경로를 `externals/RT-DETRv4/` 기준으로 해석합니다. 기본 DINOv3 ViT-B/16을 사용할 때 인코더의 `distill_teacher_dim`은 768입니다.
