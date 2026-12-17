# RT-DETRv4 객체 생성에 필요한 파라미터

RT-DETRv4를 직접 빌드하려면 다음 객체의 파라미터가 필요합니다.

1. 검출 모델 — Backbone, HybridEncoder, DFINETransformer, RTv4
2. 손실 함수 — HungarianMatcher, RTv4Criterion
3. 옵티마이저 — AdamW
4. 학습률 스케줄러 — FlatCosineLRScheduler
5. 지식 증류용 Teacher — DINOv3TeacherModel
6. 데이터 공급 — DatasetBank, LabelingDataset, Compose, BatchImageCollateFunction, DataLoader
7. 학습 보조 객체 — ModelEMA, GradScaler
8. 검출 후처리 — PostProcessor
9. 검증 지표 계산 — CocoEvaluator

아래 값은 [엔진 기본 설정](../externals/RT-DETRv4/configs/defaults.yml)과 [모델별 설정](rtdetr_api.md)을 기준으로 정리했습니다. **사용자 설정**은 설정 파일이나 API에서 조정할 수 있는 항목이며, 모두 UI에 노출된다는 뜻은 아닙니다. **자동 결정**은 다른 설정이나 생성한 객체에서 얻으므로 별도로 입력받을 필요가 없습니다.

## 1. 검출 모델

**사용자 설정** — 모델 크기(S/M/L), 백본 종류, 입력 해상도, 시작 가중치. 고급 옵션으로 백본 동결 범위를 둡니다.

### 1.1 Backbone

[백본 프리셋](../externals/RT-DETRv4/configs/defaults/backbones/index.yml)에서 선택한 종류에 해당하는 인자만 필요합니다.

| 객체 | 필요한 파라미터 |
|---|---|
| HGNetv2 | `name`, `use_lab`, `return_idx`, `freeze_stem_only`, `freeze_at`, `freeze_norm`, `pretrained`, `local_model_dir` |
| PResNet | `depth`, `variant`, `num_stages`, `return_idx`, `act`, `freeze_at`, `freeze_norm`, `pretrained`, `local_model_dir` |
| CSPResNet | `name`, `act`, `return_idx`, `use_large_stem`, `use_alpha`, `pretrained` |
| CSPDarkNet | `in_channels`, `width_multi`, `depth_multi`, `return_idx`, `act` |

- `return_idx`는 인코더에 전달할 특징 맵의 단계를 선택합니다.
- HGNetv2에서 `freeze_at=-1`은 동결 해제입니다. `freeze_stem_only=true`이면 0 이상을 선택해도 첫 입력부만 동결합니다.
- `pretrained`와 `local_model_dir`는 백본 단독 가중치에 사용합니다. 전체 검출기의 시작 체크포인트는 따로 구분합니다.

### 1.2 HybridEncoder

| 용도 | 파라미터 | 기본 HGNetv2 B0 조합 |
|---|---|---|
| 입력 특징 맵 | `in_channels`, `feat_strides` | [256, 512, 1024], [8, 16, 32] |
| 인코더 구성 | `hidden_dim`, `use_encoder_idx`, `num_encoder_layers` | 256, [2], 1 |
| 어텐션 | `nhead`, `dim_feedforward`, `dropout`, `enc_act` | 8, 1024, 0, gelu |
| 특징 결합 | `expansion`, `depth_mult`, `act` | 0.5, 0.34, silu |
| 위치 인코딩 | `eval_spatial_size`, `pe_temperature` | [544, 544], 10000 |
| 지식 증류 | `distill_teacher_dim` | DINOv3 ViT-B/16 사용 시 768 |
| 구현 버전 | `version` | dfine |

**자동 결정** — 입력 채널과 stride는 선택한 백본 출력에서, 평가 크기는 입력 해상도에서, 증류 차원은 Teacher 출력에서 얻습니다.

### 1.3 DFINETransformer

| 용도 | 필요한 파라미터 |
|---|---|
| 입력 구조 | `feat_channels`, `feat_strides`, `num_levels`, `hidden_dim` |
| 검출 대상 | `num_classes`, `num_queries`, `eval_spatial_size` |
| 디코더 구성 | `num_layers`, `nhead`, `num_points`, `dim_feedforward`, `dropout`, `activation`, `mlp_act` |
| 학습용 노이즈 | `num_denoising`, `label_noise_ratio`, `box_noise_scale` |
| 쿼리와 어텐션 | `learn_query_content`, `query_select_method`, `cross_attn_method` |
| 박스 회귀 | `reg_max`, `reg_scale`, `layer_scale` |
| 출력 및 수치 계산 | `eval_idx`, `aux_loss`, `eps` |

**자동 결정** — `num_classes`는 프로젝트 클래스 수, `feat_channels`는 인코더의 출력 채널입니다. 기본 조합은 백본 출력 [256, 512, 1024]를 인코더가 [256, 256, 256]으로 변환한 뒤 디코더에 전달합니다.

### 1.4 RTv4

생성한 `backbone`, `encoder`, `decoder` 객체 세 개를 받습니다. RTv4 자체에 추가로 지정할 수치 파라미터는 없습니다.

## 2. 손실 함수

### 2.1 HungarianMatcher

예측 박스와 정답 박스의 매칭 비용을 설정합니다.

- `weight_dict` — 분류 `cost_class=2`, 좌표 `cost_bbox=5`, 겹침 `cost_giou=2`
- `use_focal_loss=true`, `alpha=0.25`, `gamma=2.0`

### 2.2 RTv4Criterion

- `losses` — 기본 활성 항목은 `mal`, `boxes`, `local`, `distill`입니다.
- `weight_dict` — `loss_mal=1`, `loss_bbox=5`, `loss_giou=2`, `loss_fgl=0.15`, `loss_ddf=1.5`, `loss_distill=5`, `loss_vfl=1`입니다. 가중치 목록과 활성 항목은 구분합니다.
- 분류 손실 — `alpha=0.75`, `gamma=1.5`, `mal_alpha`
- 매칭 결과 처리 — `boxes_weight_format`, `share_matched_indices`, `use_uni_set`
- 증류 관련 설정 — `distill_adaptive_params`의 `enabled`, `rho`, `delta`, `default_weight`. 현재 [증류 가중치 함수](../externals/RT-DETRv4/engine/rtv4/rtv4_criterion.py#L117)는 `weight_dict`의 `loss_distill`을 반환합니다.

**자동 결정** — `matcher`에는 위 객체를 전달합니다. `num_classes`와 `reg_max`는 디코더와 같은 값을 씁니다. Matcher의 비용과 Criterion의 손실 가중치는 내부 설정으로 유지하는 것을 권장합니다.

## 3. 옵티마이저

기본 객체는 `AdamW`입니다.

| 설정 | 앱 기본값 | 사용처 |
|---|---|---|
| `learning_rate` | 0.0004 | 일반 파라미터 그룹의 `lr` |
| `backbone_lr` | 0.0002 | 백본 그룹의 `lr` |
| `weight_decay` | 0.0001 | 일반 가중치 감쇠 |
| `betas` | [0.9, 0.999] | 1차·2차 모멘트 계수 |

**사용자 설정** — 고급 옵션으로 일반 학습률, 백본 학습률, 가중치 감쇠를 둡니다.

**자동 결정** — `params`는 검출 모델에서 학습 가능한 파라미터를 추려 구성합니다. [기본 그룹 규칙](../externals/RT-DETRv4/configs/defaults/optimizer.yml)은 백본에 별도 학습률을 적용하고 norm·bn 그룹의 감쇠를 0으로 둡니다. 그룹 간 중복과 누락을 확인해야 합니다. Teacher는 포함하지 않습니다.

앱에서 기존 모델을 재사용하거나 이전 학습 결과로 시작할 때 일반·명시된 그룹별 학습률을 기본값의 1/4로 설정합니다. 매 회차 이전 학습률에서 다시 1/4로 줄이지 않습니다.

## 4. 학습률 스케줄러

기본 객체는 `FlatCosineLRScheduler`입니다.

| 파라미터 | 필요한 값 |
|---|---|
| `optimizer` | 생성한 옵티마이저. 각 그룹에 `initial_lr` 필요 |
| `iter_per_epoch` | 학습 DataLoader의 실제 배치 수 |
| `total_epochs` | 엔진 기본 200. 앱은 학습 배치 수로 1~100 사이에서 계산 |
| `warmup_iter` | 설정값 2000과 전체 업데이트 횟수의 5% 중 작은 값 |
| `flat_epochs` | 일정한 학습률을 유지하는 구간의 끝. 엔진 `flat_epoch` 기본 64, 앱에서는 epoch 비율로 조절 |
| `no_aug_epochs` | 마지막 최소 학습률 구간. 엔진 `no_aug_epoch` 기본 12, 앱에서는 epoch 비율로 조절 |
| `lr_gamma`, `scheduler_type` | 최소 학습률 비율 0.5, cosine |

**앱 적용값** — `epoch = min(100, max(1, ceil(400 / 학습 배치 수)))`입니다. 학습·검증에는 누적 확정 데이터 전체를 분할해 사용하며 이미지 샘플링을 적용하지 않습니다.

**스케줄 조정** — 앱에서는 flat/no-aug와 증강 전환 epoch를 새 학습 길이에 비례해 조절합니다. 단독 API에서 `total_epochs`만 변경할 때는 나머지 전환 지점도 함께 확인해야 합니다. [스케줄러 원본](../externals/RT-DETRv4/engine/optim/lr_scheduler.py)

## 5. 지식 증류용 Teacher

**사용자 설정** — 지식 증류 사용 여부와 Teacher 종류를 선택할 수 있습니다. 현재 [등록된 프리셋](../externals/RT-DETRv4/configs/defaults/teachers/index.yml)은 DINOv3 ViT-B/16 한 개입니다.

| 객체 | 필요한 파라미터 |
|---|---|
| DINOv3TeacherModel | `dinov3_repo_path`, `dinov3_weights_path`, `dinov3_model_type`, `patch_size`, `mean`, `std` |
| DINOv2TeacherModel | `dinov2_repo_path`, `model_name`, `weights_path`, `patch_size`, `target_downsample_factor`, `mean`, `std` |

DINOv2는 생성자가 있으나 기본 프리셋에는 없습니다. Teacher의 모델명, 패치 크기, 정규화 값과 출력 차원은 선택한 모델에 맞춰 함께 결정합니다.

## 6. 데이터 공급

**사용자 설정** — 이미지·라벨 폴더, 검증 비율, 배치 크기, 입력 해상도. 고급 옵션으로 작업 프로세스 수와 증강 강도를 둡니다.

| 객체 | 설정할 값 | 실행 시 받는 값 |
|---|---|---|
| Compose | `policy`의 `name`, `epoch`, `ops`와 `mosaic_prob` | 순서대로 구성한 변환 목록 `ops` |
| LabelingDataset | Bank의 `dataset_version` | 이미지 경로·라벨 스냅샷, `transforms` |
| BatchImageCollateFunction | `base_size`, `base_size_repeat`, `stop_epoch`, `ema_restart_decay`, `mixup_prob`, `mixup_epochs` | 기준 크기는 입력 해상도와 공유 |
| DataLoader | `batch_size`, `shuffle`, `num_workers`, `drop_last`, 필요 시 `pin_memory`, `persistent_workers`, `prefetch_factor` | `dataset`, `collate_fn` |

기본 `num_workers`는 학습·검증 모두 0입니다. YAML에는 `persistent_workers=true`가 있으나 worker가 0이면 실행 시 `False`, `prefetch_factor=None`으로 맞춥니다. 앱 학습에서는 `drop_last=False`를 적용합니다.

### 변환 객체별 파라미터

| 객체 | 필요한 설정 |
|---|---|
| Mosaic | `output_size`, `max_size`, `rotation_range`, `translation_range`, `scaling_range`, `probability`, `fill_value`, `use_cache`, `max_cached_images`, `random_pop` |
| RandomPhotometricDistort | `p`, 필요 시 `brightness`, `contrast`, `saturation`, `hue` |
| RandomZoomOut | `p`, `fill`, `side_range` |
| RandomIoUCrop | `p`, `min_scale`, `max_scale`, `min_aspect_ratio`, `max_aspect_ratio`, `sampler_options`, `trials` |
| RandomHorizontalFlip | `p` |
| SanitizeBoundingBoxes | `min_size`, `min_area`, `labels_getter` |
| Resize | `size`, `interpolation`, `max_size`, `antialias` |
| ConvertPILImage | `dtype`, `scale` |
| ConvertBoxes | `fmt`, `normalize` |

[현재 학습 설정](../externals/RT-DETRv4/configs/defaults/data.yml)은 학습용 박스를 정규화된 `cxcywh`로 변환합니다. 검증용 변환은 Resize와 ConvertPILImage 두 개입니다. `validation_ratio`는 Dataset을 만들기 전에 데이터를 나누는 값입니다.

## 7. 학습 보조 객체

| 객체 | 생성 조건 | 필요한 파라미터 |
|---|---|---|
| ModelEMA | `use_ema` | 검출 모델 `model`, `decay=0.9999`, `warmups=1000`, `start=0` |
| GradScaler | CUDA 혼합 정밀도 사용 시 | `enabled`, 필요 시 `init_scale`, `growth_factor`, `backoff_factor`, `growth_interval` |

**사용자 설정** — 고급 옵션으로 `use_ema`, `use_amp`를 둡니다. 세부 계수는 내부 기본값을 사용합니다.

## 8. 검출 후처리

`PostProcessor`는 `num_top_queries=300`, `num_classes`, `use_focal_loss`, `remap_mscoco_category`를 받습니다. 마지막 세 값은 각각 프로젝트 클래스, Matcher, Dataset과 공유합니다.

**사용자 설정** — 후보 표시용 Confidence와 IoU는 [PostProcessor 생성자](../externals/RT-DETRv4/engine/rtv4/postprocessor.py#L25)의 인자에 포함되지 않습니다. 화면에서 후보를 거르는 기준으로 따로 관리합니다.

## 9. 검증 지표 계산

`CocoEvaluator`는 검증 데이터의 정답 객체 `coco_gt`와 평가 대상 `iou_types=['bbox']`를 받습니다.

[검증 함수](../externals/RT-DETRv4/engine/solver/det_engine.py#L273)의 고정 기준 정밀도·재현율 계산에는 `val_conf_threshold=0.5`와 `val_match_iou_threshold=0.5`를 사용합니다. 이 값들은 화면 필터와 구분합니다.

## 객체 생성 외에 필요한 실행 설정

- 실행 환경 — `device`, `seed`
- 학습 제어 — `clip_max_norm`, `validation_freq=10`, `checkpoint_freq=5`, `print_freq` (마지막 epoch는 검증·저장 모두 수행)
- 파일 관리 — 시작 체크포인트 경로, 학습 결과 저장 경로
- 모델과 데이터 선택 — 학습 모드, 모델 크기, 클래스 목록, 검증 분할 비율

이 항목들은 실행 전체에서 사용하므로 개별 객체의 생성자에 중복해서 지정할 필요가 없습니다.
