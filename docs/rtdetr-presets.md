# RT-DETRv4 모델 프리셋 YAML 작성법

RT-DETRv4의 크기별 구조는 세 파일에 나뉘어 있습니다. 예를 들어 M으로 새로 학습할 모델의 디코더 층 수를 바꾸려면 `medium.yml`의 `DFINETransformer.num_layers`를 수정합니다. 같은 설치에서 M으로 새 모델을 구성하는 모든 프로젝트에 이 값이 적용됩니다.

| 선택 | 구조 설정 파일 | 백본 | 인코더 입력 채널 | 디코더 층 수 |
| --- | --- | --- | --- | --- |
| S | [fast.yml](../externals/RT-DETRv4/configs/fast.yml) | HGNetv2 B0 | 256, 512, 1024 | 3 |
| M | [medium.yml](../externals/RT-DETRv4/configs/medium.yml) | HGNetv2 B2 | 384, 768, 1536 | 4 |
| L | [accurate.yml](../externals/RT-DETRv4/configs/accurate.yml) | HGNetv2 B4 | 512, 1024, 2048 | 6 |

## 크기별 파일에 쓸 항목

S 모델은 `HGNetv2` 백본의 `B0` 구성을 사용합니다. B0에서 인코더로 넘기는 세 특징 맵의 채널 수가 각각 256, 512, 1024이므로 `HybridEncoder.in_channels`도 그 순서로 작성합니다.

```yaml
RTv4:
  backbone: HGNetv2
HGNetv2:
  name: B0
  use_lab: true
HybridEncoder:
  in_channels: [256, 512, 1024]
  depth_mult: 0.34
  expansion: 0.5
DFINETransformer:
  num_layers: 3
```

M은 공통 설정에 `medium.yml`을 병합합니다. S와 L은 공통 설정을 만든 뒤 코드에서 크기별 파일의 백본·인코더·디코더 항목을 읽어 적용합니다. L에서는 `RTv4Criterion.weight_dict`와 `distill_adaptive_params`도 읽습니다. 따라서 S/L 파일에 임의의 학습 옵션을 추가해도 적용되지 않습니다. 배치 크기나 검증 주기는 [학습 YAML 작성법](rtdetr-training-yaml.md)에 나온 파일에서 변경하세요.

## 공통 구조와 가중치

[defaults/model.yml](../externals/RT-DETRv4/configs/defaults/model.yml)은 기본 백본을 포함하고 `HybridEncoder`, `DFINETransformer`, `PostProcessor`를 정의합니다. 현재 기본 백본 설정은 [hgnetv2_b0.yml](../externals/RT-DETRv4/configs/defaults/backbones/hgnetv2_b0.yml)에 있습니다. 다른 백본 정의와 입력 채널 조합은 [백본 프리셋 목록](../externals/RT-DETRv4/configs/defaults/backbones/index.yml)에서 확인할 수 있습니다.

앱은 선택한 프로젝트의 클래스 수와 입력 해상도를 모델에 반영합니다. 클래스 수를 바꿀 때는 프로젝트 YAML에서 `classes`와 `num_classes`를 함께 수정하세요. 백본이나 디코더 구조를 바꾸면 기존 체크포인트의 텐서 크기와 달라질 수 있습니다. 새 학습에 사용하는 `RTv4-S-hgnet.pth` 등의 시작 가중치도 해당 구조와 맞아야 합니다.

학습된 모델을 **…** 버튼으로 불러올 때는 체크포인트에 저장된 모델 설정을 복원합니다. 프로젝트의 클래스 **이름과 순서**가 일치해야 합니다. [모델 설정 로더](../src/core/build_config.py)
