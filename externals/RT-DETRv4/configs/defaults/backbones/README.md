# Backbone defaults

사용자는 backbone 이름을 선택하고, 내부 설정은 해당 preset에서 가져오는 구조다.

- `hgnetv2_b0` ~ `hgnetv2_b6`: HGNetv2 B0~B6
- `presnet18`, `presnet34`, `presnet50`, `presnet101`: PResNet variant d
- `cspresnet_s`, `cspresnet_m`, `cspresnet_l`, `cspresnet_x`: CSPResNet
- `cspdarknet`: width/depth multiplier 1.0

각 YAML은 RTv4 backbone 선택, 생성자 옵션, HybridEncoder 입력 채널과 stride를 소유한다. stage 구조와 반복 수 등 생성자가 노출하지 않은 값은 외부 구현의 해당 이름에 이미 정의되어 있으므로 복제하지 않는다. encoder/decoder의 나머지 설정은 ../model.yml을 따른다. 다른 backbone 선택이 공식 RTv4 모델 크기별 전체 architecture 변경을 의미하지는 않는다.

`index.yml`은 애플리케이션 선택기용 목록이며 native 설정 include 대상이 아니다. config 경로는 index.yml 위치 기준이고 weights_url은 복사된 소스에 정의된 URL이다. 실제 가중치는 다운로드하지 않았다. HGNetv2는 기존 설정대로 pretrained=true, PResNet/CSPResNet은 생성자 기본값대로 false이다. CSPDarkNet에는 이 구현에서 제공하는 pretrained 로더가 없다. RTv4 전체 체크포인트와 backbone pretrained 가중치는 별개다.

기존 기본 설정은 model.yml에서 hgnetv2_b0.yml을 포함한다. 다른 preset은 native YAML에서 defaults.yml 다음에 include해야 한다. 예를 들어 configs/custom.yml 위치에서는:

```yaml
__include__:
  - ./defaults.yml
  - ./defaults/backbones/presnet50.yml
```

이름만 지정하는 사용자 config 선택기는 아직 구현되지 않았다. 선택기는 defaults → 선택한 backbone preset → 사용자 학습 설정 순서로 합쳐야 한다. pretrained=true인 모델의 상대 가중치 경로는 현재 native 코드상 실행 디렉터리 기준이다.

TimmModel/TorchVisionModel은 모델 이름·출력 layer·채널을 확정해야 하는 범용 adapter이므로 임의 preset을 만들지 않았다. MResNet은 분류 출력 모델이고 CSPPAN은 neck이므로 backbone 선택 목록에서 제외했다. 소스 파일들은 그대로 보존했다.

검증: 16개 YAML 파싱, native include/merge, 생성자 인자 이름, encoder/decoder stride 및 feature level 일치, 기존 B0 기본값 보존을 확인했다. 실제 forward/학습 및 가중치 다운로드는 검증하지 않았다.
