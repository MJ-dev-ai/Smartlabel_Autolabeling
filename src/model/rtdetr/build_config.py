"""
작성자: 장민규

RT-DETRv4의 학습, 검증 및 추론에 필요한 Config 객체를 생성합니다.
Config 객체는 다음 구성 요소를 생성하고 초기화하는 데 필요한 파라미터를 관리합니다.

검출 모델 (Student)
    RT-DETRv4 검출 모델을 구성하기 위한 파라미터입니다.
    Backbone, HybridEncoder, DFINETransformer 및 RTv4의 모델 구조와 관련된
    파라미터를 포함합니다.

손실 함수 (Criterion)
    학습 시 예측 결과와 정답 간의 손실을 계산하기 위한 파라미터입니다.
    HungarianMatcher의 매칭 비용과 RTv4Criterion의 손실 함수 종류,
    손실별 가중치 및 지식 증류 관련 파라미터를 포함합니다.

옵티마이저 (Optimizer)
    모델의 가중치를 최적화하기 위한 파라미터입니다.
    옵티마이저 종류, 학습률, 가중치 감쇠 및 모델 구성 요소별
    파라미터 그룹 설정을 포함합니다.

학습률 스케줄러 (LR Scheduler)
    학습 진행 상태에 따라 학습률을 조절하기 위한 파라미터입니다.
    전체 학습 횟수, Warmup 구간, 학습률 유지 구간 및 감쇠 설정을 포함합니다.

Teacher 모델
    지식 증류를 통해 검출 모델의 특징 추출 성능을 향상하기 위한 파라미터입니다.
    Teacher 모델의 종류, 가중치 경로, 입력 정규화 및 특징 맵 관련 설정을 포함합니다.

데이터셋 및 데이터로더 (Dataset / DataLoader)
    학습 및 검증 데이터를 구성하고 공급하기 위한 파라미터입니다.
    데이터셋 경로, 배치 크기, 데이터 전처리 및 증강, 데이터 로딩 관련 설정을 포함합니다.

학습 보조 객체 (EMA / AMP)
    학습 안정성과 연산 효율을 향상하기 위한 파라미터입니다.
    ModelEMA 및 GradScaler의 사용 여부와 세부 설정을 포함합니다.

후처리 (PostProcessor)
    검출 모델의 출력을 최종 검출 결과로 변환하기 위한 파라미터입니다.
    클래스 개수, 최대 검출 후보 수 및 클래스 ID 변환 관련 설정을 포함합니다.

평가 (Evaluator)
    검출 모델의 성능을 평가하기 위한 파라미터입니다.
    평가 지표의 종류와 Precision 및 Recall 계산에 필요한
    Confidence, IoU 임계값 등의 설정을 포함합니다.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import yaml

from config.config import RTDETR

if TYPE_CHECKING:
    from faster_coco_eval import COCO
    from torch import nn
    from torch.amp import GradScaler
    from torch.optim import Optimizer
    from torch.utils.data import DataLoader, Dataset


def _engine(module: str) -> ModuleType:
    """GUI에서 Torch 없이 설정을 읽을 수 있도록 객체 생성 시 엔진을 로드합니다."""
    return import_module(f"externals.RT-DETRv4.engine.{module}")


@dataclass
class CommonConfig:
    """생성자와 별개로 실행 시 선택하는 항목입니다."""

    device: str
    weights: Path | None
    use_teacher: bool
    use_ema: bool
    teacher_type: str
    optimizer_type: str
    optimizer_groups: list[dict[str, Any]]


@dataclass
class EncoderConfig:
    in_channels: list[int]
    feat_strides: list[int]
    hidden_dim: int
    nhead: int
    dim_feedforward: int
    dropout: float
    enc_act: str
    use_encoder_idx: list[int]
    num_encoder_layers: int
    expansion: float
    depth_mult: float
    act: str
    eval_spatial_size: list[int]
    distill_teacher_dim: int
    pe_temperature: float = 10000
    version: str = "dfine"


@dataclass
class DecoderConfig:
    num_classes: int
    hidden_dim: int
    num_queries: int
    feat_channels: list[int]
    feat_strides: list[int]
    num_levels: int
    num_points: int | list[int]
    num_layers: int
    activation: str
    num_denoising: int
    label_noise_ratio: float
    box_noise_scale: float
    eval_spatial_size: list[int]
    eval_idx: int
    cross_attn_method: str
    query_select_method: str
    reg_max: int
    reg_scale: float
    layer_scale: float
    mlp_act: str
    nhead: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.0
    learn_query_content: bool = False
    eps: float = 0.01
    aux_loss: bool = True


@dataclass
class StudentConfig:
    """backbone_type은 클래스명이고 backbone은 해당 클래스의 생성 인자입니다."""

    backbone_type: str
    backbone: dict[str, Any]
    encoder: EncoderConfig
    decoder: DecoderConfig


@dataclass
class MatcherConfig:
    weight_dict: dict[str, float]
    use_focal_loss: bool
    alpha: float
    gamma: float


@dataclass
class CriterionConfig:
    """matcher는 생성된 HungarianMatcher 객체를 별도로 전달합니다."""

    weight_dict: dict[str, float]
    losses: list[str]
    alpha: float
    gamma: float
    num_classes: int
    reg_max: int
    distill_adaptive_params: dict[str, float | bool] | None = None
    boxes_weight_format: str | None = None
    share_matched_indices: bool = False
    mal_alpha: float | None = None
    use_uni_set: bool = True


@dataclass
class SchedulerConfig:
    """optimizer와 iter_per_epoch는 학습 데이터가 준비된 후 전달합니다."""

    lr_gamma: float
    total_epochs: int
    warmup_iter: int
    flat_epochs: int
    no_aug_epochs: int
    scheduler_type: str = "cosine"


@dataclass
class DatasetConfig:
    """CocoDetection의 경로는 데이터셋 선택 후 지정하고 transforms는 별도 전달합니다."""

    img_folder: str | None
    ann_file: str | None
    return_masks: bool
    remap_mscoco_category: bool


@dataclass
class DataLoaderConfig:
    batch_size: int
    shuffle: bool
    num_workers: int
    drop_last: bool
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int | None = None


@dataclass
class AugmentationConfig:
    """Compose가 받는 순서대로 변환 목록을 보관합니다."""

    ops: list[dict[str, Any]]
    policy: dict[str, Any] | None = None
    mosaic_prob: float = -0.1


@dataclass
class CollateConfig:
    base_size: int = 640
    base_size_repeat: int | None = None
    stop_epoch: int | None = None
    ema_restart_decay: float = 0.9999
    mixup_prob: float = 0.0
    mixup_epochs: list[int] = field(default_factory=lambda: [0, 0])


@dataclass
class DataConfig:
    dataset: DatasetConfig
    loader: DataLoaderConfig
    transforms: AugmentationConfig
    collate: CollateConfig


@dataclass
class EMAConfig:
    decay: float
    warmups: int
    start: int


@dataclass
class AMPConfig:
    enabled: bool
    init_scale: float = 65536.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000


@dataclass
class PostProcessorConfig:
    num_classes: int
    use_focal_loss: bool
    num_top_queries: int
    remap_mscoco_category: bool


@dataclass
class EvaluatorConfig:
    iou_types: list[str]


@dataclass
class RuntimeConfig:
    seed: int
    output_dir: Path | None
    checkpoint_freq: int
    print_freq: int
    clip_max_norm: float
    conf_threshold: float
    iou_threshold: float


def _load_defaults(path: Path) -> dict[str, Any]:
    """포함 파일부터 병합하며 같은 키의 리스트는 뒤의 값으로 교체합니다."""
    result = {}

    def merge(target: dict, source: dict) -> None:
        for key, value in source.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = value

    def read(file: Path) -> None:
        settings = yaml.safe_load(file.read_text(encoding="utf-8"))
        for include in settings.pop("__include__", []):
            read(file.parent / include)
        merge(result, settings)

    read(path)
    return result


def _data_config(loader: dict, remap: bool) -> DataConfig:
    """학습과 검증의 Dataset, Compose, Collate, DataLoader 인자를 분리합니다."""
    dataset = loader.pop("dataset")
    transforms = dataset.pop("transforms")
    collate = loader.pop("collate_fn")
    for options in (loader, dataset, transforms, collate):
        options.pop("type")
    loader["batch_size"] = loader.pop("total_batch_size")
    return DataConfig(
        dataset=DatasetConfig(remap_mscoco_category=remap, **dataset),
        loader=DataLoaderConfig(**loader),
        transforms=AugmentationConfig(**transforms),
        collate=CollateConfig(**collate),
    )


class RTDETRConfig:
    """기본 설정을 읽고 요청한 객체만 생성합니다. 생성 결과는 보관하지 않습니다."""

    @classmethod
    def build_defaults(cls, path: Path = RTDETR / "configs/defaults.yml") -> RTDETRConfig:
        """지정한 프리셋에서 독립적인 설정 객체를 만듭니다."""
        return cls(path)

    def __init__(self, path: Path = RTDETR / "configs/defaults.yml") -> None:
        cfg = _load_defaults(path)
        backbone_type = cfg["RTv4"]["backbone"]
        teacher = cfg["teacher_model"]
        paths = ("dinov3_repo_path", "dinov3_weights_path", "dinov2_repo_path", "weights_path")
        for key in paths:
            if teacher.get(key):
                teacher[key] = str((RTDETR / teacher[key]).resolve())

        optimizer = cfg["optimizer"]
        criterion = cfg["RTv4Criterion"]
        matcher = criterion.pop("matcher")
        matcher.pop("type")
        for key in ("ema", "scaler", "evaluator"):
            cfg[key].pop("type")

        cfg["scaler"]["enabled"] = cfg["use_amp"] and cfg["scaler"]["enabled"]
        classes = cfg["num_classes"]
        size = cfg["eval_spatial_size"]
        focal = cfg["use_focal_loss"]
        remap = cfg["remap_mscoco_category"]
        self.common = CommonConfig(
            device=cfg["device"],
            weights=Path(cfg["tuning"]) if cfg["tuning"] else None,
            use_teacher="distill" in criterion["losses"],
            use_ema=cfg["use_ema"],
            teacher_type=teacher.pop("type"),
            optimizer_type=optimizer.pop("type"),
            optimizer_groups=optimizer.pop("params", []),
        )
        self.student = StudentConfig(
            backbone_type=backbone_type,
            backbone=cfg[backbone_type],
            encoder=EncoderConfig(
                eval_spatial_size=size.copy(), **cfg["HybridEncoder"]
            ),
            decoder=DecoderConfig(
                num_classes=classes,
                eval_spatial_size=size.copy(),
                **cfg["DFINETransformer"],
            ),
        )
        self.teacher = teacher
        self.matcher = MatcherConfig(use_focal_loss=focal, **matcher)
        self.criterion = CriterionConfig(num_classes=classes, **criterion)
        self.optimizer = optimizer
        self.scheduler = SchedulerConfig(
            lr_gamma=cfg["lr_gamma"],
            total_epochs=cfg["epoches"],
            warmup_iter=cfg["warmup_iter"],
            flat_epochs=cfg["flat_epoch"],
            no_aug_epochs=cfg["no_aug_epoch"],
        )
        self.train = _data_config(cfg["train_dataloader"], remap)
        self.val = _data_config(cfg["val_dataloader"], remap)
        self.ema = EMAConfig(**cfg["ema"])
        self.amp = AMPConfig(**cfg["scaler"])
        self.postprocessor = PostProcessorConfig(
            num_classes=classes,
            use_focal_loss=focal,
            remap_mscoco_category=remap,
            **cfg["PostProcessor"],
        )
        self.evaluator = EvaluatorConfig(**cfg["evaluator"])
        self.runtime = RuntimeConfig(
            seed=cfg["seed"],
            output_dir=Path(cfg["output_dir"]) if cfg["output_dir"] else None,
            checkpoint_freq=cfg["checkpoint_freq"],
            print_freq=cfg["print_freq"],
            clip_max_norm=cfg["clip_max_norm"],
            conf_threshold=cfg["val_conf_threshold"],
            iou_threshold=cfg["val_match_iou_threshold"],
        )

    def build_backbone(self) -> nn.Module:
        """선택한 백본을 생성하고 요청된 백본 전용 가중치를 적용합니다."""
        backbones = _engine("backbone")
        factory = getattr(backbones, self.student.backbone_type)
        options = deepcopy(self.student.backbone)
        if factory is not backbones.HGNetv2 or not options.get("pretrained"):
            return factory(**options)

        # 원본 HGNetv2 다운로드는 분산 프로세스 그룹이 이미 있다고 가정합니다.
        options["pretrained"] = False
        backbone = factory(**options)
        url = factory.arch_configs[options["name"]]["url"]
        directory = Path(options.get("local_model_dir", "weight/hgnetv2"))
        torch = import_module("torch")
        weights = torch.hub.load_state_dict_from_url(
            url, model_dir=str(directory), map_location="cpu", weights_only=True
        )
        backbone.load_state_dict(weights)
        return backbone

    def build_encoder(self) -> nn.Module:
        """Teacher를 끈 경우 증류용 투영 레이어를 생성하지 않습니다."""
        options = asdict(self.student.encoder)
        if not self.common.use_teacher:
            options["distill_teacher_dim"] = 0
        return _engine("rtv4").HybridEncoder(**options)

    def build_decoder(self) -> nn.Module:
        """현재 설정으로 검출 디코더를 생성합니다."""
        return _engine("rtv4").DFINETransformer(**asdict(self.student.decoder))

    def build_model(self) -> nn.Module:
        """새 검출 모델을 조립합니다. 전체 체크포인트 적용은 호출자가 담당합니다."""
        return _engine("rtv4").RTv4(
            backbone=self.build_backbone(),
            encoder=self.build_encoder(),
            decoder=self.build_decoder(),
        )

    def build_teacher(self) -> nn.Module | None:
        """증류를 사용할 때만 Teacher의 가중치를 로드합니다."""
        if not self.common.use_teacher:
            return None
        factories = {
            "DINOv3TeacherModel": "rtv4.dinov3_teacher",
            "DINOv2TeacherModel": "rtv4.dinov2_teacher",
        }
        name = self.common.teacher_type
        factory = getattr(_engine(factories[name]), name)
        return factory(**deepcopy(self.teacher)).eval()

    def build_matcher(self) -> nn.Module:
        """검출 결과와 정답의 매칭 비용을 설정합니다."""
        return _engine("rtv4").HungarianMatcher(**asdict(self.matcher))

    def build_criterion(self) -> nn.Module:
        """새 Matcher와 현재 사용할 손실 함수들을 구성합니다."""
        options = asdict(self.criterion)
        if not self.common.use_teacher:
            options["losses"] = [k for k in options["losses"] if k != "distill"]
            options["distill_adaptive_params"] = None
        return _engine("rtv4").RTv4Criterion(matcher=self.build_matcher(), **options)

    def build_optimizer(self, model: nn.Module) -> Optimizer:
        """학습 가능한 파라미터에 YAML 정규식 그룹을 적용하고 나머지는 기본값을 씁니다."""
        remaining = {k: p for k, p in model.named_parameters() if p.requires_grad}
        if not remaining:
            raise ValueError("학습 가능한 파라미터가 없습니다.")
        groups = []
        for group in deepcopy(self.common.optimizer_groups):
            pattern = re.compile(group.pop("params"))
            names = [k for k in remaining if pattern.search(k)]
            if names:
                groups.append(dict(group, params=[remaining.pop(k) for k in names]))
        if remaining:
            groups.append({"params": list(remaining.values())})
        factory = getattr(_engine("optim.optim"), self.common.optimizer_type)
        return factory(groups, **deepcopy(self.optimizer))

    def build_scheduler(
        self, optimizer: Optimizer, iter_per_epoch: int
    ) -> Any:
        """실제 배치 수를 기준으로 FlatCosine 학습률 스케줄러를 생성합니다."""
        if iter_per_epoch < 1:
            raise ValueError("학습에 사용할 배치가 없습니다.")
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        return _engine("optim.lr_scheduler").FlatCosineLRScheduler(
            optimizer, iter_per_epoch=iter_per_epoch, **vars(self.scheduler)
        )

    def build_ema(self, model: nn.Module) -> Any:
        """현재 검출 모델에서 EMA 사본을 생성합니다."""
        if not self.common.use_ema:
            return None
        return _engine("optim.ema").ModelEMA(model, **vars(self.ema))

    def build_scaler(self) -> GradScaler | None:
        """AMP 비활성화 시 학습 루프에 전달할 None을 반환합니다."""
        if not self.amp.enabled:
            return None
        return import_module("torch").amp.GradScaler("cuda", **vars(self.amp))

    def build_postprocessor(self) -> nn.Module:
        """검증과 추론에 사용할 후처리 객체를 생성합니다."""
        return _engine("rtv4").PostProcessor(**vars(self.postprocessor))

    def build_evaluator(self, coco_gt: COCO) -> Any:
        """파일 또는 메모리에서 준비한 검증용 COCO 정답 객체를 받습니다."""
        return _engine("data").CocoEvaluator(coco_gt, **asdict(self.evaluator))

    def _split(self, split: str) -> DataConfig:
        if split not in ("train", "val"):
            raise ValueError("split은 train 또는 val이어야 합니다.")
        return self.train if split == "train" else self.val

    def build_transforms(self, split: str = "train") -> nn.Module:
        """YAML에 지정한 순서로 변환 객체를 생성합니다."""
        transforms = _engine("data.transforms")
        options = asdict(self._split(split).transforms)
        ops = []
        for spec in options.pop("ops"):
            factory = getattr(transforms, spec.pop("type"))
            ops.append(factory(**spec))
        return transforms.Compose(ops=ops, **options)

    def build_collate(self, split: str = "train") -> Any:
        """배치마다 적용할 이미지 결합 및 증강을 구성합니다."""
        options = asdict(self._split(split).collate)
        return _engine("data").BatchImageCollateFunction(**options)

    def build_dataset(self, split: str = "train") -> Dataset:
        """선택한 분할의 이미지 폴더와 COCO 주석 경로로 Dataset을 생성합니다."""
        options = self._split(split).dataset
        if not options.img_folder or not options.ann_file:
            raise ValueError(f"{split}.dataset의 img_folder와 ann_file을 지정하세요.")
        return _engine("data").CocoDetection(
            transforms=self.build_transforms(split), **vars(options)
        )

    def build_dataloader(
        self, dataset: Dataset | None = None, *, split: str = "train"
    ) -> DataLoader:
        """외부 Dataset을 받거나 지정한 분할의 COCO Dataset을 새로 구성합니다."""
        options = self._split(split).loader
        if dataset is None:
            dataset = self.build_dataset(split)
        loader = _engine("data").DataLoader(
            dataset, collate_fn=self.build_collate(split), **vars(options)
        )
        loader.shuffle = options.shuffle
        return loader
