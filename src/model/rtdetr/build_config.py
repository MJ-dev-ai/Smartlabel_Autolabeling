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

from dataclasses import dataclass, field, replace
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from config.config import RTDETR


def _import_engine_module(module: str) -> ModuleType:
    """요청한 RT-DETR 엔진 모듈을 가져옵니다. 설정 파일을 읽을 때는 엔진을 로드하지 않습니다."""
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
    dataset_version: int | None = None
    validation_ratio: float = 0.2
    validation_freq: int = 10


class RTDETRConfig:
    """빌드 함수를 명시적으로 호출하여 Default, Fast, Accurate 설정을 구성합니다."""

    @classmethod
    def from_selection(
        cls, mode: str = "default", model_size: str = "S", imgsz: int = 544,
        *, classes: list[str] | None = None,
    ) -> RTDETRConfig:
        """모드·모델·해상도·클래스를 한 번 확정한 실행 설정을 반환합니다."""
        mode = mode.lower()
        if mode not in ("default", "fast", "accurate") or model_size not in ("S", "M", "L"):
            raise ValueError("학습 모드와 모델 크기를 확인하세요.")
        expected = {"fast": "S", "accurate": "L"}.get(mode)
        if expected is not None and model_size != expected:
            raise ValueError(f"{mode} 모드는 {expected} 모델을 사용합니다.")
        if type(imgsz) is not int or imgsz < 64 or imgsz % 32:
            raise ValueError("입력 크기는 64 이상의 32 배수여야 합니다.")
        cfg = cls()
        if model_size == "S":
            cfg.build_fast_config()
        elif model_size == "L":
            cfg.build_accurate_config()
        else:
            cfg.build_default_config(RTDETR / "configs/medium.yml")
        cfg.student.encoder.eval_spatial_size = [imgsz, imgsz]
        cfg.student.decoder.eval_spatial_size = [imgsz, imgsz]
        if classes is not None:
            if not classes or not all(isinstance(name, str) and name.strip() for name in classes):
                raise ValueError("클래스 목록을 확인하세요.")
            cfg.student.decoder.num_classes = len(classes)
            cfg.criterion.num_classes = len(classes)
            cfg.postprocessor.num_classes = len(classes)
            cfg.classes = classes.copy()
        for split in (cfg.train, cfg.val):
            split.collate.base_size = imgsz
            for op in split.transforms.ops:
                if op["type"] == "Resize":
                    op["size"] = [imgsz, imgsz]
                elif op["type"] == "Mosaic":
                    op["output_size"] = imgsz // 2
        return cfg

    def build_fast_config(self, path: Path | None = None) -> RTDETRConfig:
        """현재 Config에 기본 설정을 채운 뒤 Fast YAML의 모델 구조를 적용하고 자신을 반환합니다."""
        self.build_default_config(path)
        with (RTDETR / "configs/fast.yml").open(encoding="utf-8") as file:
            cfg = yaml.safe_load(file)
        self.student.backbone_type = cfg["RTv4"]["backbone"]
        self.student.backbone.update(cfg["HGNetv2"])
        self.student.encoder = replace(self.student.encoder, **cfg["HybridEncoder"])
        self.student.decoder = replace(self.student.decoder, **cfg["DFINETransformer"])
        return self

    def build_accurate_config(self, path: Path | None = None) -> RTDETRConfig:
        """현재 Config에 기본 설정을 채운 뒤 Accurate YAML의 모델·증류 설정을 적용하고 자신을 반환합니다."""
        self.build_default_config(path)
        with (RTDETR / "configs/accurate.yml").open(encoding="utf-8") as file:
            cfg = yaml.safe_load(file)
        self.student.backbone_type = cfg["RTv4"]["backbone"]
        self.student.backbone.update(cfg["HGNetv2"])
        self.student.encoder = replace(self.student.encoder, **cfg["HybridEncoder"])
        self.student.decoder = replace(self.student.decoder, **cfg["DFINETransformer"])
        self.criterion.weight_dict.update(cfg["RTv4Criterion"]["weight_dict"])
        if self.criterion.distill_adaptive_params is not None:
            self.criterion.distill_adaptive_params.update(
                cfg["RTv4Criterion"]["distill_adaptive_params"]
            )
        return self

    def build_default_config(self, path: Path | None = None) -> RTDETRConfig:
        """기본 YAML과 추가 설정 파일을 읽어 현재 Config의 항목을 채우고 자신을 반환합니다."""
        cfg = {}
        files = [RTDETR / "configs/defaults.yml"]
        if path is not None:
            files.append(path)
        # include 파일을 먼저 읽고 해당 파일의 설정을 덮어씁니다.
        pending = list(reversed(files))
        while pending:
            source = pending.pop()
            if isinstance(source, Path):
                with source.open(encoding="utf-8") as file:
                    settings = yaml.safe_load(file)
                if not isinstance(settings, dict):
                    raise ValueError(f"설정 YAML은 매핑이어야 합니다: {source}")
                includes = settings.pop("__include__", [])
                pending.append(settings)
                pending.extend(source.parent / name for name in reversed(includes))
                continue
            sections = [(cfg, source)]
            while sections:
                target, settings = sections.pop()
                for key, value in settings.items():
                    if isinstance(value, dict) and isinstance(target.get(key), dict):
                        sections.append((target[key], value))
                    else:
                        target[key] = value

        self.classes = list(cfg.get("classes", []))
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
        for split in ("train", "val"):
            loader = cfg[f"{split}_dataloader"]
            transforms = loader.pop("dataset")["transforms"]
            collate = loader.pop("collate_fn")
            for options in (loader, transforms, collate):
                options.pop("type")
            loader["batch_size"] = loader.pop("total_batch_size")
            setattr(self, split, DataConfig(
                loader=DataLoaderConfig(**loader),
                transforms=AugmentationConfig(**transforms),
                collate=CollateConfig(**collate),
            ))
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
            dataset_version=cfg.get("dataset_version"),
            validation_ratio=cfg.get("validation_ratio", 0.2),
            validation_freq=cfg.get("validation_freq", 10),
        )
        return self
