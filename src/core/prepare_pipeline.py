"""오토라벨링 단계에 필요한 데이터셋, 시각 프롬프트와 학습 설정을 준비합니다."""
from __future__ import annotations

from math import ceil
from pathlib import Path

from config import config
from src.core.build_config import RTDETRConfig
from src.core.dataset_bank import DatasetBank, DatasetRecords
from src.core.label_io import save_review_csv
from src.model.pet_dino.pet_dino import PETDINO


def prepare_dataset(records: DatasetRecords, options: dict) -> DatasetBank:
    """이미지 레코드로 초기 학습·검증 분할을 구성합니다."""
    return DatasetBank(
        records, validation_ratio=options.get("validation_ratio", .2),
        seed=options.get("seed", config.RANDOM_SEED),
    )


def apply_dataset_review(bank: DatasetBank, records: DatasetRecords, options: dict) -> set[Path]:
    """검수 결과를 저장하고 새 데이터셋 버전에 반영된 이미지 경로를 반환합니다."""
    if "review_rows" in options:
        save_review_csv(options["review_csv"], options["review_rows"])
    return bank.create_version(
        records, validation_ratio=options.get("validation_ratio", .2),
        seed=options.get("seed", config.RANDOM_SEED),
    )


def prepare_visual_prompts(model: PETDINO, bank: DatasetBank, margin: int) -> None:
    """현재 확정 박스를 이번 추론의 시각 프롬프트로 등록합니다."""
    references = [(r.image_path, r.labels) for r in bank.records if r.labels]
    model.prepare_prompts(references, margin=margin)


def prepare_training_config(options: dict, train_size: int) -> RTDETRConfig:
    """학습 이미지 수와 가중치 선택에 맞춰 이번 회차의 설정을 구성합니다."""
    if train_size < 1:
        raise ValueError("학습 이미지는 한 장 이상이어야 합니다.")
    cfg = RTDETRConfig.from_selection(**options["selection"])
    cfg.runtime.output_dir = options["output_dir"]
    cfg.runtime.seed = config.RANDOM_SEED
    cfg.train.loader.batch_size = options.get("batch_size", cfg.train.loader.batch_size)
    cfg.optimizer["lr"] = options.get("lr", cfg.optimizer["lr"])
    for group in cfg.common.optimizer_groups:
        if "lr" in group and "backbone" in group["params"]:
            group["lr"] = options.get("backbone_lr", group["lr"])
    cfg.runtime.validation_freq = options.get("validation_freq", cfg.runtime.validation_freq)
    cfg.runtime.checkpoint_freq = options.get("checkpoint_freq", cfg.runtime.checkpoint_freq)
    cfg.train.loader.drop_last = False
    batch_size = min(cfg.train.loader.batch_size, train_size)
    batches = ceil(train_size / batch_size)
    previous_epochs = cfg.scheduler.total_epochs
    steps = options.get("target_steps", config.TRAIN_TARGET_STEPS)
    max_epochs = options.get("max_epochs", config.TRAIN_MAX_EPOCHS)
    cfg.scheduler.total_epochs = min(max_epochs, max(1, ceil(steps / batches)))
    ratio = cfg.scheduler.total_epochs / previous_epochs
    cfg.scheduler.flat_epochs = int(cfg.scheduler.flat_epochs * ratio)
    cfg.scheduler.no_aug_epochs = int(cfg.scheduler.no_aug_epochs * ratio)
    if cfg.train.transforms.policy is not None:
        epochs = cfg.train.transforms.policy['epoch']
        cfg.train.transforms.policy['epoch'] = ([int(e * ratio) for e in epochs]
                                                 if isinstance(epochs, list) else int(epochs * ratio))
    if cfg.train.collate.stop_epoch is not None:
        cfg.train.collate.stop_epoch = int(cfg.train.collate.stop_epoch * ratio)
    cfg.train.collate.mixup_epochs = [int(e * ratio) for e in cfg.train.collate.mixup_epochs]
    if options["weights"]:
        cfg.common.weights = options["weights"]
        lr_ratio = options.get("retrain_ratio", config.RETRAIN_LR_RATIO)
        cfg.optimizer["lr"] *= lr_ratio
        for group in cfg.common.optimizer_groups:
            if 'lr' in group:
                group["lr"] *= lr_ratio
    else:
        size = options["selection"]["model_size"]
        cfg.common.weights = options.get("models_dir", config.MODELS) / f"RTv4-{size}-hgnet.pth"
    return cfg
