"""
오토라벨링에 사용하는 데이터셋과 검출 모델을 준비합니다.

autolabel_pipeline.py에서 해당 클래스를 소유하고 필요한 데이터셋 및 모델을 준비합니다.
"""
from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

from config import config
from src.core.dataset_bank import DatasetBank, DatasetRecords
from src.core.label_io import save_review_csv
from src.model.pet_dino.pet_dino import PETDINO
from src.core.build_config import RTDETRConfig
from src.model.rtdetr.rtdetr import RTDETRv4


if TYPE_CHECKING:
    from src.core.autolabel_pipeline import AutolabelSequence


class PreparePipeline:
    """파이프라인이 소유한 Bank와 모델을 현재 작업에 맞게 준비합니다."""

    # ---------------------------------------------------------------------------
    # 데이터셋 준비
    # ---------------------------------------------------------------------------
    def prepare_dataset(
        self, step: AutolabelSequence, records: DatasetRecords | None = None, options: dict | None = None,
    ) -> None:
        """받은 이미지별 상태와 라벨로 해당 단계에 필요한 Bank와 분할을 준비합니다."""
        options = options or {}
        ratio = options.get("validation_ratio", .2)
        seed = options.get("seed", config.RANDOM_SEED)
        S = type(step)
        match step:
            case S.PROMPT_GENERATE | S.TRAIN:
                if self.bank is None or (self.prev_step == S.READY and records is not None):
                    if records is None:
                        raise ValueError("데이터셋 초기화에 이미지 레코드가 필요합니다.")
                    self.bank = DatasetBank(records, validation_ratio=ratio, seed=seed)
                else:
                    return
                split = self.bank.current_split
                self.dataset_updated.emit(self.bank.current_version, len(split.train_indices) + len(split.val_indices))
            case S.REVIEW:
                if "review_rows" in options:
                    save_review_csv(options["review_csv"], options["review_rows"])
                self.reviewed_images = self.bank.create_version(
                    records or {}, validation_ratio=ratio, seed=seed,
                )
                version = self.bank.current_version
                if options.get("finalize"):
                    for idx, record in enumerate(self.bank.records):
                        if record.image_path in self.reviewed_images:
                            self.full_labels_ready.emit(idx, record.labels.copy(), "confirmed")
                split = self.bank.current_split
                self.dataset_updated.emit(version, len(split.train_indices) + len(split.val_indices))

    # ---------------------------------------------------------------------------
    # PET-DINO 준비
    # ---------------------------------------------------------------------------
    def prepare_pet_dino(self, options: dict) -> PETDINO:
        """PET-DINO를 준비하고 현재 확정 박스를 이번 추론의 시각 프롬프트로 등록합니다."""
        paths = (options["prompt_weights"], options["bert_path"])
        if self.pet_dino is None or self.pet_dino_paths != paths:
            self.pet_dino = None
            self.pet_dino = PETDINO(*paths)
            self.pet_dino_paths = paths
        references = [(r.image_path, r.labels) for r in self.bank.records if r.labels]
        self.pet_dino.prepare_prompts(references, margin=options.get("prompt_margin", 0))
        return self.pet_dino

    # ---------------------------------------------------------------------------
    # RT-DETR 준비
    # ---------------------------------------------------------------------------
    def prepare_rtdetr(self, options: dict, *, train_size: int | None = None) -> RTDETRv4:
        """추론 가중치를 준비하거나, 학습 이미지 수에 맞춰 학습 회차의 모델을 구성합니다."""
        if train_size is None:
            if self.detector is None:
                self.detector = RTDETRv4.from_checkpoint(options["weights"])
            else:
                self.detector.prepare_inference(options["weights"])
            return self.detector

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
            if self.detector is not None and self.detector.reuse_for_training(cfg, options["weights"]):
                return self.detector
        else:
            size = options["selection"]["model_size"]
            cfg.common.weights = options.get("models_dir", config.MODELS) / f"RTv4-{size}-hgnet.pth"
        self.detector = None
        self.detector = RTDETRv4(cfg)
        return self.detector
