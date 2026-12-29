"""
RT-DETRv4의 모델 호출, 학습, 검증 및 객체 검출 API입니다.

설정은 RTDETRConfig가 관리하고 실행 객체는 RTDETRv4가 소유합니다.
RTDETRConfig로부터 각 필요 객체를 생성해 학습, 검출, 시험을 수행합니다.
동일 인스턴스의 학습·검증·검출은 순차 실행합니다.

작성자: 장민규
"""
from __future__ import annotations

import random
import re
from shutil import copyfile
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as TF

from config.config import RTDETR
from src.core.dataset_bank import LabelingDataset
from src.core.logger import logger
from src.core.build_config import RTDETRConfig


def _import_engine_module(module: str) -> ModuleType:
    """요청한 RT-DETR 엔진 모듈을 가져옵니다. 설정 파일을 읽을 때는 엔진을 로드하지 않습니다."""
    return import_module(f"externals.RT-DETRv4.engine.{module}")


# ---------------------------------------------------------------------------
# 설정 직렬화와 복원
# ---------------------------------------------------------------------------
def _serialize_config_value(value: Any) -> Any:
    """체크포인트에 저장할 설정을 weights_only로 읽을 수 있는 값으로 변환합니다."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {key: _serialize_config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_config_value(item) for item in value]
    return str(value) if isinstance(value, Path) else value


def _restore_config(target: Any, values: dict) -> None:
    """저장한 설정을 기존 dataclass의 타입 구조에 맞게 복원합니다."""
    for key, value in values.items():
        current = getattr(target, key)
        if is_dataclass(current):
            _restore_config(current, value)
        else:
            setattr(target, key, deepcopy(value))


# ---------------------------------------------------------------------------
# RT-DETR 탐지기
# ---------------------------------------------------------------------------
class RTDETRv4(nn.Module):
    def __init__(
        self, config: RTDETRConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        """RT-DETR 설정과 실행 장치를 정하고 검출 모델을 생성합니다. 학습 자원은 학습 시작 시 준비합니다."""
        super().__init__()
        self.train_dataset: LabelingDataset | None = None
        self.val_dataset: LabelingDataset | None = None
        self.config = deepcopy(config) if config is not None else RTDETRConfig().build_default_config()
        self.model = None
        self.postprocessor = None
        self.teacher = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.ema = None
        self.train_loader = None
        self.val_loader = None
        self.evaluator = None
        self.last_epoch = -1
        self.best_score = float('-inf')
        self._pending_validation = None
        self._interrupted = False
        self._inference_weights: tuple[Path, int, int] | None = None

        requested = device if device is not None else self.config.common.device
        if not requested:
            requested = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        device = torch.device(requested)
        if device.type == 'cuda' and not torch.cuda.is_available():
            logger.warning('CUDA를 사용할 수 없어 CPU로 실행합니다.')
            device = torch.device('cpu')
        self.prepare_model()
        self.to(device)
        if self.config.common.weights is not None:
            self.load_weights(self.config.common.weights, strict=False)

    @property
    def device(self) -> torch.device:
        """검출 모델의 파라미터가 올라가 있는 장치를 반환합니다."""
        return next(self.model.parameters()).device

    # ---------------------------------------------------------------------------
    # 모델·손실 함수·데이터 로더 준비
    # ---------------------------------------------------------------------------
    def prepare_model(self) -> None:
        """검출기를 생성합니다. Optimizer 생성 전 모델 구조를 확정합니다."""
        cfg = self.config
        torch.manual_seed(cfg.runtime.seed)
        options = deepcopy(cfg.student.backbone)
        factory = getattr(_import_engine_module('backbone'), cfg.student.backbone_type)
        pretrained = options.get('pretrained', False)
        if cfg.student.backbone_type == 'HGNetv2':
            options['pretrained'] = False
        backbone = factory(**options)
        if cfg.student.backbone_type == 'HGNetv2' and pretrained and cfg.common.weights is None:
            directory = Path(options.get('local_model_dir', 'pretrain/hgnetv2'))
            if not directory.is_absolute():
                directory = RTDETR / directory
            state = torch.hub.load_state_dict_from_url(
                factory.arch_configs[options['name']]['url'],
                model_dir=str(directory), map_location='cpu', weights_only=True,
            )
            backbone.load_state_dict(state)
        encoder = asdict(cfg.student.encoder)
        if not cfg.common.use_teacher:
            encoder['distill_teacher_dim'] = 0
        rtv4 = _import_engine_module('rtv4')
        self.model = rtv4.RTv4(
            backbone, rtv4.HybridEncoder(**encoder),
            rtv4.DFINETransformer(**asdict(cfg.student.decoder)),
        )
        self.model.train(self.training)

    def prepare_criterion(self) -> None:
        """학습 설정에 맞는 박스 매칭·손실 계산 객체가 없으면 생성해 모델 장치에 올립니다."""
        if self.criterion is None:
            cfg = self.config
            options = asdict(cfg.criterion)
            if not cfg.common.use_teacher:
                options['losses'] = [name for name in options['losses'] if name != 'distill']
                options['distill_adaptive_params'] = None
            rtv4 = _import_engine_module('rtv4')
            self.criterion = rtv4.RTv4Criterion(
                matcher=rtv4.HungarianMatcher(**asdict(cfg.matcher)), **options,
            ).to(self.device)

    def prepare_postprocessor(self) -> None:
        """검출 출력에서 박스·클래스·점수를 추출할 후처리 객체가 없으면 생성합니다."""
        if self.postprocessor is None:
            self.postprocessor = _import_engine_module('rtv4').PostProcessor(
                **asdict(self.config.postprocessor)
            ).to(self.device)

    def prepare_loader(self, split: str) -> None:
        """현재 회차의 데이터에 모델별 변환을 적용해 로더를 준비합니다."""
        if split not in ('train', 'val'):
            raise ValueError('split은 train 또는 val이어야 합니다.')
        dataset = self.train_dataset if split == 'train' else self.val_dataset
        version = self.config.runtime.dataset_version
        if dataset is None:
            raise ValueError('start_training_round()로 학습·검증 데이터와 버전을 전달하세요.')
        name = f'{split}_loader'
        if getattr(self, name) is not None:
            return
        cfg = getattr(self.config, split)
        transforms = _import_engine_module('data.transforms')
        options = asdict(cfg.transforms)
        ops = []
        for spec in options.pop('ops'):
            ops.append(getattr(transforms, spec.pop('type'))(**spec))
        data = _import_engine_module('data')
        dataset.transforms = transforms.Compose(ops=ops, **options)
        if not len(dataset):
            raise ValueError(f'버전 {version}의 {split} 데이터가 비어 있습니다.')
        for labels in dataset.labels.values():
            if any(label[1] >= self.config.student.decoder.num_classes for label in labels):
                raise ValueError('데이터의 클래스 ID가 모델 클래스 범위를 벗어납니다.')
        loader_options = asdict(cfg.loader)
        # worker가 없으면 PyTorch가 persistent_workers=True를 허용하지 않습니다.
        if loader_options['num_workers'] == 0:
            loader_options['persistent_workers'] = False
            loader_options['prefetch_factor'] = None
        loader_options['batch_size'] = min(loader_options['batch_size'], len(dataset))
        loader = data.DataLoader(
            dataset, collate_fn=data.BatchImageCollateFunction(**asdict(cfg.collate)),
            **loader_options,
        )
        loader.shuffle = cfg.loader.shuffle
        setattr(self, name, loader)

    # ---------------------------------------------------------------------------
    # 모델 실행
    # ---------------------------------------------------------------------------
    def train(self, mode: bool = True) -> RTDETRv4:
        """PyTorch 모드를 전환하되 고정 Teacher는 항상 평가 모드를 유지합니다."""
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def forward(
        self, x: torch.Tensor, targets: list[dict] | None = None,
        teacher_encoder_output: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """모델과 같은 장치의 RGB float BCHW Tensor를 받아 원시 출력을 반환합니다.

        입력은 [0, 1] 범위이며 입력 변경·장치 이동·모드 전환을 하지 않습니다.
        """
        return self.model(x, targets=targets, teacher_encoder_output=teacher_encoder_output)

    # ---------------------------------------------------------------------------
    # 학습과 검증
    # ---------------------------------------------------------------------------
    def start_training_round(
        self, dataset_version: int, train_dataset: LabelingDataset, val_dataset: LabelingDataset,
        *, output_dir: Path | None = None,
    ) -> None:
        """새 회차의 학습·검증 데이터와 버전을 등록하고 optimizer·로더·학습 이력을 초기화합니다.

        모델과 Teacher는 유지합니다. output_dir 미지정 시 파일을 저장하지 않으며,
        모델 구조를 바꾸려면 새 인스턴스가 필요합니다."""
        if type(dataset_version) is not int or dataset_version < 0:
            raise ValueError('데이터 버전은 0 이상의 정수여야 합니다.')
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config.runtime.dataset_version = dataset_version
        self.config.runtime.output_dir = output_dir
        for name in ('optimizer', 'scheduler', 'scaler', 'ema', 'criterion',
                     'train_loader', 'val_loader', 'evaluator'):
            setattr(self, name, None)
        self._pending_validation = None
        self._interrupted = False
        self.last_epoch = -1
        self.best_score = float('-inf')
        self._inference_weights = None

    def reuse_for_training(self, config: RTDETRConfig, weights: Path) -> bool:
        """구조가 같은 이전 모델만 재사용하고 선택한 가중치와 새 설정을 적용합니다."""
        current, requested = asdict(self.config.student), asdict(config.student)
        for student in (current, requested):
            student['backbone'].pop('pretrained', None)
        if (current != requested or self.config.classes != config.classes
                or self.config.common.use_teacher != config.common.use_teacher
                or self.config.common.teacher_type != config.common.teacher_type
                or self.config.teacher != config.teacher):
            return False
        self.prepare_inference(weights)
        self.config = deepcopy(config)
        self.postprocessor = None
        return True

    def fit(
        self, *, resume: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """등록된 학습 데이터로 RT-DETR을 학습하고 epoch별 학습·검증 결과를 반환합니다.

        설정된 주기와 마지막 epoch에 검증 및 체크포인트 저장을 수행합니다.
        resume은 설정과 실제 데이터가 같은 체크포인트에만 허용합니다.
        검증 중 취소는 재호출 시 검증을 이어가며, 배치 중 취소는 명시적 복원이 필요합니다."""
        if should_stop is not None and should_stop():
            raise InterruptedError('학습이 취소되었습니다.')
        if self._interrupted and resume is None:
            raise RuntimeError('배치 중단 후에는 체크포인트를 재개하거나 새 학습 회차를 시작하세요.')
        cfg = self.config
        if min(cfg.scheduler.total_epochs, cfg.runtime.checkpoint_freq, cfg.runtime.validation_freq) < 1:
            raise ValueError('epoch과 검증·체크포인트 주기는 양수여야 합니다.')
        self.prepare_loader('train')
        self.prepare_loader('val')
        self.prepare_criterion()
        if cfg.common.use_teacher and self.teacher is None:
            modules = {'DINOv3TeacherModel': 'rtv4.dinov3_teacher',
                       'DINOv2TeacherModel': 'rtv4.dinov2_teacher'}
            name = cfg.common.teacher_type
            self.teacher = getattr(_import_engine_module(modules[name]), name)(**cfg.teacher).to(self.device)
            self.teacher.requires_grad_(False).eval()
        if self.optimizer is None:
            remaining = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
            groups = []
            for options in deepcopy(cfg.common.optimizer_groups):
                pattern = re.compile(options.pop('params'))
                names = [name for name in remaining if pattern.search(name)]
                if names:
                    groups.append(dict(options, params=[remaining.pop(name) for name in names]))
            if remaining:
                groups.append({'params': list(remaining.values())})
            self.optimizer = getattr(torch.optim, cfg.common.optimizer_type)(groups, **cfg.optimizer)
            for group in self.optimizer.param_groups:
                group['initial_lr'] = group['lr']
        if self.scheduler is None:
            scheduler_options = asdict(cfg.scheduler)
            total_steps = len(self.train_loader) * cfg.scheduler.total_epochs
            # 작은 데이터셋도 warm-up 뒤 본 학습 구간에 진입하도록 최대 5%로 제한합니다.
            scheduler_options['warmup_iter'] = min(
                cfg.scheduler.warmup_iter, max(0, total_steps // 20),
            )
            self.scheduler = _import_engine_module('optim.lr_scheduler').FlatCosineLRScheduler(
                self.optimizer, iter_per_epoch=len(self.train_loader), **scheduler_options,
            )
        if cfg.common.use_ema and self.ema is None:
            self.ema = _import_engine_module('optim.ema').ModelEMA(self.model, **asdict(cfg.ema))
        if cfg.amp.enabled and self.device.type == 'cuda' and self.scaler is None:
            self.scaler = torch.cuda.amp.GradScaler(**asdict(cfg.amp))
        if resume is not None:
            self.load_checkpoint(resume)
        elif self.last_epoch < 0 and self._pending_validation is None:
            random.seed(cfg.runtime.seed)
            np.random.seed(cfg.runtime.seed)
            torch.manual_seed(cfg.runtime.seed)
        output = cfg.runtime.output_dir
        if output is not None:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
        history = []
        for epoch in range(self.last_epoch + 1, cfg.scheduler.total_epochs):
            if should_stop is not None and should_stop():
                raise InterruptedError('학습이 취소되었습니다.')
            if self._pending_validation is None:
                self._inference_weights = None
                self.train()
                self.train_loader.set_epoch(epoch)
                if self.ema is not None:
                    self.ema.to(self.device)
                try:
                    stats, gradients = _import_engine_module('solver.det_engine').train_one_epoch(
                        True, self.scheduler, self.model, self.criterion, self.train_loader,
                        self.optimizer, self.device, epoch, max_norm=cfg.runtime.clip_max_norm,
                        print_freq=cfg.runtime.print_freq, total_epochs=cfg.scheduler.total_epochs,
                        ema=self.ema, scaler=self.scaler, teacher_model=self.teacher,
                        should_stop=should_stop,
                    )
                except BaseException as exc:
                    self._interrupted = True
                    if isinstance(exc, SystemExit):
                        raise RuntimeError('학습 엔진이 비정상 손실로 중단했습니다.') from exc
                    raise
                self.update_distillation(epoch, gradients)
                self._pending_validation = stats
            final_epoch = epoch + 1 == cfg.scheduler.total_epochs
            validate = (epoch + 1) % cfg.runtime.validation_freq == 0 or final_epoch
            metrics = self.val(should_stop=should_stop) if validate else None
            if should_stop is not None and should_stop():
                raise InterruptedError('학습이 취소되었습니다.')
            score = metrics['coco_eval_bbox'][0] if metrics is not None else self.best_score
            improved = metrics is not None and score > self.best_score
            previous_epoch, previous_best = self.last_epoch, self.best_score
            self.last_epoch = epoch
            self.best_score = max(score, self.best_score)
            stats = self._pending_validation
            self._pending_validation = None
            try:
                save_periodic = (epoch + 1) % cfg.runtime.checkpoint_freq == 0 or final_epoch
                if output is not None and (save_periodic or improved):
                    path = output / ('last.pth' if save_periodic else f'best_v{cfg.runtime.dataset_version}.pth')
                    self.save_checkpoint(path)
                    copies = []
                    if save_periodic:
                        copies.append(output / f'checkpoint{epoch:04}.pth')
                        if improved:
                            copies.append(output / f'best_v{cfg.runtime.dataset_version}.pth')
                    # GPU 상태 직렬화는 한 번만 하고 동일한 스냅샷을 원자적으로 복사합니다.
                    for destination in copies:
                        temporary = destination.with_suffix('.pth.tmp')
                        try:
                            copyfile(path, temporary)
                            temporary.replace(destination)
                        finally:
                            temporary.unlink(missing_ok=True)
            except Exception:
                self.last_epoch, self.best_score = previous_epoch, previous_best
                self._pending_validation = stats
                raise
            history.append(dict(epoch=epoch, train=stats, val=metrics))
            logger.info('Training progress: [%d/%d epochs]', epoch + 1, cfg.scheduler.total_epochs)
            if progress is not None:
                progress(epoch + 1, cfg.scheduler.total_epochs)
        return history

    def update_distillation(self, epoch: int, gradients: list[float]) -> None:
        """관측한 encoder gradient 비율로 다음 epoch의 증류 가중치를 조정합니다."""
        params = self.criterion.distill_adaptive_params
        if not self.config.common.use_teacher or not params or not params.get('enabled'):
            return
        percentage = sum(gradients) / len(gradients) if gradients else 0.0
        weight = self.criterion.weight_dict['loss_distill']
        stop = self.config.train.collate.stop_epoch
        if percentage < 1e-6 or (stop is not None and epoch >= stop):
            weight = params.get('default_weight', weight)
        elif not params['rho'] - params['delta'] <= percentage <= params['rho'] + params['delta']:
            target = params['rho'] + (
                params['delta'] if percentage < params['rho'] else -params['delta']
            )
            current, target = percentage / 100, target / 100
            if 0 < current < 1 and 0 < target < 1 and weight > 1e-6:
                ratio = target * (1 - current) / (current * (1 - target))
                weight *= min(10, max(0.1, ratio))
        self.criterion.weight_dict['loss_distill'] = weight

    def val(
        self, use_ema: bool = True,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """검증 데이터를 평가하고 COCO AP·손실·정밀도·재현율을 반환합니다."""
        self.prepare_criterion()
        self.prepare_postprocessor()
        self.prepare_loader('val')
        if self.evaluator is None:
            self.evaluator = _import_engine_module('data').CocoEvaluator(
                self.val_loader.dataset.build_coco(self.config.student.decoder.num_classes),
                **asdict(self.config.evaluator),
            )
        model = self.model
        if use_ema and self.ema is not None:
            self.ema.to(self.device)
            model = self.ema.module
        previous_mode = self.training
        self.eval()
        try:
            stats, _ = _import_engine_module('solver.det_engine').evaluate(
                model, self.criterion, self.postprocessor, self.val_loader,
                self.evaluator, self.device,
                conf_threshold=self.config.runtime.conf_threshold,
                iou_threshold=self.config.runtime.iou_threshold,
                should_stop=should_stop,
                use_amp=self.config.amp.enabled and self.device.type == 'cuda',
            )
            return stats
        finally:
            self.train(previous_mode)

    # ---------------------------------------------------------------------------
    # 추론
    # ---------------------------------------------------------------------------
    def uses_checkpoint(self, weights: Path) -> bool:
        """현재 추론 모델이 같은 체크포인트 파일에서 로드됐는지 확인합니다."""
        path = Path(weights).resolve()
        stat = path.stat()
        return self._inference_weights == (path, stat.st_mtime_ns, stat.st_size)

    def prepare_inference(self, weights: Path) -> None:
        """선택한 가중치를 적용하고 학습 자원을 정리합니다. 같은 파일은 재로드하지 않습니다."""
        path = Path(weights).resolve()
        stat = path.stat()
        identity = (path, stat.st_mtime_ns, stat.st_size)
        if self._inference_weights == identity:
            return
        self.optimizer = self.scheduler = self.scaler = None
        self.load_weights(path)
        self.ema = self.criterion = self.evaluator = self.teacher = None
        self.train_loader = self.val_loader = None
        self.train_dataset = self.val_dataset = None
        self._inference_weights = identity
        self.eval()

    @torch.inference_mode()
    def predict(
        self, images: Image.Image | list[Image.Image], confidence: float = 0.5,
        use_ema: bool = True,
    ) -> list[dict[str, torch.Tensor]]:
        """PIL 이미지를 검출해 원본 픽셀 XYXY 박스·클래스·점수를 CPU로 반환합니다."""
        if not 0 <= confidence <= 1:
            raise ValueError('confidence는 0~1이어야 합니다.')
        if isinstance(images, Image.Image):
            images = [images]
        if not images or not all(isinstance(image, Image.Image) for image in images):
            raise ValueError('PIL 이미지 또는 비어 있지 않은 PIL 이미지 목록이 필요합니다.')
        self.prepare_postprocessor()
        size = self.config.student.encoder.eval_spatial_size
        dtype = next(self.model.parameters()).dtype
        inputs = torch.stack([
            TF.to_tensor(TF.resize(image.convert('RGB'), size)) for image in images
        ]).to(device=self.device, dtype=dtype)
        sizes = torch.tensor([image.size for image in images], device=self.device)
        previous_mode = self.training
        self.eval()
        try:
            if use_ema and self.ema is not None:
                self.ema.to(device=self.device, dtype=dtype)
                outputs = self.ema.module(inputs)
            else:
                outputs = self(inputs)
            results = self.postprocessor(outputs, sizes)
            predictions = []
            for result in results:
                keep = result['scores'] >= confidence
                predictions.append({key: value[keep].cpu() for key, value in result.items()})
            return predictions
        finally:
            self.train(previous_mode)

    # ---------------------------------------------------------------------------
    # 가중치와 체크포인트
    # ---------------------------------------------------------------------------
    def load_weights(self, path: Path, strict: bool = True, use_ema: bool = True) -> None:
        """검출 가중치를 로드합니다. strict=False는 이름·shape가 맞는 항목만 적용합니다."""
        if self.optimizer is not None:
            raise RuntimeError('학습 상태가 있는 모델에는 load_checkpoint를 사용하세요.')
        self._inference_weights = None
        state = torch.load(path, map_location='cpu', weights_only=True)
        if use_ema and state.get('ema') is not None:
            state = state['ema']['module']
        else:
            state = state.get('model', state)
        if not strict:
            current = self.model.state_dict()
            matched = {key: value for key, value in state.items()
                       if key in current and current[key].shape == value.shape}
            if not matched:
                raise ValueError('현재 모델과 일치하는 가중치가 없습니다.')
            if len(matched) != len(current) or len(matched) != len(state):
                logger.warning('일치하는 가중치 %d/%d개를 로드합니다.', len(matched), len(current))
            state = matched
        self.model.load_state_dict(state, strict=strict)

    @classmethod
    def from_checkpoint(
        cls, path: Path, device: str | torch.device | None = None, use_ema: bool = True,
    ) -> RTDETRv4:
        """저장된 모델 설정으로 객체를 생성하고 검출용 가중치를 복원합니다."""
        state = torch.load(path, map_location='cpu', weights_only=True)
        cfg = RTDETRConfig().build_default_config()
        _restore_config(cfg, state['config'])
        weights, pretrained = cfg.common.weights, cfg.student.backbone.get('pretrained')
        cfg.common.weights = None
        if pretrained is not None:
            cfg.student.backbone['pretrained'] = False
        instance = cls(cfg, device=device)
        instance.config.common.weights = weights
        if pretrained is not None:
            instance.config.student.backbone['pretrained'] = pretrained
        instance.model.load_state_dict(
            state['ema']['module'] if use_ema and state['ema'] is not None else state['model']
        )
        path = Path(path).resolve()
        stat = path.stat()
        if use_ema:
            instance._inference_weights = (path, stat.st_mtime_ns, stat.st_size)
        instance.eval()
        return instance

    def load_checkpoint(self, path: Path) -> None:
        """fit에서 준비한 객체에 학습 상태를 복원합니다. 설정이 다르면 실패합니다."""
        if self.optimizer is None or self.train_loader is None:
            raise RuntimeError('이어 학습은 fit(resume=path)로 실행하세요.')
        self._inference_weights = None
        state = torch.load(path, map_location='cpu', weights_only=True)
        current = {key: _serialize_config_value(value) for key, value in vars(self.config).items()}
        if state['config'] != current or state['batches'] != len(self.train_loader):
            raise ValueError('이어 학습의 설정과 배치 수는 저장된 값과 같아야 합니다.')
        if state.get('data_signature') != self._data_signature(refresh=True):
            raise ValueError('체크포인트와 현재 이미지·라벨·분할이 다릅니다.')
        if state['optimizer'] is None:
            raise ValueError('학습 상태가 없는 체크포인트입니다.')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        if self.ema is not None:
            self.ema.load_state_dict(state['ema'])
            self.ema.before_start = state['ema_before_start']
        if self.scaler is not None and state['scaler'] is not None:
            self.scaler.load_state_dict(state['scaler'])
        self.criterion.weight_dict.update(state['criterion_weights'])
        self._interrupted = False
        self._pending_validation = None
        self.last_epoch = state['epoch']
        self.best_score = state['best_score']
        torch.set_rng_state(state['torch_rng'])
        random.setstate(state['python_rng'])
        rng = state['numpy_rng']
        np.random.set_state((rng[0], np.array(rng[1], dtype=np.uint32), *rng[2:]))
        if self.device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])

    def save_checkpoint(self, path: Path) -> None:
        """모델 구성·가중치·학습 상태·난수 상태를 저장합니다. Teacher 가중치는 제외합니다."""
        if self._interrupted or self._pending_validation is not None:
            raise RuntimeError('미완료 학습 상태는 체크포인트로 저장할 수 없습니다.')
        config = {key: _serialize_config_value(value) for key, value in vars(self.config).items()}
        numpy_state = np.random.get_state()
        state = dict(
            config=config, model=self.model.state_dict(),
            epoch=self.last_epoch, best_score=self.best_score,
            data_signature=self._data_signature(),
            optimizer=self.optimizer.state_dict() if self.optimizer is not None else None,
            ema=self.ema.state_dict() if self.ema is not None else None,
            ema_before_start=self.ema.before_start if self.ema is not None else None,
            scaler=self.scaler.state_dict() if self.scaler is not None else None,
            criterion_weights=self.criterion.weight_dict if self.criterion is not None else None,
            batches=len(self.train_loader) if self.train_loader is not None else None,
            torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
            numpy_rng=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None,
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        try:
            torch.save(state, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _data_signature(self, refresh: bool = False) -> dict[str, str] | None:
        """준비한 Dataset 스냅샷의 이미지·라벨·분할 식별 정보를 반환합니다."""
        if self.train_loader is None or self.val_loader is None:
            return None
        datasets = {name: getattr(self, f'{name}_loader').dataset for name in ('train', 'val')}
        return {name: data.fingerprint() if refresh else data.signature
                for name, data in datasets.items()}
