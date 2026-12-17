"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import sys
import math
from typing import Iterable

import torch
import torch.amp
from ..misc.progress import RunProgress
from torchvision.ops import box_convert, box_iou
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils

def _compute_encoder_transformer_grad_percentage(model: torch.nn.Module) -> float:
    """Compute percentage of gradients attributed to encoder transformer only.
    This avoids collecting/printing any other stats for speed.
    """
    totals, encoder = [], []
    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        val = grad.detach().abs().sum()
        totals.append(val)
        # Support both DDP ('module.') and non-DDP naming
        if name.removeprefix('module.').startswith('encoder.encoder'):
            encoder.append(val)
    if not totals:
        return 0.0
    total = torch.stack(totals).sum()
    enc = torch.stack(encoder).sum() if encoder else total.new_zeros(())
    total_l1, enc_l1 = torch.stack((total, enc)).tolist()
    if total_l1 <= 0.0 or not math.isfinite(total_l1):
        return 0.0
    return 100.0 * enc_l1 / total_l1


def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    total_epochs = kwargs.get('total_epochs')
    header = f'Epoch {epoch + 1}'
    if total_epochs is not None:
        header += f'/{total_epochs}'
    main_process = dist_utils.is_main_process()
    interactive = sys.stderr.isatty()

    print_freq = max(1, kwargs.get('print_freq', 10))
    console_file = kwargs.get('console_file')
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler :Warmup = kwargs.get('lr_warmup_scheduler', None)

    # Gradient Analysis
    encoder_grad_percentages = []
    cur_iters = epoch * len(data_loader)

    teacher_model = kwargs.get('teacher_model', None)
    should_stop = kwargs.get('should_stop')
    autocast_device_type = device.type if isinstance(device, torch.device) else torch.device(device).type

    # Keep one progress line per epoch; redirected logs get only the summary.
    with RunProgress(
        data_loader, desc=header, total=len(data_loader), unit='batch',
        dynamic_ncols=True, leave=True, mininterval=0.5,
        disable=not main_process, screen=interactive, file=sys.stderr,
        console_file=console_file,
    ) as progress:
        for i, (samples, targets) in enumerate(progress):
            if should_stop is not None and should_stop():
                raise InterruptedError('학습이 취소되었습니다.')
            if self_lr_scheduler:
                optimizer = lr_scheduler.step(cur_iters + i, optimizer)
            samples = samples.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            global_step = epoch * len(data_loader) + i
            metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))

            teacher_encoder_output_for_distillation = None
            if teacher_model is not None:
                with torch.no_grad(), torch.autocast(
                    device_type=autocast_device_type, enabled=scaler is not None,
                ):
                    teacher_encoder_output_for_distillation = teacher_model(samples).detach()

            if scaler is not None:
                with torch.autocast(device_type=autocast_device_type, cache_enabled=True):
                    outputs = model(samples, targets=targets,
                                    teacher_encoder_output=teacher_encoder_output_for_distillation)

                if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                    print(outputs['pred_boxes'])
                    state = model.state_dict()
                    new_state = {}
                    for key, value in model.state_dict().items():
                        new_key = key.replace('module.', '')
                        state[new_key] = value
                    new_state['model'] = state
                    dist_utils.save_on_master(new_state, "./NaN.pth")

                with torch.autocast(device_type=autocast_device_type, enabled=False):
                    loss_dict = criterion(outputs, targets, **metas)

                loss = sum(loss_dict.values())
                scaler.scale(loss).backward()

                if max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                # Collect gradient
                if dist_utils.is_main_process() and hasattr(criterion, 'distill_adaptive_params') and \
                   getattr(criterion, 'distill_adaptive_params') and \
                   criterion.distill_adaptive_params.get('enabled', False):
                    pct = _compute_encoder_transformer_grad_percentage(model)
                    encoder_grad_percentages.append(pct)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            else:
                outputs = model(samples, targets=targets,
                                teacher_encoder_output=teacher_encoder_output_for_distillation) # NEW kwarg
                loss_dict = criterion(outputs, targets, **metas)

                loss : torch.Tensor = sum(loss_dict.values())
                optimizer.zero_grad()
                loss.backward()

                # Collect gradient
                if dist_utils.is_main_process() and hasattr(criterion, 'distill_adaptive_params') and \
                   getattr(criterion, 'distill_adaptive_params') and \
                   criterion.distill_adaptive_params.get('enabled', False):
                    pct = _compute_encoder_transformer_grad_percentage(model)
                    encoder_grad_percentages.append(pct)

                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                optimizer.step()

            # ema
            if ema is not None:
                ema.update(model)

            if not self_lr_scheduler:
                if lr_warmup_scheduler is not None:
                    lr_warmup_scheduler.step()

            loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
            loss_value_tensor = sum(loss_dict_reduced.values())

            values = torch.stack([loss_value_tensor, *loss_dict_reduced.values()]).detach().tolist()
            loss_value = values[0]
            loss_dict_reduced = dict(zip(loss_dict_reduced, values[1:]))

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                print(loss_dict_reduced)
                sys.exit(1)

            metric_logger.update(loss=loss_value, **loss_dict_reduced)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

            if main_process and ((i + 1) % print_freq == 0 or i + 1 == len(data_loader)):
                progress.set_postfix(
                    {
                        name: f"{metric_logger.meters[f'loss_{name}'].global_avg:.4f}"
                        for name in ('mal', 'bbox', 'giou')
                        if f'loss_{name}' in metric_logger.meters
                    },
                    refresh=False,
                )

            if writer and dist_utils.is_main_process() and global_step % 10 == 0:
                writer.add_scalar('Loss/total', loss_value, global_step)
                for j, pg in enumerate(optimizer.param_groups):
                    writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
                for k, v in loss_dict_reduced.items():
                    writer.add_scalar(f'Loss/{k}', v, global_step)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if main_process and not interactive and 'loss' in metric_logger.meters:
        print(f"{header} completed | loss={metric_logger.meters['loss'].global_avg:.4f} "
              f"| lr={optimizer.param_groups[0]['lr']:.6g}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, encoder_grad_percentages


def _target_boxes_in_original_size(target):
    """Return target XYXY boxes scaled to the image's original dimensions."""
    boxes = target["boxes"].detach().as_subclass(torch.Tensor)
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)

    canvas_size = getattr(target["boxes"], "canvas_size", None)
    if canvas_size is None:
        canvas_size = target.get("size", (target["orig_size"][1], target["orig_size"][0]))

    canvas_h, canvas_w = (float(canvas_size[0]), float(canvas_size[1]))
    orig_w, orig_h = (float(target["orig_size"][0]), float(target["orig_size"][1]))
    scale = boxes.new_tensor([orig_w / canvas_w, orig_h / canvas_h,
                              orig_w / canvas_w, orig_h / canvas_h])
    return boxes * scale


def _targets_for_validation_loss(targets):
    """Convert validation XYXY pixel boxes to normalized CXCYWH copies."""
    converted = []
    for target in targets:
        loss_target = dict(target)
        boxes = target["boxes"].detach().as_subclass(torch.Tensor)
        canvas_size = getattr(target["boxes"], "canvas_size", None)
        if canvas_size is None:
            canvas_size = target.get("size", (target["orig_size"][1], target["orig_size"][0]))
        canvas_h, canvas_w = (float(canvas_size[0]), float(canvas_size[1]))
        boxes = box_convert(boxes, in_fmt="xyxy", out_fmt="cxcywh")
        boxes = boxes / boxes.new_tensor([canvas_w, canvas_h, canvas_w, canvas_h])
        loss_target["boxes"] = boxes
        converted.append(loss_target)
    return converted


def _match_detections(result, target, conf_threshold, iou_threshold):
    """Greedily match fixed-threshold predictions to GT and return TP/FP/FN."""
    keep = result["scores"] >= conf_threshold
    pred_boxes = result["boxes"][keep]
    pred_labels = result["labels"][keep]
    pred_scores = result["scores"][keep]
    gt_boxes = _target_boxes_in_original_size(target)
    gt_labels = target["labels"]

    if pred_boxes.numel() == 0:
        return 0, 0, int(gt_boxes.shape[0])
    if gt_boxes.numel() == 0:
        return 0, int(pred_boxes.shape[0]), 0

    order = torch.argsort(pred_scores, descending=True)
    matched_gt = torch.zeros(gt_boxes.shape[0], dtype=torch.bool, device=gt_boxes.device)
    tp = 0
    fp = 0

    for pred_index in order:
        same_class = (gt_labels == pred_labels[pred_index]) & (~matched_gt)
        candidate_indices = torch.nonzero(same_class, as_tuple=False).flatten()
        if candidate_indices.numel() == 0:
            fp += 1
            continue

        ious = box_iou(
            pred_boxes[pred_index].reshape(1, 4),
            gt_boxes[candidate_indices],
        ).squeeze(0)
        best_iou, best_local_index = ious.max(dim=0)
        if float(best_iou) >= iou_threshold:
            matched_gt[candidate_indices[best_local_index]] = True
            tp += 1
        else:
            fp += 1

    fn = int((~matched_gt).sum().item())
    return tp, fp, fn


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    postprocessor,
    data_loader,
    coco_evaluator: CocoEvaluator,
    device,
    conf_threshold=0.5,
    iou_threshold=0.5,
    console_file=None,
    report_predictions=None,
    should_stop=None,
    use_amp=False,
):
    """Evaluate once; optionally retain detached CPU predictions for a final report.

    report_predictions is caller-owned and updated by image ID. Ordinary epoch
    evaluation leaves it unset and retains no extra predictions.
    """
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    main_process = dist_utils.is_main_process()
    interactive = sys.stderr.isatty()

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessor.keys())
    iou_types = coco_evaluator.iou_types
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    detection_counts = torch.zeros(3, dtype=torch.float64, device=device)

    with RunProgress(
        data_loader, desc='Val', total=len(data_loader), unit='batch',
        dynamic_ncols=True, leave=True, mininterval=0.5,
        disable=not main_process, screen=interactive, file=sys.stderr,
        console_file=console_file,
    ) as progress:
        for i, (samples, targets) in enumerate(progress):
            if should_stop is not None and should_stop():
                raise InterruptedError('검증이 취소되었습니다.')
            samples = samples.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(samples)
            outputs = {key: value.float() if isinstance(value, torch.Tensor) else value
                       for key, value in outputs.items()}

            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

            results = postprocessor(outputs, orig_target_sizes)

            loss_targets = _targets_for_validation_loss(targets)
            loss_dict = criterion.forward_validation(outputs, loss_targets)
            loss_dict = dist_utils.reduce_dict(loss_dict)
            main_loss_dict = {
                key: value for key, value in loss_dict.items()
                if "distill" not in key
                and "_aux_" not in key
                and "_enc_" not in key
                and "_dn_" not in key
                and not key.endswith("_pre")
            }
            val_loss = sum(main_loss_dict.values()).detach().item()
            batch_size = len(targets)
            metric_logger.meters["val_loss"].update(val_loss, n=batch_size)
            for key in ("loss_mal", "loss_bbox", "loss_giou", "loss_fgl"):
                if key in main_loss_dict:
                    metric_logger.meters[f"val_{key}"].update(
                        main_loss_dict[key].detach().item(), n=batch_size
                    )

            results = [{key: value.detach().cpu() for key, value in result.items()}
                       for result in results]
            targets = [{key: value.cpu() for key, value in target.items()} for target in targets]
            for result, target in zip(results, targets):
                # 작은 검출 결과는 CPU에서 순차 매칭해 박스마다 GPU를 기다리지 않습니다.
                tp, fp, fn = _match_detections(
                    result, target, conf_threshold, iou_threshold
                )
                detection_counts += detection_counts.new_tensor([tp, fp, fn])

            # if 'segm' in postprocessor.keys():
            #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

            res = {target['image_id'].item(): output for target, output in zip(targets, results)}
            if report_predictions is not None:
                # Only the final best-model report retains predictions, on CPU.
                report_predictions.update({
                    image_id: {key: value.detach().cpu() for key, value in result.items()}
                    for image_id, result in res.items()
                })
            if coco_evaluator is not None:
                coco_evaluator.update(res)

            if main_process and ((i + 1) % 10 == 0 or i + 1 == len(data_loader)):
                progress.set_postfix(
                    {
                        name: f"{metric_logger.meters[f'val_loss_{name}'].global_avg:.4f}"
                        for name in ('mal', 'bbox', 'giou')
                        if f'val_loss_{name}' in metric_logger.meters
                    },
                    refresh=False,
                )

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if dist_utils.is_dist_available_and_initialized():
        torch.distributed.all_reduce(detection_counts)
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {key: meter.global_avg for key, meter in metric_logger.meters.items()}
    tp, fp, fn = (int(value) for value in detection_counts.tolist())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    detection_accuracy = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    stats.update({
        "precision": precision,
        "recall": recall,
        "detection_accuracy": detection_accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "conf_threshold": float(conf_threshold),
        "match_iou_threshold": float(iou_threshold),
    })
    print(
        "Fixed-threshold validation: "
        f"conf={conf_threshold:.2f}, IoU={iou_threshold:.2f}, "
        f"loss={stats.get('val_loss', 0.0):.4f}, "
        f"precision={precision:.4f}, recall={recall:.4f}, "
        f"detection_accuracy={detection_accuracy:.4f}, "
        f"TP={tp}, FP={fp}, FN={fn}"
    )

    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    return stats, coco_evaluator
