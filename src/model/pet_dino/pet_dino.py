"""PET-DINO 공식 추론기를 사용하는 visual prompt 검출 API입니다."""
import sys
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config.config import PET_DINO, PET_DINO_BERT, PET_DINO_WEIGHTS
from src.core.label_io import Label


class PETDINO:
    def __init__(
        self, weights: Path = PET_DINO_WEIGHTS, bert_path: Path = PET_DINO_BERT,
        config: Path = PET_DINO / 'configs/pet_dino/pet_dino_swin-t_8xb4_12e_obj365.py',
        device: str | None = None,
    ) -> None:
        """assets/model의 기본 가중치를 로드합니다. 별도 경로도 지정할 수 있습니다.

        weights는 PET-DINO 체크포인트(.pt/.pth), bert_path는 BERT 모델과
        토크나이저 폴더입니다. 필요한 파일이 없으면 FileNotFoundError를 발생시킵니다.
        """
        for path in (weights, config):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        if not Path(bert_path).is_dir():
            raise FileNotFoundError(bert_path)

        # PET-DINO의 수정된 mmdet을 사용합니다. 선택 기능이므로 생성 시 import합니다.
        loaded = sys.modules.get('mmdet')
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(PET_DINO):
            raise RuntimeError('다른 mmdet이 로드되어 있습니다. PET-DINO 환경에서 실행하세요.')
        if str(PET_DINO) not in sys.path:
            sys.path.insert(0, str(PET_DINO))
        from mmengine.config import Config
        from mmdet.apis import DetInferencer

        cfg = Config.fromfile(str(config))
        cfg.model.backbone.init_cfg = None  # 전체 체크포인트에서 복원합니다.
        cfg.model.language_model.name = str(Path(bert_path).resolve())
        self.inferencer = DetInferencer(
            model=cfg, weights=str(weights),
            device=device or ('cuda:0' if torch.cuda.is_available() else 'cpu'),
        )

    @torch.inference_mode()
    def predict(
        self, images: Image.Image | list[Image.Image],
        prompt_image: Image.Image, labels: list[Label], confidence: float = 0.5,
    ) -> list[dict[str, torch.Tensor]]:
        """참조 이미지 한 장과 XYWH 라벨로 검출합니다. 결과는 원본 픽셀 XYXY입니다.

        같은 인스턴스의 호출은 순차 실행합니다. 여러 참조 이미지의 임베딩 집계는 하지 않습니다.
        """
        if not 0 <= confidence <= 1:
            raise ValueError('confidence는 0~1이어야 합니다.')
        if isinstance(images, Image.Image):
            images = [images]
        if not images or not all(isinstance(image, Image.Image) for image in images):
            raise ValueError('비어 있지 않은 PIL 이미지 목록이 필요합니다.')
        if not isinstance(prompt_image, Image.Image) or not labels:
            raise ValueError('참조 이미지와 라벨이 필요합니다.')
        boxes, classes = [], []
        width, height = prompt_image.size
        for _, class_id, (x, y, w, h) in labels:
            if (type(class_id) is not int or class_id < 0
                    or not all(map(isfinite, (x, y, w, h)))
                    or x < 0 or y < 0 or w <= 0 or h <= 0
                    or x + w > width or y + h > height):
                raise ValueError('참조 라벨의 클래스와 박스 좌표를 확인하세요.')
            boxes.append([x, y, x + w, y + h])
            classes.append(class_id)
        # MMDetection ndarray 입력은 BGR입니다.
        results = self.inferencer(
            [np.asarray(image.convert('RGB'))[:, :, ::-1].copy() for image in images],
            prompt_type='Visual',
            prompt_image=np.asarray(prompt_image.convert('RGB'))[:, :, ::-1].copy(),
            prompt_bboxes=boxes, prompt_bboxes_labels=classes,
            texts='object', batch_size=1, return_datasamples=True,
            no_save_vis=True, no_save_pred=True,
        )
        predictions = []
        for sample in results['predictions']:
            instances = sample.pred_instances
            keep = instances.scores >= confidence
            predictions.append(dict(
                boxes=instances.bboxes[keep].detach().cpu(),
                labels=instances.labels[keep].detach().cpu(),
                scores=instances.scores[keep].detach().cpu(),
            ))
        return predictions
