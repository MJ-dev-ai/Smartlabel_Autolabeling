"""
PET-DINO 공식 추론기를 사용하는 visual prompt 검출 API입니다.

수동 라벨링 결과를 활용하여 초기 라벨 후보 생성에 사용됩니다.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.core.build_config import PETDINOConfig
from config.config import PET_DINO
from src.core.label_io import Label, validate_label


# ---------------------------------------------------------------------------
# One-Shot 탐지기
# ---------------------------------------------------------------------------
class PETDINO:
    def __init__(
        self, weights: Path = PETDINOConfig.weights, bert_path: Path = PETDINOConfig.bert_path,
        config: Path = PETDINOConfig.config,
        device: str | None = None,
    ) -> None:
        """assets/model의 기본 가중치를 로드합니다. 별도 경로도 지정할 수 있습니다.

        weights는 PET-DINO 체크포인트(.pt/.pth), bert_path는 BERT 모델과
        토크나이저 폴더입니다. 필요한 파일이 없으면 FileNotFoundError를 발생시킵니다.
        """
        settings = PETDINOConfig(Path(weights), Path(bert_path), Path(config))
        settings.validate()

        # 수정된 mmdet 경로를 등록하고 기존 모듈과의 충돌을 검사한 뒤 import합니다.
        loaded = sys.modules.get('mmdet')
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(PET_DINO):
            raise RuntimeError('다른 mmdet이 로드되어 있습니다. PET-DINO 환경에서 실행하세요.')
        if str(PET_DINO) not in sys.path:
            sys.path.insert(0, str(PET_DINO))
        try:
            from mmdet.apis import DetInferencer
            from mmdet.utils import register_all_modules
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f'PET-DINO 의존성 {exc.name!r}을 불러올 수 없습니다. '
                f'실행 Python: {sys.executable}. MMCV 연산을 검증한 환경에서 실행하세요.',
                name=exc.name,
            ) from exc

        self.visual_prompt = None
        register_all_modules()
        cfg = settings.build()
        self.inferencer = DetInferencer(
            model=cfg, weights=str(weights),
            device=device or ('cuda:0' if torch.cuda.is_available() else 'cpu'),
        )

    # ---------------------------------------------------------------------------
    # 시각 프롬프트 등록
    # ---------------------------------------------------------------------------
    @torch.inference_mode()
    def prepare_prompts(self, references: list[tuple[Path, list[Label]]], *, margin: int = 0) -> None:
        """모든 참조 이미지·박스의 특징을 클래스별로 모아 메모리에 보관합니다."""
        self.visual_prompt = None
        grouped = {}
        for path, labels in references:
            if not labels:
                continue
            with Image.open(path) as image:
                boxes, classes = self.convert_prompt_labels(image, labels, margin)
                data = self.inferencer.prompt_image_test_pipeline(dict(
                    img=np.asarray(image.convert('RGB'))[:, :, ::-1].copy(),
                    prompt_type='Visual', prompt_bboxes=boxes, prompt_bboxes_labels=classes,
                ))
            batch = dict(inputs=[data['inputs']], data_samples=[data['data_samples']])
            embeddings = self.inferencer.extract_visual_embedding(batch)[0]
            class_ids = torch.unique(data['data_samples'].prompt_bboxes_labels).tolist()
            if len(class_ids) != len(embeddings):
                raise ValueError('참조 클래스와 특징 개수가 일치하지 않습니다.')
            for class_id, embedding in zip(class_ids, embeddings):
                grouped.setdefault(class_id, []).append(embedding.detach().cpu())
        if not grouped:
            raise ValueError('박스가 있는 참조 이미지가 필요합니다.')
        memory = []
        device = self.inferencer.model.data_preprocessor.device
        for class_id in sorted(grouped):
            features = torch.stack(grouped[class_id]).to(device)
            if hasattr(self.inferencer.model, 'visual_prompt_enhancer'):
                features = self.inferencer.forward_visual_prompt_enhancer(features)
            memory.append(features.mean(dim=0).cpu())
        self.visual_prompt = dict(
            img=np.zeros((32, 32, 3), dtype=np.uint8), prompt_type='Visual',
            memory_visual=torch.stack(memory), memory_label=torch.tensor(sorted(grouped)),
            memory_class_name=[f'class {class_id}' for class_id in sorted(grouped)],
        )

    @staticmethod
    def convert_prompt_labels(prompt_image: Image.Image, labels: list[Label], margin: int = 0):
        """참조 라벨을 검증하고 픽셀 XYXY 박스 목록과 클래스 ID 목록을 반환합니다."""
        boxes, classes = [], []
        width, height = prompt_image.size
        if width <= 0 or height <= 0:
            raise ValueError('이미지의 너비와 높이는 양수여야 합니다.')
        for label in labels:
            _, class_id, (x, y, w, h) = validate_label(label, width, height)
            boxes.append([max(0, x - margin), max(0, y - margin),
                          min(width, x + w + margin), min(height, y + h + margin)])
            classes.append(class_id)
        return boxes, classes

    # ---------------------------------------------------------------------------
    # 후보 추론
    # ---------------------------------------------------------------------------
    @torch.inference_mode()
    def predict(
        self, images: Image.Image | list[Image.Image],
        prompt_image: Image.Image | None = None, labels: list[Label] | None = None, confidence: float = 0.5,
    ) -> list[dict[str, torch.Tensor]]:
        """준비된 전체 참조 프롬프트 또는 명시한 단일 참조로 원본 픽셀 XYXY를 검출합니다.

        같은 인스턴스의 호출은 순차 실행합니다. prepare_prompts는 참조가 변경될 때 다시 호출합니다.
        라벨 파일과 동일하게 정규화 좌표 1e-6 이내의 경계 오차만 보정합니다.
        """
        if not 0 <= confidence <= 1:
            raise ValueError('confidence는 0~1이어야 합니다.')
        if isinstance(images, Image.Image):
            images = [images]
        if not images or not all(isinstance(image, Image.Image) for image in images):
            raise ValueError('비어 있지 않은 PIL 이미지 목록이 필요합니다.')
        if any(image.width <= 0 or image.height <= 0 for image in images):
            raise ValueError('이미지의 너비와 높이는 양수여야 합니다.')
        if (prompt_image is not None or labels is not None) and (
                not isinstance(prompt_image, Image.Image) or not labels):
            raise ValueError('참조 이미지와 라벨이 필요합니다.')
        if prompt_image is not None:
            boxes, classes = self.convert_prompt_labels(prompt_image, labels)
            prompt_options = dict(
                prompt_image=np.asarray(prompt_image.convert('RGB'))[:, :, ::-1].copy(),
                prompt_bboxes=boxes, prompt_bboxes_labels=classes,
            )
        else:
            if self.visual_prompt is None:
                raise ValueError('추론 전에 참조 프롬프트를 준비하세요.')
            self.inferencer.ori_prompt_image = [self.visual_prompt.copy() for _ in images]
            prompt_options = dict(get_visual_prompt_from_current_iter=False)
        # MMDetection ndarray 입력은 BGR입니다.
        results = self.inferencer(
            [np.asarray(image.convert('RGB'))[:, :, ::-1].copy() for image in images],
            prompt_type='Visual',
            **prompt_options,
            texts='object', batch_size=1, return_datasamples=True,
            no_save_vis=True, no_save_pred=True,
        )
        predictions = []
        for sample in results['predictions']:
            instances = sample.pred_instances
            keep = instances.scores >= confidence
            predictions.append(dict(
                boxes=instances.bboxes[keep].detach().cpu(),
                labels=instances.labels[keep].detach().to(device='cpu', dtype=torch.int64),
                scores=instances.scores[keep].detach().cpu(),
            ))
        return predictions
