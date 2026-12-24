"""라벨링 화면에 표시할 영상을 보정하고, 라벨 박스 안의 밝기 차이를 시각화합니다.

프로젝트 설정이나 UI에서 선택한 값을 ImageEffectSettings에 담아 전달합니다.
입력 영상은 회색조, BGR 또는 BGRA 배열이며, 표시용 결과는 3채널 BGR 배열입니다.
박스 좌표는 원본 영상의 픽셀 단위 (x1, y1, x2, y2)입니다.

apply_image_corrections()는 활성화된 보정을 축별 블러, 대비·밝기 조정, CLAHE 순으로
적용합니다. apply_cnr_pixel_overlay()는 각 박스 내부의 상대 밝기를 컬러맵으로 표시하거나,
박스 주변의 배경 밝기와 비교해 임계값을 넘는 밝거나 어두운 픽셀을 강조합니다.

apply_image_effects()는 기본 보정부터 최종 표시까지 처리합니다. 방향성 에지 강조,
박스 마스크, CNR 오버레이는 각각 기본 보정 영상을 입력으로 사용합니다. 여러 효과를
함께 켜면 CNR 오버레이, 박스 마스크, 방향성 에지 강조 순으로 최종 출력이 결정됩니다.

ImageEffectSettings.to_dict()는 설정값을 효과별로 묶은 딕셔너리를 반환합니다.

작성자: 장민규
"""

import numpy as np
import cv2
from math import floor, ceil
from dataclasses import dataclass
from collections.abc import Sequence

# ---------------------------------------------------------------------------
# 이미지 효과 설정
# ---------------------------------------------------------------------------
@dataclass
class ImageEffectSettings:
    """화질 보정 파라미터 묶음

    기본값은 모두 '효과 없음' 상태이며, `has_effects()`가 False를 반환합니다.
    범위는 원본 툴의 UI 컨트롤과 동일하게 맞췄습니다.
    """

    # Blur — 실제 커널 크기는 value*2+1 (홀수 보장)
    blur_x: int = 0                     # 0 = 비활성, UI 범위 1~50
    blur_y: int = 0                     # 0 = 비활성, UI 범위 1~50

    # 대비 / 밝기 — arr * contrast + brightness
    contrast: float = 1.0               # UI 범위 0.5~3.0
    brightness: int = 0                 # UI 범위 -100~100

    # CLAHE (LAB의 L 채널에만 적용)
    clahe_clip: float = 0.0             # 0 = 비활성, UI 범위 0.0~10.0
    clahe_tile: int = 8                 # UI 범위 1~32

    # Directional Structure Edge Filter (Normalize + CLAHE + BlackHat + ScharrX)
    defect_enhance: bool = False
    defect_kernel_size: int = 3         # 홀수, UI 범위 1~31

    # BBoxMask — bbox 내부 결함을 이진화해 오버레이
    defect_filter: bool = False
    defect_filter_threshold: int = 24   # UI 범위 1~255
    defect_filter_min_size: int = 3     # 제거할 최소 컴포넌트 면적(px), UI 범위 1~100

    # CNR Pixel — bbox 바깥 배경 링 대비 박스 내부 픽셀의 상대 편차를 색상화
    cnr_pixel: bool = False
    cnr_mode: str = 'colormap'          # 'colormap' | 'threshold'
    cnr_sensitivity: float = 1.0        # 컬러맵 대비 배수 / 이상픽셀 임계 배수
    cnr_margin: int = 5                 # 배경 링 두께(px)

    # 픽셀 뷰 — 확대 시 보간 없이(FastTransformation) 표시할지 여부
    pixel_view: bool = True

    def has_effects(self) -> bool:
        """실제로 적용할 효과가 하나라도 있는지 여부

        아무 효과도 없으면 호출부가 파이프라인 전체를 건너뛸 수 있습니다.
        `pixel_view`는 렌더링 단계의 옵션이라 여기에 포함하지 않습니다.
        """
        return (
            self.blur_x > 0
            or self.blur_y > 0
            or self.contrast != 1.0
            or self.brightness != 0
            or self.clahe_clip > 0
            or self.defect_enhance
            or self.defect_filter
            or self.cnr_pixel
        )

    def to_dict(self) -> dict:
        """smartlabel.yml 저장용 직렬화"""
        return {
            "contrast": self.contrast,
            "brightness": self.brightness,
            "blur": {
                "enabled": self.blur_x > 0 or self.blur_y > 0,
                "blur_x": self.blur_x,
                "blur_y": self.blur_y,
            },
            "clahe": {
                "enabled": self.clahe_clip > 0,
                "clahe_tile": self.clahe_tile,
            },
            "directional_edge": {
                "enabled": self.defect_enhance,
                "kernel": self.defect_kernel_size,
            },
            "bbox_mask": {
                "enabled": self.defect_filter,
                "threshold": self.defect_filter_threshold,
                "min_size": self.defect_filter_min_size
            },
            "cnr": {
                "enabled": self.cnr_pixel,
                "mode": self.cnr_mode,
                "sensitivity": self.cnr_sensitivity,
                "margin": self.cnr_margin
            },
            "pixel_view": self.pixel_view
        }

# ---------------------------------------------------------------------------
# 이미지 효과 적용
# ---------------------------------------------------------------------------
def apply_image_effects(
    image: np.ndarray,
    boxes_pixels: Sequence[tuple[int, int, int, int]],
    settings: ImageEffectSettings
) -> np.ndarray:
    if not settings.has_effects():
        return _to_bgr3(image)
    corrected = apply_image_corrections(image, settings)
    arr_for_filter = corrected.copy()

    # HHR3 구조상 Directional Edge는 기본 보정 이후의 별도 후처리 단계입니다.
    if settings.defect_enhance:
        corrected = _apply_directional_edge(
            corrected, int(settings.defect_kernel_size),
        )

    if settings.defect_filter:
        corrected = _apply_bbox_mask(
            image=arr_for_filter, boxes_pixel=boxes_pixels,
            threshold=settings.defect_filter_threshold,
            min_size=settings.defect_filter_min_size
        )

    if settings.cnr_pixel:
        corrected = apply_cnr_pixel_overlay(arr_for_filter, boxes_pixels, settings)

    return corrected

def apply_image_corrections(image: np.ndarray, settings: ImageEffectSettings) -> np.ndarray:
    bgr = _to_bgr3(image).copy()

    # HHR3 기본 보정 순서: Blur -> Contrast/Brightness -> CLAHE
    if settings.blur_x > 0 or settings.blur_y > 0:
        kernel_x = settings.blur_x * 2 + 1 if settings.blur_x > 0 else 1
        kernel_y = settings.blur_y * 2 + 1 if settings.blur_y > 0 else 1
        bgr = cv2.blur(bgr, (kernel_x, kernel_y))

    if settings.contrast != 1.0 or settings.brightness != 0:
        adjusted = (
            bgr.astype(np.float32) * float(settings.contrast)
            + float(settings.brightness)
        )
        bgr = np.clip(adjusted, 0, 255).astype(np.uint8)

    if settings.clahe_clip > 0:
        tile = max(1, int(settings.clahe_tile))
        bgr = _apply_clahe(
            bgr,
            float(settings.clahe_clip),
            (tile, tile),
        )

    return bgr

def _apply_clahe(
    source: np.ndarray,
    clip_limit: float,
    tile_grid_size: tuple[int, int],
) -> np.ndarray:
    """Gray 또는 BGR 이미지에 HHR3 방식의 CLAHE를 적용합니다."""
    if source.dtype != np.uint8:
        raise ValueError("CLAHE 입력은 uint8이어야 합니다.")
    if len(tile_grid_size) != 2 or any(size < 1 for size in tile_grid_size):
        raise ValueError("CLAHE tile 크기는 양의 2차원 값이어야 합니다.")
    if clip_limit <= 0:
        return source

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    if source.ndim == 2:
        return clahe.apply(source)
    if source.ndim == 3 and source.shape[2] == 3:
        lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_channel = clahe.apply(l_channel)
        return cv2.cvtColor(
            cv2.merge((l_channel, a_channel, b_channel)),
            cv2.COLOR_LAB2BGR,
        )
    raise ValueError("CLAHE는 grayscale 또는 BGR 이미지만 지원합니다.")

def _apply_directional_edge(image: np.ndarray, defect_kernel_size: int = 3):
    """X 방향 엣지 강조 필터를 적용합니다. 세로로 긴 스크래치 라벨링에 사용합니다."""
    gray = _to_gray(image)

    # 이미지의 검은 영역을 제외하고 정규화
    mask = gray > 0
    norm = np.zeros_like(gray, dtype=np.uint8)
    if np.any(mask):
        min_val = gray[mask].min()
        max_val = gray[mask].max()
        if max_val > min_val:
            norm[mask] = np.clip((gray[mask].astype(np.float32) - min_val) / (max_val - min_val) * 255.0,
                0, 255).astype(np.uint8)
        else:
            norm[mask] = gray[mask]
    clahe_img = _apply_clahe(norm, 2.0, (8, 8))
    clahe_img[~mask] = 0

    # BlackHat 처리
    blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (defect_kernel_size, defect_kernel_size))
    blackhat = cv2.morphologyEx(clahe_img, cv2.MORPH_BLACKHAT, kernel=blackhat_kernel)

    # Scharr X 적용 (X 방향 directional filter)
    scharr_x = cv2.Scharr(blackhat, cv2.CV_32F, 1, 0)

    # 절댓값 및 정규화
    scharr_x_abs = np.abs(scharr_x)
    result = cv2.normalize(scharr_x_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

def _apply_bbox_mask(
    image: np.ndarray,
    boxes_pixel: Sequence[tuple[int, int, int, int]],
    threshold: int = 24,
    min_size: int = 3,
) -> np.ndarray:
    """각 박스별 이상 영역 마스크를 계산합니다."""
    height, width = image.shape[:2]
    gray = _to_gray(image)

    mask_layer = np.zeros((height, width, 3), dtype=np.uint8)

    for box in boxes_pixel:
        x1, y1, x2, y2 = _clip_box(box, width, height)
        if x1 >= x2 or y1 >= y2:
            continue

        # Box의 중간값 계산
        crop_gray = gray[y1:y2, x1:x2]
        background = float(np.median(crop_gray))

        # 이상 픽셀 마스크 (median 기준 편차 Threshold 이상 영역)
        diff = np.abs(crop_gray.astype(np.float32) - background)
        binary = (diff > threshold).astype(np.uint8) * 255

        if min_size > 1:
            # 이상 픽셀 마스크 중 일정 크기 이상의 영역만 남김
            count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

            filtered = np.zeros_like(binary)
            for label in range(1, count):
                area = stats[label, cv2.CC_STAT_AREA]
                if area >= min_size:
                    filtered[labels == label] = 255

            binary = filtered

        # 필터링된 이진 마스크를 (H, W, 3) 크기 마스크에 적용
        mask_layer[y1:y2, x1:x2][binary > 0] = (255, 255, 255)

    return mask_layer

# ---------------------------------------------------------------------------
# CNR 픽셀 오버레이
# ---------------------------------------------------------------------------
def apply_cnr_pixel_overlay(
    image: np.ndarray,
    boxes_pixels: Sequence[tuple[int, int, int, int]],
    settings: ImageEffectSettings,
) -> np.ndarray:
    """이미지의 각 라벨 박스에 CNR 필터를 적용합니다."""
    bgr = _to_bgr3(image).copy()
    gray = _to_gray(bgr).astype(np.float32)
    height, width = bgr.shape[:2]
    # CNR 픽셀 컬러맵 모드
    if settings.cnr_mode == "colormap":
        for box in boxes_pixels:
            x1, y1, x2, y2 = _clip_box(box, width, height)
            if x1 >= x2 or y1 >= y2:
                continue

            # 1) bbox 내부 ROI를 회색조로 변환
            roi = gray[y1:y2, x1:x2]

            # 2) ROI 내부 밝기의 1~99 백분위 범위를 계산
            low, high = np.percentile(roi, [1.0, 99.0])
            if high - low < 1.0:
                low = float(np.min(roi))
                high = float(np.max(roi))

            # 3) 0~255 범위로 상대 밝기 정규화
            if high - low < 1.0:
                normalized = np.full(roi.shape, 127, dtype=np.uint8)

            else:
                normalized_f = (roi - low) / (high - low)
                # 4) sensitivity로 컬러맵 대비 조정
                gain = max(0.1, float(settings.cnr_sensitivity))
                normalized_f = (normalized_f - 0.5) * gain + 0.5
                normalized = np.clip(normalized_f * 255.0, 0, 255).astype(np.uint8)

            # 5) VIRIDIS 컬러맵으로 변환
            color_roi = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)

            # 6) 원본 질감을 일부 남기고 컬러맵을 오버레이
            blended = cv2.addWeighted(bgr[y1:y2, x1:x2], 0.15, color_roi, 0.85, 0)
            bgr[y1:y2, x1:x2] = blended

        return bgr

    # CNR 이상 픽셀 모드
    if settings.cnr_mode == "threshold":
        sensitivity = max(0.1, float(settings.cnr_sensitivity))
        margin = max(1, int(settings.cnr_margin))

        for box in boxes_pixels:
            x1, y1, x2, y2 = _clip_box(box, width, height)
            if x1 >= x2 or y1 >= y2:
                continue

            # bbox 바깥 링 영역을 만들기 위해 bbox를 margin만큼 확장
            ex1 = max(0, x1 - margin)
            ex2 = min(width, x2 + margin)
            ey1 = max(0, y1 - margin)
            ey2 = min(height, y2 + margin)

            outer = gray[ey1:ey2, ex1:ex2]
            roi = gray[y1:y2, x1:x2]

            # bbox 내부를 제외한 확장 영역만 배경 링으로 사용
            ring_mask = np.ones(outer.shape, dtype=bool)
            ring_mask[y1 - ey1:y2-ey1, x1 - ex1:x2 - ex1] = False

            background = outer[ring_mask]
            if background.size < 8:
                continue

            # 링의 중앙값과 MAD로 robust background 기준 계산
            bg_center = float(np.median(background))
            mad = float(np.median(np.abs(background - bg_center)))

            robust_sigma = 1.4826 * mad

            if robust_sigma <= 1e-6:
                robust_sigma = float(np.std(background))
                robust_sigma = robust_sigma if robust_sigma > 1e-6 else 1.0

            # bbox 내부 픽셀별 CNR score 계산
            score = (roi - bg_center) / robust_sigma
            active = np.abs(score) >= sensitivity

            # sensitivity 이상인 픽셀만 색상 오버레이
            colors = np.zeros_like(bgr[y1:y2, x1:x2], dtype=np.float32)
            dark = active & (score < 0)
            bright = active & (score >= 0)

            colors[dark] = (255, 160, 0)
            colors[bright] = (0, 80, 255)

            strength = np.clip((np.abs(score) - sensitivity) / 3.0, 0.0, 1.0)
            alpha = np.where(active, 0.32 + strength * (0.78 - 0.32), 0.0)

            base_roi = bgr[y1:y2, x1:x2].astype(np.float32)
            alpha3 = alpha[..., None]

            blended = base_roi * (1.0 - alpha3) + colors * alpha3

            bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        return bgr

    raise ValueError(f"지원하지 않는 cnr 모드입니다: {settings.cnr_mode}")

# ---------------------------------------------------------------------------
# 색 공간과 좌표 변환
# ---------------------------------------------------------------------------
def _to_bgr3(source: np.ndarray) -> np.ndarray:
    """Gray 및 BGRA 이미지를 BGR이미지로 변환합니다."""
    if source.ndim == 2:
        return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
    if source.ndim != 3:
        raise ValueError("이미지는 2D 또는 3D 배열이어야 합니다.")
    if source.shape[2] == 3:
        return source
    if source.shape[2] == 4:
        return cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
    raise ValueError("지원하지 않는 채널 수입니다.")

def _to_gray(source: np.ndarray) -> np.ndarray:
    if source.ndim == 2:
        return source
    if source.ndim != 3:
        raise ValueError("이미지는 2D 또는 3D 배열이어야 합니다.")
    if source.shape[2] == 3:
        return cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    if source.shape[2] == 4:
        return cv2.cvtColor(source, cv2.COLOR_BGRA2GRAY)
    raise ValueError("지원하지 않는 채널 수입니다.")

def _clip_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, floor(x1)),
        max(0, floor(y1)),
        min(width, ceil(x2)),
        min(height, ceil(y2))
    )
