"""버전 테스트용 합성 금속 이미지와 YOLO 정답을 생성합니다."""
from pathlib import Path
from random import Random

from config import config


ROOT = config.ROOT / "datasets" / "metal_versions"
INITIAL = 20
ROUND_SIZE = 80
TOTAL = INITIAL + 6 * ROUND_SIZE
SEED = 20261217


def create_sample(root: Path = ROOT) -> None:
    import cv2
    import numpy as np

    if (root / "complete").is_file():
        return
    for folder in ("images", "initial", "truth"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    width, height = 384, 288
    initial = set(Random(SEED).sample(range(TOTAL), INITIAL))
    y, x = np.mgrid[:height, :width].astype(np.float32)
    for i in range(TOTAL):
        rng = np.random.default_rng(SEED + i)
        # 금속 표면의 압연 무늬, 반사광과 국소적인 밝기 차이
        grain = rng.normal(0, 10, (height, width)).astype(np.float32)
        surface = 162 + 2 * cv2.blur(grain, (27, 1)) + grain * .35
        surface += 32 * np.cos(x / 105 + y / 340 + rng.uniform(0, 6))
        surface += rng.normal(0, 2, (height, 1))
        labels = []
        classes = [0, 1] if i % 4 == 0 else [i % 2]
        if i % 10 == 9:
            classes = []  # 정상 이미지도 포함
        for j, cls in enumerate(classes):
            cx = int(rng.integers(68, width - 68)) if len(classes) == 1 else 95 + 190 * j
            cy = int(rng.integers(65, height - 65))
            mask = np.zeros((height, width), np.uint8)
            angle = rng.uniform(0, np.pi)
            if cls == 0:
                t = np.linspace(-1, 1, 13)
                along = t * rng.integers(32, 56)
                across = np.sin(t * 2) * rng.uniform(-6, 6) + rng.normal(0, .8, len(t))
                points = np.column_stack((cx + along * np.cos(angle) - across * np.sin(angle),
                                          cy + along * np.sin(angle) + across * np.cos(angle)))
                cv2.polylines(mask, [points.astype(np.int32)], False, 255, int(rng.integers(2, 6)))
            else:
                radius = int(rng.integers(11, 25))
                axes = (radius, int(radius * rng.uniform(.62, 1)))
                cv2.ellipse(mask, (cx, cy), axes, np.degrees(angle), 0, 360, 255, -1)

            left, top, w, h = cv2.boundingRect(mask)
            labels.append(f"{cls} {(left+w/2)/width:.8f} {(top+h/2)/height:.8f} {w/width:.8f} {h/height:.8f}\n")
            edge = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 2)
            surface += 90 * (np.roll(edge, 3, axis=0) - np.roll(edge, -3, axis=0))
            depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            inside = mask > 0
            surface[inside] = 41 + rng.uniform(-9, 9) + 29 * depth[inside] / depth.max() + grain[inside] * .5
        steel = np.clip(surface[:, :, None] * [1.04, 1.0, .96], 0, 255).astype(np.uint8)
        name = f"metal_{i+1:04}"
        success, data = cv2.imencode(".jpg", steel, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            raise OSError(name)
        (root / "images" / f"{name}.jpg").write_bytes(data.tobytes())
        (root / "truth" / f"{name}.txt").write_text("".join(labels), encoding="utf-8")
        if i in initial:
            (root / "initial" / f"{name}.txt").write_text("".join(labels), encoding="utf-8")
    (root / "complete").write_text(str(TOTAL), encoding="utf-8")


if __name__ == "__main__":
    create_sample()
