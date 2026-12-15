from pathlib import Path

import yaml

# Project Root
ROOT = Path(__file__).resolve().parents[1]

# Source Paths
APP = ROOT / "app"
SRC = ROOT / "src"
CORE = SRC / "core"
UI = SRC / "ui"
ICONS = ROOT / "assets" / "icons"

# Configuration Paths
CONFIG = ROOT / "config"
TRAINING_DEFAULTS = CONFIG / "default.yml"

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".jfif", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".pgm", ".ppm",
)

# External Paths
EXTERNALS = ROOT / "externals"
PET_DINO = EXTERNALS / "PET-DINO"
RTDETR = EXTERNALS / "RT-DETRv4"
TRAINING_MODES = RTDETR / "configs" / "autolabeling"

# Model Paths
MODEL = ROOT / "model"
WEIGHTS = MODEL / "weights"

# Output Paths
OUTPUT = ROOT / "output"
LOGS = OUTPUT / "logs"
LABELS = OUTPUT / "labels"
PROJECTS = CONFIG / "projects"
DEFAULT_PROJECT = PROJECTS / "stl_config.yml"

# Document Paths
DOCS = ROOT / "docs"
LICENSES = ROOT / "licenses"


def load_project(path: Path) -> tuple[str, list[str], dict]:
    """프로젝트 이름, 클래스, 화면에 표시할 선택지와 기본값을 읽는다."""
    with path.open(encoding="utf-8-sig") as file:
        project = yaml.safe_load(file)
    if not isinstance(project, dict):
        raise ValueError("프로젝트 YAML 형식을 확인하세요.")
    name = project.get("project")
    count = project.get("num_classes")
    classes = project.get("classes")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("프로젝트 이름을 확인하세요.")
    if (type(count) is not int or count < 1 or not isinstance(classes, (dict, list))
            or len(classes) != count):
        raise ValueError("num_classes와 classes의 개수를 확인하세요.")
    if isinstance(classes, dict):
        if any(type(i) is not int or not 0 <= i < count for i in classes):
            raise ValueError("클래스 ID는 0부터 연속으로 지정하세요.")
        classes = [classes[i] for i in range(count)]
    if not all(isinstance(item, str) and item.strip() for item in classes):
        raise ValueError("클래스 이름을 확인하세요.")
    combos = project.get("combos", {})
    if not isinstance(combos, dict):
        raise ValueError("combos 형식을 확인하세요.")
    combos.pop("generation", None)  # 이전 프로젝트의 수동 생성 기준은 사용하지 않는다.
    return name, classes, combos


def project_choices(combos: dict) -> dict:
    """프로젝트에 지정한 순서로 콤보박스 값과 표시명을 구성한다."""
    choices = {}
    for key in ("model", "training_mode", "checkpoint", "image_size"):
        section = combos.get(key)
        if not isinstance(section, dict):
            raise ValueError(f"combos.{key} 설정이 필요합니다.")
        options = section.get("options")
        if isinstance(options, list):
            if not all(type(v) in (str, int) for v in options) or len(set(options)) != len(options):
                raise ValueError(f"combos.{key} 선택지를 확인하세요.")
            options = {v: f"{v} × {v}" if key == "image_size" else str(v) for v in options}
        if not isinstance(options, dict) or not options or not all(
            isinstance(text, str) and text.strip() for text in options.values()
        ):
            raise ValueError(f"combos.{key}.options 형식을 확인하세요.")
        if key == "image_size":
            if not all(type(v) is int and v > 0 and v % 32 == 0 for v in options):
                raise ValueError("입력 해상도는 양의 32 배수로 지정하세요.")
        elif not all(isinstance(v, str) and v.strip() for v in options):
            raise ValueError(f"combos.{key} 선택값은 문자열이어야 합니다.")
        if section.get("default") not in options:
            raise ValueError(f"combos.{key}.default가 선택지에 없습니다.")
        choices[key] = options
    if choices["checkpoint"].keys() - {"pretrained", "previous", "custom", "scratch"}:
        raise ValueError("지원하지 않는 가중치 선택 방식입니다.")
    return choices


def load_training_defaults(mode: str = "Default") -> dict:
    """공통 설정을 읽고 선택한 모드에 명시된 항목만 덮어쓴다."""
    with TRAINING_DEFAULTS.open(encoding="utf-8-sig") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, dict) or not params.get("model") or not params.get("weights"):
        raise ValueError("default.yml의 모델과 가중치 경로를 확인하세요.")
    if not mode.isidentifier():
        raise ValueError(f"잘못된 학습 모드 이름입니다. {mode}")
    path = TRAINING_MODES / f"{mode.lower()}.yml"
    if mode != "Default" or path.is_file():
        with path.open(encoding="utf-8-sig") as file:
            overrides = yaml.safe_load(file)
        if not isinstance(overrides, dict) or not overrides:
            raise ValueError(f"{path.name}에 학습 설정이 없습니다.")
        for key, value in overrides.items():
            if key not in params:
                raise ValueError(f"{path.name}의 알 수 없는 항목입니다. {key}")
            if isinstance(params[key], dict):
                if not isinstance(value, dict) or value.keys() - params[key].keys():
                    raise ValueError(f"{path.name}의 {key} 설정을 확인하세요.")
                params[key].update(value)
            else:
                params[key] = value
    weights = params["weights"]
    if isinstance(weights, str):
        params["weights"] = {"S": weights}
    elif not isinstance(weights, dict) or not all(
        size in ("S", "M", "L") and isinstance(path, str) and path
        for size, path in weights.items()
    ):
        raise ValueError("모델 크기별 가중치 경로를 확인하세요.")
    for key in ("epochs", "batch_size", "imgsz", "checkpoint_freq", "print_freq"):
        if type(params.get(key)) is not int or params[key] <= 0:
            raise ValueError(f"{mode}의 {key} 설정을 확인하세요.")
    for key in ("learning_rate", "backbone_lr"):
        if type(params.get(key)) not in (int, float) or not params[key] > 0:
            raise ValueError(f"{mode}의 {key} 설정을 확인하세요.")
    if type(params.get("flat_epoch")) is not int or not 0 <= params["flat_epoch"] < params["epochs"]:
        raise ValueError(f"{mode}의 flat_epoch는 0 이상 epochs 미만이어야 합니다.")
    return params
