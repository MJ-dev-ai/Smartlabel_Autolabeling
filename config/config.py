"""앱 공통 경로와 실행 기본값."""
from pathlib import Path


# ---------------------------------------------------------------------------
# 공통 경로와 실행 기본값
# ---------------------------------------------------------------------------
# Project Root
ROOT = Path(__file__).resolve().parents[1]

# Source Paths
APP = ROOT / "app"
SRC = ROOT / "src"
CORE = SRC / "core"
UI = SRC / "ui"
ASSETS = ROOT / "assets"
ICONS = ASSETS / "icons"
APP_ICON = ICONS / "app.svg"
THEME_STYLESHEETS = {"light": UI / "smartlabel_light.qss", "dark": UI / "smartlabel.qss"}

# Configuration Paths
CONFIG = ROOT / "config"

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".jfif", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".pgm", ".ppm",
)

# External Paths
EXTERNALS = ROOT / "externals"
PET_DINO = EXTERNALS / "PET-DINO"
RTDETR = EXTERNALS / "RT-DETRv4"

PET_DINO_CONFIG = PET_DINO / "configs/pet_dino/pet_dino_swin-t_8xb4_12e_obj365.py"
RTDETR_CONFIGS = RTDETR / "configs"

# Model Paths
MODELS = ASSETS / "model"
WEIGHTS = MODELS / "weights"
PET_DINO_WEIGHTS = MODELS / "pet_dino.pth"
PET_DINO_BERT = MODELS / "bert-base-uncased"
RTDETR_M_WEIGHTS = MODELS / "RTv4-M-hgnet.pth"

# Autolabeling: maximum images processed per review round
INITIAL_LABEL_RATIO = 0.02
AUTOLABEL_ROUND_RATIO = 0.03
TRAIN_TARGET_STEPS = 400
TRAIN_MAX_EPOCHS = 100
RETRAIN_LR_RATIO = 0.25
TRAINING_MODE_MODELS = {"fast": "S", "default": "M", "accurate": "L"}
RANDOM_SEED = 42
IMAGE_SCAN_DEPTH = 2
PET_DINO_CONFIDENCE = 0.1

# Output Paths
OUTPUT = ROOT / "output"
LOGS = OUTPUT / "logs"
RUNS = OUTPUT / "runs"
LABELS = OUTPUT / "labels"
PROJECTS = CONFIG / "projects"
DEFAULT_PROJECT = PROJECTS / "stl_config.yml"

# Document Paths
DOCS = ROOT / "docs"
LICENSES = ROOT / "licenses"
