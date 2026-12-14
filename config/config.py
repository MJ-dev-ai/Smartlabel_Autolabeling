from pathlib import Path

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

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".jfif", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".pgm", ".ppm",
)

# External Paths
EXTERNALS = ROOT / "externals"
UNIADET = EXTERNALS / "UniADet"
RTDETR = EXTERNALS / "RT-DETRv4"

# Model Paths
MODEL = ROOT / "model"
WEIGHTS = MODEL / "weights"

# Output Paths
OUTPUT = ROOT / "output"
LOGS = OUTPUT / "logs"
LABELS = OUTPUT / "labels"
PROJECTS = CONFIG / "projects"

# Document Paths
DOCS = ROOT / "docs"
LICENSES = ROOT / "licenses"
