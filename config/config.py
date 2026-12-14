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
CONFIG_FILE = CONFIG / "config.yml"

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
PROJECTS = ROOT / "projects"

# Document Paths
DOCS = ROOT / "docs"
LICENSES = ROOT / "licenses"
