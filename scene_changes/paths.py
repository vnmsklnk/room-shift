"""Project paths shared by preparation, inference and isolated evaluation."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get("SCD_DATASETS_DIR") or ROOT).expanduser().resolve()
DATA = DATASETS / "3RScan"
GRAPHS = DATASETS / "3DSSG"
WORK = ROOT / "work"
