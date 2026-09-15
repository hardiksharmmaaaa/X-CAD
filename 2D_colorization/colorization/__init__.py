"""Image colorization workflows. Start with ``python run.py --help``."""
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# This project contains a TIFF reader needed by the existing Python environment.
# Keep setup here so every workflow resolves data, outputs and dependencies alike.
_local_dependencies = PROJECT_ROOT / '.project_deps'
if _local_dependencies.is_dir():
    sys.path.insert(0, str(_local_dependencies))
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT_ROOT / '.mplconfig'))
