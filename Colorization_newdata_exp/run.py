"""Run the shared colorization package with this experiment as working directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '2D_colorization'))
from colorization.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
