"""Repository-local entry point for the threat colorization CLI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from threat_colorization.cli import main


if __name__ == "__main__":
    main()
