"""Make the project root importable (so `import config` and `from src import ...` work)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
