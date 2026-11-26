"""
make_colab_zip.py - pack the project into one zip to upload to Google Colab.

    python scripts/make_colab_zip.py          ->  text2music_colab.zip (next to the project folder)

The zip contains a top-level folder `text2music/` with the code, notebook,
README and any existing samples/ and results/. It leaves out the virtual
environment, model caches, outputs/ and the reference audio.
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
             "outputs", ".git", ".cache"}
SKIP_SUFFIXES = {".pyc", ".tmp", ".zip"}


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts):
        return False
    if rel.parts[:2] == ("data", "reference") and path.name != "README.md":
        return False          # third-party audio is downloaded again on Colab
    return path.suffix not in SKIP_SUFFIXES


def main():
    out = ROOT.parent / "text2music_colab.zip"
    files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and wanted(p)]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path("text2music") / p.relative_to(ROOT))
    size_mb = out.stat().st_size / 1e6
    print(f"Wrote {out} ({len(files)} files, {size_mb:.1f} MB). Upload it in the first notebook cell.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
