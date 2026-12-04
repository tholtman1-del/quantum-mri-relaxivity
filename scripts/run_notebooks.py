"""Execute every notebook in notebooks/ and fail on the first error (used by CI).

Usage:  python scripts/run_notebooks.py [--write]   (--write saves the fresh outputs back)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1] / "notebooks"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="save executed notebooks in place")
    args = ap.parse_args()
    for path in sorted(ROOT.glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        t0 = time.perf_counter()
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        print(f"{path.name}: ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        if args.write:
            nbformat.write(nb, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
