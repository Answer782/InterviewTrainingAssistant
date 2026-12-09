"""Developer maintenance tools; excluded from the installed application bundle."""

import sys
from pathlib import Path


def prefer_checkout_source() -> None:
    """Use the application sources from this maintenance checkout."""
    source_root = str(Path(__file__).resolve().parents[1] / "src")
    if not sys.path or sys.path[0] != source_root:
        sys.path.insert(0, source_root)
