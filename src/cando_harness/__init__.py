"""OpenEnv + Harbor + CANDO (ALPS-Bench) multi-harness adapter toolkit."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent
VENDOR_CANDO_SRC = REPO_ROOT / "vendor" / "cando" / "src"
DEPS_DIR = REPO_ROOT / ".deps"


def ensure_cando_on_path() -> None:
    """Ensure local dependencies and pinned CANDO sources are importable."""
    candidates = [VENDOR_CANDO_SRC]
    if sys.platform == "win32":
        candidates.append(DEPS_DIR)
    for candidate in candidates:
        if candidate.exists():
            s = str(candidate)
            if s not in sys.path:
                sys.path.insert(0, s)


ensure_cando_on_path()

__all__ = ["PACKAGE_ROOT", "REPO_ROOT", "VENDOR_CANDO_SRC", "ensure_cando_on_path"]
