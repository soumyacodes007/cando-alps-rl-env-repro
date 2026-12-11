"""Minimal cando_harness package for Harbor containers. Never modifies sys.path."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
VENDOR_CANDO_SRC = REPO_ROOT / "cando_src"


def ensure_cando_on_path() -> None:
    """No-op inside containers: the entrypoint (PYTHONPATH or verify.py) sets the import path."""


__all__ = ["PACKAGE_ROOT", "REPO_ROOT", "VENDOR_CANDO_SRC", "ensure_cando_on_path"]
