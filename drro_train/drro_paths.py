"""Shared environment/path helpers for the anonymous release."""

from __future__ import annotations

import importlib.util
import os
from typing import Optional


def get_path_config() -> dict[str, str]:
    """Load optional path-related settings from environment variables only."""
    keys = ("DRRO_LOCAL_DATASET_DIR", "DRRO_RAY_TMPDIR", "DRRO_OUTPUT_ROOT")
    return {key: os.environ[key] for key in keys if os.environ.get(key)}


def _installed_verl_paths() -> tuple[Optional[str], Optional[str]]:
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        return None, None
    pkg_dir = os.path.dirname(os.path.abspath(spec.origin))
    import_root = os.path.dirname(pkg_dir)
    return import_root, pkg_dir


def get_verl_package_dir() -> Optional[str]:
    _, pkg_dir = _installed_verl_paths()
    return pkg_dir


def get_verl_config_dir() -> Optional[str]:
    pkg_dir = get_verl_package_dir()
    if pkg_dir is None:
        return None
    config_dir = os.path.join(pkg_dir, "trainer", "config")
    if os.path.isdir(config_dir):
        return config_dir
    return None
