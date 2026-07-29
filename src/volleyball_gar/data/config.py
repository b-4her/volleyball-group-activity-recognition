"""Configuration loading for local and cluster Volleyball datasets.

This module reads the small YAML data configurations used by preprocessing
commands. Relative paths are interpreted from the process working directory,
which should normally be the repository root. Environment variables are
expanded so the same configuration format can reference Grex storage.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


UNRESOLVED_VARIABLE_PATTERN = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")


@dataclass(frozen=True)
class DatasetConfig:
    """Paths and temporal-window settings for one Volleyball dataset location.

    Attributes:
        frames_root: Directory containing ``<video_id>/<clip_id>/*.jpg``.
        tracking_root: Directory containing per-clip tracking text files.
        labels_root: Directory containing ``<video_id>/annotations.txt`` files.
        processed_root: Writable root for visualizations and extracted features.
        frames_before: Number of frames retained before the target frame.
        frames_after: Number of frames retained after the target frame.
    """

    frames_root: Path
    tracking_root: Path
    labels_root: Path
    processed_root: Path
    frames_before: int = 5
    frames_after: int = 4


def _expand_path(raw_value: Any, field_name: str) -> Path:
    """Expand one configured path and reject unresolved environment variables.

    Args:
        raw_value: YAML value expected to contain a path-like string.
        field_name: Configuration field name used in validation messages.

    Returns:
        An expanded ``Path``. Relative paths remain relative to the current
        working directory.

    Raises:
        ValueError: If the value is empty or contains an unset variable.
    """

    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"Configuration field '{field_name}' must be a non-empty path.")

    expanded_value = os.path.expanduser(os.path.expandvars(raw_value))
    unresolved = UNRESOLVED_VARIABLE_PATTERN.search(expanded_value)
    if unresolved:
        raise ValueError(
            f"Configuration field '{field_name}' contains an unset environment "
            f"variable: {unresolved.group(0)}"
        )

    return Path(expanded_value)


def _nonnegative_integer(data: dict[str, Any], field_name: str, default: int) -> int:
    """Read and validate a nonnegative integer configuration value."""

    value = data.get(field_name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Configuration field '{field_name}' must be a nonnegative integer.")
    return value


def load_dataset_config(config_path: Path) -> DatasetConfig:
    """Load one YAML data configuration.

    Args:
        config_path: YAML file containing a top-level ``data`` mapping.

    Returns:
        A validated ``DatasetConfig``.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If required fields are missing or invalid.
    """

    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset configuration does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)

    if not isinstance(document, dict) or not isinstance(document.get("data"), dict):
        raise ValueError(f"Expected a top-level 'data' mapping in {config_path}")

    data = document["data"]
    required_paths = ("frames_root", "tracking_root", "labels_root", "processed_root")
    missing_fields = [field for field in required_paths if field not in data]
    if missing_fields:
        raise ValueError(f"Missing data configuration fields: {', '.join(missing_fields)}")

    return DatasetConfig(
        frames_root=_expand_path(data["frames_root"], "frames_root"),
        tracking_root=_expand_path(data["tracking_root"], "tracking_root"),
        labels_root=_expand_path(data["labels_root"], "labels_root"),
        processed_root=_expand_path(data["processed_root"], "processed_root"),
        frames_before=_nonnegative_integer(data, "frames_before", 5),
        frames_after=_nonnegative_integer(data, "frames_after", 4),
    )
