"""Configuration loading, path resolution, and JSON/directory helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config at {p} must be a YAML mapping, got {type(data).__name__}")
    return data


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load default config, merge optional scenario/user config, and apply overrides."""
    cfg: dict[str, Any] = {}
    if DEFAULT_CONFIG_PATH.exists():
        cfg = load_yaml(DEFAULT_CONFIG_PATH)

    if config_path is not None:
        custom = load_yaml(config_path)
        cfg = deep_merge(cfg, custom)

    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def resolve_path(path: str | Path, fallback: str | Path | None = None) -> Path:
    """Resolve a path relative to CWD or repo root, with an optional fallback."""
    p = Path(path)
    if p.exists():
        return p
    if not p.is_absolute():
        repo_rel = REPO_ROOT / p
        if repo_rel.exists():
            return repo_rel
    if fallback is not None:
        fb = Path(fallback)
        if fb.exists():
            return fb
        if not fb.is_absolute() and (REPO_ROOT / fb).exists():
            return REPO_ROOT / fb
    return p


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a dictionary cleanly as formatted JSON."""
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
