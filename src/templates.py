"""Experiment templates (templates/*.yaml): fixed model code + default config per data type.

Agents pick a template and adjust config; they never write training code.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from .config import REPO_ROOT, deep_merge

TEMPLATES_DIR = REPO_ROOT / "templates"
MODALITY_TEMPLATE = {"tabular": "tabular", "text": "text", "image": "image"}


def list_templates() -> list[str]:
    return sorted(p.stem for p in TEMPLATES_DIR.glob("*.yaml"))


def load_template(name: str) -> dict:
    path = TEMPLATES_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown template '{name}'. Available: {list_templates()}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.pop("description", None)
    return data


def describe_templates() -> dict[str, str]:
    out = {}
    for name in list_templates():
        data = yaml.safe_load((TEMPLATES_DIR / f"{name}.yaml").read_text(encoding="utf-8")) or {}
        out[name] = data.get("description", "")
    return out


def apply_template(cfg: dict, name: str) -> dict:
    return deep_merge(cfg, load_template(name))
