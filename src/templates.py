"""Experiment templates (templates/*.yaml): fixed model code + default config per data type.

Agents pick a template and adjust config; they never write training code.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from .config import RESOURCES_DIR, WORKSPACE, deep_merge

# Built-in templates ship inside the package; a workspace may add or override
# templates in its own `templates/` folder.
TEMPLATES_DIR = RESOURCES_DIR / "templates"
MODALITY_TEMPLATE = {"tabular": "tabular", "text": "text", "image": "image", "detection": "detection"}


def _template_dirs() -> list[Path]:
    return [WORKSPACE / "templates", TEMPLATES_DIR]


def _template_path(name: str) -> Path | None:
    for d in _template_dirs():
        if (d / f"{name}.yaml").is_file():
            return d / f"{name}.yaml"
    return None


def list_templates() -> list[str]:
    return sorted({p.stem for d in _template_dirs() if d.is_dir() for p in d.glob("*.yaml")})


def load_template(name: str) -> dict:
    path = _template_path(name)
    if path is None:
        raise FileNotFoundError(f"Unknown template '{name}'. Available: {list_templates()}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.pop("description", None)
    return data


def describe_templates() -> dict[str, str]:
    out = {}
    for name in list_templates():
        data = yaml.safe_load(_template_path(name).read_text(encoding="utf-8")) or {}
        out[name] = data.get("description", "")
    return out


def apply_template(cfg: dict, name: str) -> dict:
    return deep_merge(cfg, load_template(name))
