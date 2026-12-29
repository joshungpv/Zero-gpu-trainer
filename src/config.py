"""Load, merge and validate config/experiment.yaml.

The config is the single flat, on-disk source of truth for an experiment, so
any agent or person can pick a run up mid-way.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent          # the installed `zgpu` package
RESOURCES_DIR = PACKAGE_DIR / "resources"              # templates + workspace skeleton (package data)
DEFAULT_CONFIG_PATH = RESOURCES_DIR / "workspace" / "config" / "experiment.yaml"


def find_workspace() -> Path:
    """The experiment folder: $ZGPU_WORKSPACE, else the nearest folder (cwd or a parent)
    that has config/experiment.yaml, else the current directory (`zgpu init` fills it).
    A git clone of the repo is itself a workspace; a `pip install git+...` install
    uses any folder you run `zgpu init` in."""
    env = os.environ.get("ZGPU_WORKSPACE")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for d in (cwd, *cwd.parents):
        if (d / "config" / "experiment.yaml").is_file():
            return d
    return cwd


WORKSPACE = find_workspace()
REPO_ROOT = WORKSPACE  # kept for older imports: "repo root" now means the workspace
CONFIG_PATH = WORKSPACE / "config" / "experiment.yaml"
# Flat run state (spec.md + logs/). ZGPU_STATE_DIR lets tests keep it out of the workspace.
STATE_DIR = Path(os.environ.get("ZGPU_STATE_DIR", WORKSPACE))
SPEC_PATH = STATE_DIR / "spec.md"
LOGS_DIR = STATE_DIR / "logs"
HISTORY_PATH = LOGS_DIR / "experiment_history.csv"
RUN_STATE_PATH = LOGS_DIR / "run_state.json"

TASK_TYPES = {"classification", "regression", "text_classification", "image_classification",
              "object_detection"}
MODALITIES = {"tabular", "text", "image", "detection"}
MODEL_FAMILIES = {
    "lightgbm", "random_forest", "logistic_regression", "ridge", "tfidf_logreg", "resnet18", "yolo",
}
DET_FORMATS = {"visdrone", "coco", "voc", "yolo"}
GPUS = {None, "T4", "L4", "A100", "H100", "G4"}
AGENTS = {"agy", "claude", "none"}

# Sections an agent must never change unless the user explicitly asks.
LOCKED_SECTIONS = ("split", "evaluation")

DEFAULTS: dict[str, Any] = {
    "project": {"name": "zgpu-project", "seed": 42},
    "task": {
        "type": "classification", "modality": "tabular", "target": None,
        "text_column": None, "primary_metric": "f1_macro", "direction": "maximize",
    },
    "data": {"drive_path": None, "files": [], "drop_columns": [], "format": None},
    "split": {"test_size": 0.2, "val_size": 0.1, "stratify": True, "group_column": None},
    "model": {"template": "tabular", "family": "lightgbm", "params": {}},
    "training": {"early_stopping_rounds": 50, "max_epochs": 20, "patience": 3, "batch_size": 64},
    "tuning": {"n_trials": 30, "timeout_minutes": 90, "target_score": None, "study_name": None,
               "search_space": {}},
    "evaluation": {"metrics": []},
    "paths": {
        "drive_root": "/content/drive/MyDrive/zgpu/zgpu-project",
        "local_data": "/content/data",
        "local_work": "/content/zgpu_work",
        "remote_code": "/content/zero-gpu-trainer",
    },
    "colab": {
        "backend": "colab_cli", "session": "zgpu", "gpu": "T4", "max_runtime_hours": 3,
        "gpu_fallbacks": [], "alloc_retries": 2, "alloc_retry_seconds": 60,
        "code_sync": "upload", "repo_url": None, "repo_ref": None,
    },
    "drive": {"backend": "auto"},
    "compute": {"backend": "colab"},
    "bridge": {"target": "colab", "max_hours": 3},
    "targets": {},
    "kaggle": {
        "username": None, "gpu": "T4", "max_hours": 3, "internet": True, "private": True,
        "datasets": [], "competitions": [], "models": [], "kernel_sources": [], "kernel_slug": None,
        "max_code_mb": 1.0, "download_outputs": True,
    },
    "ssh": {
        "host": None, "user": None, "port": 22, "key_path": None, "workdir": "~/zgpu",
        "python": "python3", "venv": True, "max_runtime_hours": 2, "sync_back": "auto",
        "local_mirror": "runs", "rclone_remote": None, "options": [], "reconnects": 5,
    },
    "agent": {"default": "agy", "fallback": "claude", "timeout_seconds": 300},
}


class ConfigError(ValueError):
    """Raised when config/experiment.yaml is invalid."""


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None) -> dict:
    if path:
        path = Path(path)
    else:  # outside a workspace fall back to the packaged default config
        path = CONFIG_PATH if CONFIG_PATH.exists() else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"Config not found: {path}")
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return deep_merge(DEFAULTS, raw)


def save_config(cfg: dict, path: str | Path | None = None, header: str | None = None) -> Path:
    path = Path(path) if path else CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    if header:
        text = "".join(f"# {line}\n" for line in header.splitlines()) + text
    path.write_text(text, encoding="utf-8")
    return path


def validate_config(cfg: dict) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    errors: list[str] = []
    task, model, split = cfg.get("task", {}), cfg.get("model", {}), cfg.get("split", {})

    if task.get("type") not in TASK_TYPES:
        errors.append(f"task.type must be one of {sorted(TASK_TYPES)}")
    if task.get("modality") not in MODALITIES:
        errors.append(f"task.modality must be one of {sorted(MODALITIES)}")
    if task.get("direction") not in {"maximize", "minimize"}:
        errors.append("task.direction must be maximize or minimize")
    if task.get("modality") in {"tabular", "text"} and not task.get("target"):
        errors.append("task.target is required for tabular/text tasks")
    if task.get("modality") == "text" and not task.get("text_column"):
        errors.append("task.text_column is required for text tasks")

    from .evaluate import METRICS, metric_direction  # local import: avoid cycle

    metric = task.get("primary_metric")
    if metric not in METRICS:
        errors.append(f"task.primary_metric must be one of {sorted(METRICS)}")
    elif metric_direction(metric) != task.get("direction"):
        errors.append(f"task.direction should be {metric_direction(metric)} for {metric}")
    regression = task.get("type") == "regression"
    kind = {"regression": "regression", "object_detection": "detection"}.get(task.get("type"), "classification")
    if metric in METRICS and METRICS[metric]["kind"] != kind:
        errors.append(f"metric {metric} does not fit task.type {task.get('type')}")
    detection = task.get("type") == "object_detection"
    if detection != (task.get("modality") == "detection"):
        errors.append("task.type object_detection goes with task.modality detection")
    if detection != (model.get("family") == "yolo"):
        errors.append("model.family yolo is for object_detection (and object_detection needs yolo)")
    if detection and cfg.get("data", {}).get("format") not in DET_FORMATS:
        errors.append(f"data.format must be one of {sorted(DET_FORMATS)} for object detection")

    if model.get("family") not in MODEL_FAMILIES:
        errors.append(f"model.family must be one of {sorted(MODEL_FAMILIES)}")
    if model.get("family") in {"logistic_regression", "tfidf_logreg"} and regression:
        errors.append(f"model.family {model.get('family')} cannot do regression")
    if model.get("family") == "ridge" and not regression:
        errors.append("model.family ridge is for regression only")

    ts, vs = split.get("test_size"), split.get("val_size")
    for name, value in (("split.test_size", ts), ("split.val_size", vs)):
        if not isinstance(value, (int, float)) or not 0 < value < 1:
            errors.append(f"{name} must be a number between 0 and 1")
    if isinstance(ts, (int, float)) and isinstance(vs, (int, float)) and ts + vs >= 0.9:
        errors.append("split.test_size + split.val_size must leave at least 10% for training")

    tuning = cfg.get("tuning", {})
    if not isinstance(tuning.get("n_trials"), int) or tuning["n_trials"] < 1:
        errors.append("tuning.n_trials must be a positive integer")

    colab = cfg.get("colab", {})
    if colab.get("backend") not in {"colab_cli", "local"}:
        errors.append("colab.backend must be colab_cli or local")
    if colab.get("gpu") not in GPUS:
        errors.append(f"colab.gpu must be one of {sorted(g for g in GPUS if g)} or null")
    for g in colab.get("gpu_fallbacks") or []:
        if g not in GPUS:
            errors.append(f"colab.gpu_fallbacks: unknown accelerator {g}")
    if colab.get("code_sync") not in {"upload", "git"}:
        errors.append("colab.code_sync must be upload or git")
    if colab.get("code_sync") == "git" and not colab.get("repo_url"):
        errors.append("colab.repo_url is required when colab.code_sync is git")

    bridge = cfg.get("bridge") or {}
    if not isinstance(bridge.get("target", "colab"), str) or not bridge.get("target", "colab"):
        errors.append("bridge.target must be colab or a target name (e.g. gpu0)")
    for name, spec in (cfg.get("targets") or {}).items():
        if not isinstance(spec, dict) or not spec.get("host"):
            errors.append(f"targets.{name} needs at least host: (or use a Host alias from ~/.ssh/config)")
        elif any(spec.get(k) for k in ("password", "passphrase", "private_key")):
            errors.append(f"targets.{name}: passwords/keys are not stored in config; use key_path")

    kg = cfg.get("kaggle") or {}
    if kg.get("gpu") not in (None, "cpu", "CPU", "T4", "P100", "L4", "L4X1", "A100", "H100"):
        errors.append("kaggle.gpu must be T4, P100, L4, cpu or null")
    try:
        if not 0 < float(kg.get("max_hours", 3)) <= 12:
            raise ValueError
    except (TypeError, ValueError):
        errors.append("kaggle.max_hours must be > 0 and <= 12 (Kaggle ends a session after 12 h)")
    for key in ("datasets", "competitions", "models", "kernel_sources"):
        if not isinstance(kg.get(key, []), list):
            errors.append(f"kaggle.{key} must be a list")
    if any(kg.get(k) for k in ("key", "token", "api_key", "password")):
        errors.append("kaggle: tokens are not stored in config; use `zgpu auth --kaggle-json`")

    compute = (cfg.get("compute") or {}).get("backend", "colab")
    if compute not in {"colab", "ssh"}:
        errors.append("compute.backend must be colab or ssh")
    if compute == "ssh":
        errors += validate_ssh(cfg.get("ssh") or {})

    if cfg.get("drive", {}).get("backend") not in {"auto", "colab", "local", "api"}:
        errors.append("drive.backend must be auto, colab, local or api")
    hours = colab.get("max_runtime_hours")
    if hours is not None and (not isinstance(hours, (int, float)) or hours <= 0):
        errors.append("colab.max_runtime_hours must be a positive number or null")
    tmo = tuning.get("timeout_minutes")
    if tmo is not None and (not isinstance(tmo, (int, float)) or tmo <= 0):
        errors.append("tuning.timeout_minutes must be a positive number or null")
    ts_ = tuning.get("target_score")
    if ts_ is not None and not isinstance(ts_, (int, float)):
        errors.append("tuning.target_score must be a number or null")

    agent = cfg.get("agent", {})
    for key in ("default", "fallback"):
        if agent.get(key) not in AGENTS:
            errors.append(f"agent.{key} must be one of {sorted(AGENTS)}")
    if not isinstance(agent.get("timeout_seconds"), (int, float)) or agent["timeout_seconds"] <= 0:
        errors.append("agent.timeout_seconds must be a positive number")

    if not cfg.get("paths", {}).get("drive_root"):
        errors.append("paths.drive_root is required (all run state lives there)")
    return errors


SSH_MAX_HOURS_LIMIT = 72  # a typo like 300 h on a rented GPU is expensive; raise the cap here if you mean it


def validate_ssh(s: dict) -> list[str]:
    errors: list[str] = []
    if not s.get("host"):
        errors.append("ssh.host is required when compute.backend is ssh")
    if not isinstance(s.get("port"), int) or not 0 < s["port"] < 65536:
        errors.append("ssh.port must be a port number")
    for secret in ("password", "passphrase", "private_key"):
        if s.get(secret):
            errors.append(f"ssh.{secret} is not supported: use key auth (ssh.key_path) and keep "
                          "secrets out of config")
    key = s.get("key_path")
    if key:
        kp = Path(os.path.expanduser(str(key))).resolve()
        if kp.is_relative_to(WORKSPACE.resolve()):
            errors.append("ssh.key_path points inside the workspace: keep SSH keys in ~/.ssh so they "
                          "are never committed or uploaded")
    hours = s.get("max_runtime_hours")
    if not isinstance(hours, (int, float)) or isinstance(hours, bool) or not 0 < hours <= SSH_MAX_HOURS_LIMIT:
        errors.append(f"ssh.max_runtime_hours is required on a paid machine: a number of hours, "
                      f"0 < h <= {SSH_MAX_HOURS_LIMIT}")
    if s.get("sync_back") not in {"auto", "rsync", "scp", "none"}:
        errors.append("ssh.sync_back must be auto, rsync, scp or none")
    if not isinstance(s.get("options") or [], list):
        errors.append("ssh.options must be a list of ssh -o options, e.g. ['ProxyJump=bastion']")
    return errors


def ensure_valid(cfg: dict) -> dict:
    errors = validate_config(cfg)
    if errors:
        raise ConfigError("Invalid config:\n- " + "\n- ".join(errors))
    return cfg


def study_name(cfg: dict) -> str:
    return cfg["tuning"].get("study_name") or cfg["project"]["name"]
