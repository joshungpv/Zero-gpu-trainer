"""Turn (prompt + dataset profile) into config/experiment.yaml and spec.md.

1. A heuristic plan is always built first from the profile and templates/.
2. The configured agent (agy by default, claude as fallback) may refine it
   with partial overrides; LOCKED sections are stripped.
3. The merged config must pass validation, otherwise the heuristic plan is used.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .config import WORKSPACE, deep_merge, load_config, validate_config
from .evaluate import metric_direction
from .templates import MODALITY_TEMPLATE, apply_template, describe_templates

MIN_ROWS = 50


class PlanError(RuntimeError):
    """The data does not match any template: stop before anything runs on Colab."""
MIN_PER_CLASS = 5


def slugify(text: str, default: str = "zgpu-project") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40] or default


def check_conventions(profile: dict) -> list[str]:
    """Problems with the Drive folder against docs/DATA_CONVENTIONS.md."""
    issues: list[str] = []
    modality = profile.get("modality")
    if modality in {"unknown", "archive", None}:
        issues.append("Could not find tables or images. See docs/DATA_CONVENTIONS.md for the expected layout.")
    if modality in {"tabular", "text"}:
        if not profile.get("columns"):
            issues.append("No readable table file (csv/tsv/parquet/jsonl) found.")
        elif profile.get("n_rows_sampled", 0) < MIN_ROWS:
            issues.append(f"Only {profile.get('n_rows_sampled')} rows sampled; at least {MIN_ROWS} are needed.")
        if len(profile.get("table_files", [])) > 1:
            issues.append("Several table files found; set data.files if they are not parts of one table "
                          "(they must share the same columns).")
    if modality == "detection":
        if not profile.get("detection_format"):
            issues.append("Detection format not recognised; set data.format (visdrone, coco, voc, yolo).")
        splits = profile.get("detection_splits", {})
        if splits and "test" not in splits:
            issues.append("No test split shipped: a seeded hold-out test split is carved from train.")
    if modality == "image":
        classes = profile.get("image_classes", {})
        if len(classes) < 2:
            issues.append("Images must be in one sub-folder per class (<folder>/<class>/<image>); found "
                          f"{len(classes)} class folder(s).")
        small = [c for c, n in classes.items() if n < MIN_PER_CLASS]
        if small:
            issues.append(f"Classes with fewer than {MIN_PER_CLASS} images: {', '.join(small[:10])}")
    return issues


def _budget_from_prompt(prompt: str) -> dict:
    out: dict = {}
    low = prompt.lower()
    m = re.search(r"(\d+)\s*(?:trials?|lần thử)", low)
    if m:
        out.setdefault("tuning", {})["n_trials"] = int(m.group(1))
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:h\b|giờ|hours?)", low)
    if m:
        out.setdefault("colab", {})["max_runtime_hours"] = float(m.group(1).replace(",", "."))
    if re.search(r"\b(cpu|không cần gpu|no gpu)\b", low):
        out.setdefault("colab", {})["gpu"] = None
    m = re.search(r"(\d+)\s*epochs?", low)
    if m:
        out.setdefault("training", {})["max_epochs"] = int(m.group(1))
    m = re.search(r"\b(yolo(?:v?\d+)[nsmlx])\b", low)
    if m:
        out.setdefault("model", {}).setdefault("params", {})["weights"] = m.group(1) + ".pt"
    m = re.search(r"\b(a100|l4|t4|h100|g4)\b", low)
    if m:
        out.setdefault("colab", {})["gpu"] = m.group(1).upper()
    return out


PROMPT_METRICS = [  # (pattern, classification metric, regression metric)
    (r"\bf1\b", "f1_macro", None), (r"\b(roc[ _-]?)?auc\b", "roc_auc", None),
    (r"\baccuracy\b|độ chính xác", "accuracy", None), (r"\blog[ _-]?loss\b", "log_loss", None),
    (r"\brmse\b", None, "rmse"), (r"\bmae\b", None, "mae"), (r"\br2\b|r²", None, "r2"),
    (r"\bmape\b", None, "mape"),
]


def metric_from_prompt(prompt: str, task_type: str) -> str | None:
    low = prompt.lower()
    for pattern, cls_metric, reg_metric in PROMPT_METRICS:
        if re.search(pattern, low):
            m = reg_metric if task_type == "regression" else cls_metric
            if m:
                return m
    return None


def heuristic_config(prompt: str, profile: dict, drive_path: str, base: dict | None = None) -> dict:
    cfg = base or load_config()
    modality = profile.get("modality", "tabular")
    if modality not in MODALITY_TEMPLATE:
        modality = "tabular"
    cfg = apply_template(cfg, MODALITY_TEMPLATE[modality])
    task_type = profile.get("suggested_task_type") or cfg["task"]["type"]
    metric = profile.get("suggested_primary_metric") or cfg["task"]["primary_metric"]
    if modality != "detection":
        metric = metric_from_prompt(prompt, task_type) or metric
    project = slugify(drive_path.rstrip("/").split("/")[-1] or prompt)
    cfg["project"]["name"] = project
    cfg["task"].update({
        "type": task_type, "modality": modality, "primary_metric": metric,
        "direction": metric_direction(metric),
        "target": profile.get("suggested_target") or cfg["task"].get("target"),
        "text_column": profile.get("suggested_text_column") if modality == "text" else None,
    })
    if modality == "tabular" and task_type == "regression":
        cfg["model"]["family"] = "lightgbm"
    if modality == "detection":
        cfg["task"]["target"] = None
        cfg["data"]["format"] = profile.get("detection_format")
    cfg["data"]["drive_path"] = drive_path
    cfg["data"]["drop_columns"] = list(profile.get("suggested_drop_columns") or [])
    sampled = profile.get("sampled_file")
    if sampled and len(profile.get("table_files", [])) > 1 and re.search(r"train", sampled, re.I):
        cfg["data"]["files"] = [sampled]
    if str(cfg["paths"].get("drive_root", "")).startswith("/content/drive/"):
        cfg["paths"]["drive_root"] = f"/content/drive/MyDrive/zgpu/{project}"
    return deep_merge(cfg, _budget_from_prompt(prompt))


def render_spec(cfg: dict, profile: dict, prompt: str, planner: str, notes: list[str],
                agent_spec: str | None = None) -> str:
    t, tu, co = cfg["task"], cfg["tuning"], cfg["colab"]
    cols = ", ".join(c["name"] for c in profile.get("columns", [])[:30]) or "(không có bảng)"
    lines = [
        f"# Spec: {cfg['project']['name']}",
        "",
        f"_Sinh bởi `zgpu run` lúc {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}, planner: {planner}._",
        "_File này là trạng thái phẳng trên đĩa: agent nào vào giữa chừng cũng đọc được._",
        "",
        "## Yêu cầu",
        "",
        prompt.strip(),
        "",
        "## Dữ liệu (chỉ metadata + mẫu nhỏ)",
        "",
        f"- Thư mục Drive: `{cfg['data']['drive_path']}`",
        f"- Loại dữ liệu: {profile.get('modality')} · {profile.get('n_files', '?')} file · "
        f"{round(profile.get('total_bytes', 0) / 1e6, 1)} MB",
        f"- File lấy mẫu: `{profile.get('sampled_file', '-')}` · cột: {cols}",
    ]
    if profile.get("image_classes"):
        lines.append(f"- Lớp ảnh: {json.dumps(profile['image_classes'], ensure_ascii=False)}")
    if profile.get("detection_format"):
        lines.append(f"- Phát hiện vật thể, định dạng `{profile['detection_format']}`, ảnh theo split (mẫu): "
                     f"{json.dumps(profile.get('detection_splits', {}), ensure_ascii=False)}")
        if profile.get("detection_classes"):
            lines.append(f"- Lớp: {', '.join(profile['detection_classes'])}")
        lines.append("- Model: Ultralytics YOLO, giấy phép AGPL-3.0")
    lines += [
        "",
        "## Kế hoạch",
        "",
        f"- Bài toán: **{t['type']}**"
        + (f", target: `{t.get('target')}`" if t.get("target") else "")
        + (f", định dạng dữ liệu: `{cfg['data'].get('format')}`" if cfg["data"].get("format") else "")
        + (f", cột văn bản: `{t['text_column']}`" if t.get("text_column") else ""),
        f"- Metric chính: **{t['primary_metric']}** ({t['direction']})",
        f"- Template: `{cfg['model'].get('template')}`, model family: `{cfg['model']['family']}`",
        f"- Bỏ cột: {cfg['data']['drop_columns'] or 'không'}",
        f"- Huấn luyện: {cfg['training'].get('max_epochs')} epoch, imgsz {cfg['training'].get('imgsz', '-')}, "
        f"weights `{(cfg['model'].get('params') or {}).get('weights', '-')}`"
        if t["type"] == "object_detection" else "- Huấn luyện: theo template",
        "- Giả thuyết: model của template này, tinh chỉnh bằng Optuna trên tập val, "
        "sẽ vượt baseline mặc định; điểm cuối chỉ đo một lần trên tập test giữ riêng.",
        "",
        "## Ngân sách và điểm dừng",
        "",
        f"- Tối đa {tu['n_trials']} trial, {tu.get('timeout_minutes')} phút tuning"
        + (f", dừng sớm khi val đạt {tu['target_score']}" if tu.get("target_score") is not None else ""),
        f"- Runtime Colab: {co.get('gpu') or 'CPU'}, tối đa {co.get('max_runtime_hours')} giờ, "
        "luôn tự tắt khi xong hoặc lỗi",
        "",
        "## Chống rò rỉ dữ liệu (LOCKED)",
        "",
        f"- Split cố định seed={cfg['project']['seed']}: test={cfg['split']['test_size']}, "
        f"val={cfg['split']['val_size']}, stratify={cfg['split']['stratify']}, "
        f"group={cfg['split'].get('group_column')}",
        "- Tập test chỉ dùng trong `zgpu eval`; dấu vân tay split được kiểm lại trước khi đánh giá.",
    ]
    if notes:
        lines += ["", "## Ghi chú và giả định", ""] + [f"- {n}" for n in notes]
    if agent_spec:
        lines += ["", "## Ghi chú của agent", "", agent_spec.strip()]
    lines += ["", "## Trạng thái", "", "- Lịch sử: `logs/experiment_history.csv` · bước hiện tại: `logs/run_state.json`",
              f"- Mọi state (Optuna DB, best model, metrics) nằm ở `{cfg['paths']['drive_root']}`", ""]
    return "\n".join(lines)


def make_plan(prompt: str, profile: dict, drive_path: str, agent_order: list[str],
              timeout_s: int, echo=print, base_cfg: dict | None = None) -> tuple[dict, str, str]:
    """Return (config, spec_markdown, planner_name)."""
    import copy

    from .agent_runner import plan_with_agents, sanitize_overrides

    modality = profile.get("modality")
    if modality not in MODALITY_TEMPLATE:
        raise PlanError(
            f"Could not match the data in {drive_path} to a template (found: {modality}; "
            f"extensions: {profile.get('extensions')}). Templates: tabular/text tables, image class folders, "
            "object detection (VisDrone, COCO, VOC, YOLO). See docs/DATA_CONVENTIONS.md, or set "
            "task/model in config and run again.")
    base = heuristic_config(prompt, profile, drive_path, copy.deepcopy(base_cfg) if base_cfg else None)
    notes = check_conventions(profile)
    notes.append(f"Templates có sẵn: {json.dumps(describe_templates(), ensure_ascii=False)}")
    planner, agent_spec = "heuristic", None
    plan, agent, log = plan_with_agents(prompt, profile, base, agent_order, timeout_s,
                                        cwd=str(WORKSPACE), echo=echo)
    cfg = base
    if plan:
        overrides, dropped = sanitize_overrides(plan.get("config") or {})
        tmpl = (overrides.get("model") or {}).get("template")
        candidate = apply_template(base, tmpl) if tmpl and tmpl != base["model"].get("template") else base
        candidate = deep_merge(candidate, overrides)
        errors = validate_config(candidate)
        if candidate["task"]["modality"] != base["task"]["modality"]:
            errors.append(f"agent changed the data type to {candidate['task']['modality']}, but the profile "
                          f"shows {base['task']['modality']}")
        if errors:
            notes.append(f"Plan của {agent} không hợp lệ ({'; '.join(errors)}), dùng plan heuristic.")
        else:
            cfg, planner, agent_spec = candidate, agent, plan.get("spec_markdown")
            if dropped:
                notes.append(f"Đã bỏ các mục agent không được sửa: {', '.join(dropped)}")
    elif log:
        notes.append("Agent không dùng được, dùng plan heuristic: " + log.replace("\n", "; ")[:400])
    spec = render_spec(cfg, profile, prompt, planner, notes, agent_spec)
    return cfg, spec, planner
