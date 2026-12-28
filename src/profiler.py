"""Profile a dataset folder by reading only metadata and a small sample.

Self-contained on purpose (stdlib + pandas, no package imports), so the same
file can run on this machine (Drive for desktop folder), against the Drive API,
or be sent to a CPU Colab VM that has Drive mounted. It never loads a whole
large file: tables are read with a row limit, archives by their file list.

Output: a JSON-able dict with modality, files, columns, missing values and a
suggested target / task_type / primary_metric.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

TABLE_EXTS = {".csv", ".tsv", ".parquet", ".jsonl", ".json"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
TEXT_EXTS = {".txt"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
TARGET_HINTS = ["target", "label", "labels", "class", "y", "outcome", "churn", "price",
                "sentiment", "category", "is_fraud", "fraud", "survived", "default", "score"]
MAX_LISTED_FILES = 5000
SAMPLE_ROWS = 2000


def _ext(name: str) -> str:
    low = name.lower()
    for suf in ARCHIVE_SUFFIXES:
        if low.endswith(suf):
            return suf
    return Path(low).suffix


def _read_sample(path: Path | None = None, data: bytes | None = None, ext: str = ".csv"):
    import pandas as pd

    src: Any = path if path is not None else io.BytesIO(data or b"")
    if ext == ".csv":
        return pd.read_csv(src, nrows=SAMPLE_ROWS)
    if ext == ".tsv":
        return pd.read_csv(src, sep="\t", nrows=SAMPLE_ROWS)
    if ext == ".jsonl":
        return pd.read_json(src, lines=True, nrows=SAMPLE_ROWS)
    if ext == ".json":
        return pd.read_json(src).head(SAMPLE_ROWS)
    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(src)
            return next(pf.iter_batches(batch_size=SAMPLE_ROWS)).to_pandas()
        except ImportError:
            return pd.read_parquet(src).head(SAMPLE_ROWS)
    raise ValueError(ext)


def _short(v: Any, n: int = 80) -> Any:
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "…"
    if isinstance(v, float) and v != v:
        return None
    return v


def profile_table(df, prompt: str = "") -> dict:
    import pandas as pd

    for c in df.columns:  # numbers stored as text with a few blanks (same rule as training)
        s = df[c]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            t = s.astype("string").str.strip()
            nb = t[t.notna() & (t != "")]
            if len(nb) and pd.to_numeric(nb, errors="coerce").notna().mean() >= 0.95:
                df[c] = pd.to_numeric(t.replace("", pd.NA), errors="coerce")
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        info = {
            "name": str(c), "dtype": str(s.dtype),
            "missing_ratio": round(float(s.isna().mean()), 4) if n else 0.0,
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            lengths = s.dropna().astype(str).str.len()
            info["avg_len"] = round(float(lengths.mean()), 1) if len(lengths) else 0.0
        cols.append(info)

    target = guess_target(df, prompt)
    text_col = guess_text_column(cols, exclude=target)
    task_type, metric = suggest_task(df, target, text_col)
    id_like = [ci["name"] for ci in cols
               if ci["name"] != target and n > 20 and ci["n_unique"] >= 0.98 * n
               and (re.search(r"id$|^id_|uuid|^index$", ci["name"].lower())
                    or str(df[ci["name"]].dtype).startswith("int"))]
    return {
        "n_rows_sampled": n,
        "columns": cols,
        "sample_rows": [{str(k): _short(v) for k, v in r.items()} for r in df.head(3).to_dict("records")],
        "suggested_target": target,
        "suggested_text_column": text_col if task_type == "text_classification" else None,
        "suggested_task_type": task_type,
        "suggested_primary_metric": metric,
        "suggested_drop_columns": id_like,
    }


def guess_target(df, prompt: str = "") -> str | None:
    cols = [str(c) for c in df.columns]
    low = prompt.lower()
    # 1) a column named in the prompt (longest name first, whole-word match)
    for c in sorted(cols, key=len, reverse=True):
        if re.search(rf"(?<![\w]){re.escape(c.lower())}(?![\w])", low):
            if c.lower() not in {"id", "date", "time"}:
                return c
    # 2) common target names
    by_low = {c.lower(): c for c in cols}
    for hint in TARGET_HINTS:
        if hint in by_low:
            return by_low[hint]
    # 3) last column
    return cols[-1] if cols else None


def guess_text_column(cols: list[dict], exclude: str | None) -> str | None:
    best = None
    for ci in cols:
        if ci["name"] == exclude or "avg_len" not in ci:
            continue
        if ci["avg_len"] >= 40 and (best is None or ci["avg_len"] > best["avg_len"]):
            best = ci
    return best["name"] if best else None


def suggest_task(df, target: str | None, text_col: str | None) -> tuple[str, str]:
    import pandas as pd

    if target is None or target not in df.columns:
        return "classification", "f1_macro"
    y = df[target].dropna()
    numeric = pd.api.types.is_numeric_dtype(y)
    n_unique = y.nunique()
    is_float = pd.api.types.is_float_dtype(y) and not (y == y.round()).all()
    if numeric and (is_float or n_unique > max(20, int(0.05 * len(y)))):
        return "regression", "rmse"
    if text_col is not None:
        return "text_classification", "f1_macro"
    if n_unique == 2:
        return "classification", "roc_auc"
    return "classification", "f1_macro"


def _summarise_listing(entries: list[tuple[str, int]]) -> dict:
    exts = Counter(_ext(name) for name, _ in entries)
    total = sum(size for _, size in entries)
    n_img = sum(v for k, v in exts.items() if k in IMAGE_EXTS)
    n_tab = sum(v for k, v in exts.items() if k in TABLE_EXTS)
    n_arc = sum(v for k, v in exts.items() if k in ARCHIVE_SUFFIXES)
    n_txt = sum(v for k, v in exts.items() if k in TEXT_EXTS)
    if n_img and n_img >= n_tab:
        modality = "image"
    elif n_tab:
        modality = "tabular"
    elif n_txt:
        modality = "text"
    elif n_arc:
        modality = "archive"
    else:
        modality = "unknown"
    return {"n_files": len(entries), "total_bytes": total, "extensions": dict(exts.most_common(15)),
            "modality": modality}


def detect_detection_format(names: list[str]) -> str | None:
    """Object detection layouts, from relative file paths only (works for zip listings too)."""
    low = [n.replace("\\", "/") for n in names]
    has = lambda pred: any(pred(n) for n in low)  # noqa: E731
    if has(lambda n: "visdrone" in n.lower() and "/annotations/" in n and n.endswith(".txt")):
        return "visdrone"
    if has(lambda n: "Annotations/" in n and n.endswith(".xml")) and has(lambda n: "JPEGImages/" in n):
        return "voc"
    if (has(lambda n: n.endswith("data.yaml")) or has(lambda n: "labels/" in n and n.endswith(".txt"))) \
            and has(lambda n: "images/" in n and _ext(n) in IMAGE_EXTS):
        return "yolo"
    if has(lambda n: n.endswith(".json") and ("instances" in n.split("/")[-1] or "annotations/" in n)) \
            and has(lambda n: _ext(n) in IMAGE_EXTS):
        return "coco"
    if has(lambda n: "/annotations/" in n and n.endswith(".txt")) and has(lambda n: "/images/" in n):
        return "visdrone"  # VisDrone-style layout without the name
    return None


def _detection_splits(names: list[str]) -> dict[str, int]:
    counts: Counter = Counter()
    for n in names:
        if _ext(n) not in IMAGE_EXTS:
            continue
        split = "unsplit"
        for part in n.lower().split("/")[:-1]:
            if "test" in part:
                split = "test"
            elif re.search(r"(^|[^a-z])val|valid", part):
                split = "val"
            elif "train" in part:
                split = "train"
        counts[split] += 1
    return dict(counts)


def _image_classes(paths: list[str]) -> dict[str, int]:
    return dict(Counter(Path(p).parent.name for p in paths if _ext(p) in IMAGE_EXTS).most_common(50))


def profile_local(root: str | Path, prompt: str = "") -> dict:
    """Profile a folder on a filesystem (Drive for desktop, or /content/drive on Colab)."""
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")
    entries: list[tuple[str, int]] = []
    truncated = False
    if root.is_file():
        entries.append((root.name, root.stat().st_size))
    else:
        # Sample every folder (not just the first N files found) so big datasets such as
        # VisDrone (images/ + annotations/ per split) are recognised; names only, no reading.
        import os

        per_dir = max(50, MAX_LISTED_FILES // 50)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            names = sorted(f for f in filenames if not f.startswith("."))
            if len(names) > per_dir:
                truncated = True
            for f in names[:per_dir]:
                p = Path(dirpath) / f
                entries.append((str(p.relative_to(root)), p.stat().st_size))
            if len(entries) >= MAX_LISTED_FILES:
                truncated = True
                break
    prof: dict[str, Any] = {"source": str(root), "listing_truncated": truncated,
                            **_summarise_listing(entries)}
    base = root if root.is_dir() else root.parent

    # look inside archives by their file list only
    archives = [name for name, _ in entries if _ext(name) == ".zip"][:3]
    inner: list[tuple[str, int]] = []
    for name in archives:
        try:
            with zipfile.ZipFile(base / name) as zf:
                inner += [(i.filename, i.file_size) for i in zf.infolist() if not i.is_dir()][:MAX_LISTED_FILES]
        except (zipfile.BadZipFile, OSError):
            continue
    if inner:
        prof["archive_contents"] = _summarise_listing(inner)
        if prof["modality"] in {"archive", "unknown"}:
            prof["modality"] = prof["archive_contents"]["modality"]

    all_names = [n for n, _ in entries] + [n for n, _ in inner]
    det = detect_detection_format(all_names)
    if det:
        prof.update(modality="detection", detection_format=det,
                    detection_splits=_detection_splits(all_names),
                    suggested_task_type="object_detection", suggested_primary_metric="map50_95",
                    suggested_target=None)
        if det == "visdrone":
            prof["detection_classes"] = ["pedestrian", "people", "bicycle", "car", "van", "truck",
                                         "tricycle", "awning-tricycle", "bus", "motor"]
        return prof

    if prof["modality"] == "image":
        names = [n for n, _ in entries] or [n for n, _ in inner]
        prof["image_classes"] = _image_classes(names if entries and any(_ext(n) in IMAGE_EXTS for n in names)
                                               else [n for n, _ in inner])
        prof.update(suggested_task_type="image_classification", suggested_primary_metric="accuracy",
                    suggested_target="label")
        return prof

    tables = sorted((n for n, _ in entries if _ext(n) in TABLE_EXTS), key=lambda n: (n.count("/"), n))
    prof["table_files"] = tables[:50]
    if tables:
        main = next((t for t in tables if re.search(r"train", t, re.I)), tables[0])
        df = _read_sample(path=base / main, ext=_ext(main))
        prof["sampled_file"] = main
        prof.update(profile_table(df, prompt))
        if prof["suggested_task_type"] == "text_classification":
            prof["modality"] = "text"
    elif inner:
        prof["note"] = "Tables are inside an archive; they are extracted on the Colab VM before training."
    return prof


def profile_drive_api(service, folder_id: str, prompt: str = "", max_bytes: int = 2_000_000) -> dict:
    """Profile a Drive folder through the Drive API: listing + first bytes of one table."""
    entries: list[tuple[str, int]] = []
    ids: dict[str, str] = {}
    stack = [(folder_id, "")]
    while stack and len(entries) < MAX_LISTED_FILES:
        fid, prefix = stack.pop()
        token = None
        while True:
            resp = service.files().list(
                q=f"'{fid}' in parents and trashed = false", pageToken=token,
                fields="nextPageToken, files(id, name, mimeType, size)", pageSize=1000,
                supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
            for f in resp.get("files", []):
                rel = f"{prefix}{f['name']}"
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    stack.append((f["id"], rel + "/"))
                else:
                    entries.append((rel, int(f.get("size", 0))))
                    ids[rel] = f["id"]
            token = resp.get("nextPageToken")
            if not token:
                break
    prof: dict[str, Any] = {"source": f"drive:{folder_id}", **_summarise_listing(entries)}
    det = detect_detection_format([n for n, _ in entries])
    if det:
        prof.update(modality="detection", detection_format=det,
                    detection_splits=_detection_splits([n for n, _ in entries]),
                    suggested_task_type="object_detection", suggested_primary_metric="map50_95",
                    suggested_target=None)
        return prof
    if prof["modality"] == "image":
        prof["image_classes"] = _image_classes([n for n, _ in entries])
        prof.update(suggested_task_type="image_classification", suggested_primary_metric="accuracy",
                    suggested_target="label")
        return prof
    tables = [n for n, _ in entries if _ext(n) in {".csv", ".tsv", ".jsonl"}]
    prof["table_files"] = tables[:50]
    if tables:
        main = next((t for t in tables if re.search(r"train", t, re.I)), tables[0])
        req = service.files().get_media(fileId=ids[main])
        req.headers["Range"] = f"bytes=0-{max_bytes - 1}"
        data = req.execute()
        if len(data) >= max_bytes:  # drop the partial last line
            data = data[: data.rfind(b"\n") + 1]
        prof["sampled_file"] = main
        prof.update(profile_table(_read_sample(data=data, ext=_ext(main)), prompt))
        if prof["suggested_task_type"] == "text_classification":
            prof["modality"] = "text"
    return prof


if __name__ == "__main__":  # used on the Colab VM: python profiler.py <path> [prompt]
    import sys

    result = profile_local(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
    print("ZGPU_PROFILE_JSON=" + json.dumps(result, default=str, ensure_ascii=False))
