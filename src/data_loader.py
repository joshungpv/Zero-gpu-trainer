"""Read data from the local copy (/content/data on Colab) and make the split.

LOCKED: `make_splits` decides the hold-out test set. Agents must not change
its logic unless the user explicitly asks (see AGENTS.md). The split depends
only on the data, `project.seed` and the `split:` config section, and its
fingerprint is checked again before the final evaluation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

TABLE_EXTS = {".csv", ".tsv", ".parquet", ".jsonl", ".json"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def set_seed(seed: int) -> None:
    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_table(path: Path, nrows: int | None = None) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path, nrows=nrows)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t", nrows=nrows)
    if ext == ".parquet":
        df = pd.read_parquet(path)
        return df.head(nrows) if nrows else df
    if ext in {".jsonl", ".json"}:
        return pd.read_json(path, lines=ext == ".jsonl", nrows=nrows if ext == ".jsonl" else None)
    raise ValueError(f"Unsupported table format: {path}")


def find_table_files(data_dir: Path, files: list[str] | None = None) -> list[Path]:
    if files:
        return [data_dir / f for f in files]
    found = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in TABLE_EXTS
                   and not p.name.startswith("."))
    if not found:
        raise FileNotFoundError(f"No table files ({', '.join(sorted(TABLE_EXTS))}) under {data_dir}")
    return found


def load_table(cfg: dict, data_dir: str | Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    paths = find_table_files(data_dir, cfg["data"].get("files"))
    frames = [read_table(p) for p in paths]
    if len(frames) > 1:
        cols = set(frames[0].columns)
        same = [f for f in frames if set(f.columns) == cols]
        if len(same) != len(frames):
            raise ValueError(
                "Table files have different columns. List the file(s) to use in data.files: "
                + ", ".join(str(p.relative_to(data_dir)) for p in paths)
            )
    df = pd.concat(frames, ignore_index=True)
    drop = [c for c in cfg["data"].get("drop_columns", []) if c in df.columns]
    return coerce_numeric_text(df.drop(columns=drop))


def coerce_numeric_text(df: pd.DataFrame, min_share: float = 0.95) -> pd.DataFrame:
    """Text columns that are really numbers with a few blanks (e.g. Telco's TotalCharges " ")
    become numeric, blanks become NaN. Only when >= 95% of the non-blank values parse."""
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        text = s.astype("string").str.strip()
        nonblank = text[text.notna() & (text != "")]
        if nonblank.empty:
            continue
        parsed = pd.to_numeric(nonblank, errors="coerce")
        if parsed.notna().mean() >= min_share:
            df[col] = pd.to_numeric(text.replace("", pd.NA), errors="coerce")
    return df


def load_image_index(data_dir: str | Path) -> pd.DataFrame:
    """Index an image folder laid out as <root>/<class>/<image> (any depth)."""
    data_dir = Path(data_dir)
    rows = [{"path": str(p), "label": p.parent.name}
            for p in sorted(data_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not rows:
        raise FileNotFoundError(f"No images found under {data_dir}")
    return pd.DataFrame(rows)


def make_splits(df: pd.DataFrame, cfg: dict, target: str | None) -> dict[str, np.ndarray]:
    """LOCKED: deterministic train/val/test split by row position."""
    split = cfg["split"]
    seed = int(cfg["project"]["seed"])
    n = len(df)
    idx = np.arange(n)
    test_size, val_size = float(split["test_size"]), float(split["val_size"])
    is_cls = cfg["task"]["type"] != "regression"
    group_col = split.get("group_column")

    if group_col:
        groups = df[group_col].to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        trainval, test = next(gss.split(idx, groups=groups))
        rel_val = val_size / (1.0 - test_size)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
        tr_rel, va_rel = next(gss2.split(trainval, groups=groups[trainval]))
        train, val = trainval[tr_rel], trainval[va_rel]
    else:
        strat = None
        if is_cls and split.get("stratify") and target is not None:
            y = df[target]
            counts = y.value_counts()
            strat = y.to_numpy() if counts.min() >= 3 else None
        trainval, test = train_test_split(idx, test_size=test_size, random_state=seed,
                                          stratify=strat)
        rel_val = val_size / (1.0 - test_size)
        strat2 = strat[trainval] if strat is not None else None
        train, val = train_test_split(trainval, test_size=rel_val, random_state=seed,
                                      stratify=strat2)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def split_fingerprint(df: pd.DataFrame, splits: dict[str, np.ndarray], cfg: dict) -> str:
    h = hashlib.sha256()
    h.update(str(len(df)).encode())
    h.update(",".join(map(str, df.columns)).encode())
    h.update(json.dumps(cfg["split"], sort_keys=True).encode())
    h.update(str(cfg["project"]["seed"]).encode())
    h.update(splits["test"].tobytes())
    # Content of the test rows, so silently edited data is caught too.
    h.update(pd.util.hash_pandas_object(df.iloc[splits["test"]], index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


@dataclass
class SplitData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    target: str
    features: list[str]
    task_type: str
    modality: str
    fingerprint: str
    classes: list = field(default_factory=list)

    def X(self, part: pd.DataFrame) -> pd.DataFrame:
        return part[self.features]

    def y(self, part: pd.DataFrame) -> np.ndarray:
        values = part[self.target]
        if self.classes:
            mapping = {c: i for i, c in enumerate(self.classes)}
            return values.map(mapping).to_numpy()
        return values.to_numpy(dtype=float)


def load_splits(cfg: dict, data_dir: str | Path) -> SplitData:
    set_seed(int(cfg["project"]["seed"]))
    task = cfg["task"]
    if task["modality"] == "image":
        df = load_image_index(data_dir)
        target, features = "label", ["path"]
    else:
        df = load_table(cfg, data_dir)
        target = task["target"]
        if target not in df.columns:
            raise KeyError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
        df = df[df[target].notna()].reset_index(drop=True)
        if task["modality"] == "text":
            features = [task["text_column"]]
        else:
            group_col = cfg["split"].get("group_column")
            features = [c for c in df.columns if c not in {target, group_col}]

    splits = make_splits(df, cfg, target)
    classes = sorted(df[target].unique().tolist(), key=str) if task["type"] != "regression" else []
    return SplitData(
        train=df.iloc[splits["train"]].reset_index(drop=True),
        val=df.iloc[splits["val"]].reset_index(drop=True),
        test=df.iloc[splits["test"]].reset_index(drop=True),
        target=target, features=features, task_type=task["type"], modality=task["modality"],
        fingerprint=split_fingerprint(df, splits, cfg), classes=classes,
    )
