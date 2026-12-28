"""Model building and training with checkpoints and early stopping.

Tabular/text models use scikit-learn / LightGBM (CPU is fine, GPU not needed).
Image models (resnet18) use the optional `torch` extra and checkpoint every
epoch to Drive, so an interrupted trial resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data_loader import SplitData
from .evaluate import score, task_kind

# ---------------------------------------------------------------- search spaces
DEFAULT_SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "lightgbm": {
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
        "num_leaves": {"type": "int", "low": 15, "high": 255, "log": True},
        "min_child_samples": {"type": "int", "low": 5, "high": 60},
        "feature_fraction": {"type": "float", "low": 0.5, "high": 1.0},
        "bagging_fraction": {"type": "float", "low": 0.5, "high": 1.0},
        "lambda_l2": {"type": "float", "low": 1e-8, "high": 10.0, "log": True},
    },
    "random_forest": {
        "n_estimators": {"type": "int", "low": 100, "high": 600, "step": 50},
        "max_depth": {"type": "int", "low": 3, "high": 30},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 20},
        "max_features": {"type": "categorical", "choices": ["sqrt", "log2", 0.5]},
    },
    "logistic_regression": {
        "C": {"type": "float", "low": 1e-3, "high": 100.0, "log": True},
    },
    "ridge": {
        "alpha": {"type": "float", "low": 1e-3, "high": 100.0, "log": True},
    },
    "tfidf_logreg": {
        "C": {"type": "float", "low": 1e-2, "high": 100.0, "log": True},
        "max_features": {"type": "int", "low": 5000, "high": 100000, "log": True},
        "ngram_max": {"type": "int", "low": 1, "high": 2},
        "min_df": {"type": "int", "low": 1, "high": 5},
    },
    "yolo": {
        "lr0": {"type": "float", "low": 1e-4, "high": 2e-2, "log": True},
        "weight_decay": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "mosaic": {"type": "float", "low": 0.5, "high": 1.0},
        "cos_lr": {"type": "categorical", "choices": [True, False]},
    },
    "resnet18": {
        "lr": {"type": "float", "low": 1e-4, "high": 3e-3, "log": True},
        "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": True},
        "freeze_backbone": {"type": "categorical", "choices": [True, False]},
    },
}


def search_space(cfg: dict) -> dict[str, dict[str, Any]]:
    space = dict(DEFAULT_SPACES[cfg["model"]["family"]])
    space.update(cfg.get("tuning", {}).get("search_space") or {})
    return space


def suggest_params(trial, space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec.get("type", "float")
        if kind == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "int":
            if spec.get("log"):
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=True)
            else:
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search space type '{kind}' for {name}")
    return params


def params_key(params: dict) -> str:
    return hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- tabular / text
class SklearnModel:
    """Wraps preprocessing + estimator; predict() returns class indices / values."""

    kind = "sklearn"

    def __init__(self, family: str, task_type: str, features: list[str], classes: list,
                 estimator: Any, categories: dict[str, list] | None = None):
        self.family, self.task_type = family, task_type
        self.features, self.classes = features, classes
        self.estimator, self.categories = estimator, categories or {}

    def _prep(self, df: pd.DataFrame):
        X = df[self.features]
        if self.family == "tfidf_logreg":
            return X.iloc[:, 0].fillna("").astype(str)
        if self.family == "lightgbm":
            X = X.copy()
            for col, cats in self.categories.items():
                X[col] = pd.Categorical(X[col].astype("object"), categories=cats)
        return X

    def predict(self, df: pd.DataFrame):
        X = self._prep(df)
        if self.task_type == "regression":
            return np.asarray(self.estimator.predict(X), dtype=float), None
        proba = self.estimator.predict_proba(X)
        return np.asarray(proba).argmax(axis=1), proba

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")
        (path / "meta.json").write_text(json.dumps({
            "kind": self.kind, "family": self.family, "task_type": self.task_type,
            "features": self.features, "classes": [str(c) for c in self.classes],
        }, indent=2), encoding="utf-8")


def _tabular_preprocessor(X: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", max_categories=50))]), cat),
    ])


def _fit_sklearn(splits: SplitData, cfg: dict, params: dict) -> SklearnModel:
    family = cfg["model"]["family"]
    task_type = splits.task_type
    regression = task_type == "regression"
    seed = int(cfg["project"]["seed"])
    params = {**(cfg["model"].get("params") or {}), **params}
    y_tr, y_va = splits.y(splits.train), splits.y(splits.val)
    Xtr = splits.X(splits.train)

    if family == "lightgbm":
        import lightgbm as lgb

        categories = {c: sorted(Xtr[c].dropna().astype("object").unique().tolist(), key=str)
                      for c in Xtr.columns if not pd.api.types.is_numeric_dtype(Xtr[c])}
        model = SklearnModel(family, task_type, splits.features, splits.classes, None, categories)
        lgb_params = {"n_estimators": 5000, "random_state": seed, "verbose": -1,
                      "bagging_freq": 1 if "bagging_fraction" in params else 0, **params}
        est = lgb.LGBMRegressor(**lgb_params) if regression else lgb.LGBMClassifier(**lgb_params)
        import warnings

        with warnings.catch_warnings():  # newer LightGBM renames eval_set; keep >=4.0 compatible
            warnings.simplefilter("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", message=".*eval_set.*")
            est.fit(model._prep(splits.train), y_tr,
                    eval_set=[(model._prep(splits.val), y_va)],
                    callbacks=[lgb.early_stopping(int(cfg["training"]["early_stopping_rounds"]), verbose=False)])
        model.estimator = est
        return model

    from sklearn.pipeline import Pipeline

    if family == "tfidf_logreg":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        est = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=int(params.get("max_features", 50000)),
                                      ngram_range=(1, int(params.get("ngram_max", 2))),
                                      min_df=int(params.get("min_df", 1)), sublinear_tf=True)),
            ("clf", LogisticRegression(C=float(params.get("C", 1.0)), max_iter=2000)),
        ])
    elif family == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        cls = RandomForestRegressor if regression else RandomForestClassifier
        est = Pipeline([("prep", _tabular_preprocessor(Xtr)),
                        ("model", cls(random_state=seed, n_jobs=-1, **params))])
    elif family == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        est = Pipeline([("prep", _tabular_preprocessor(Xtr)),
                        ("model", LogisticRegression(max_iter=2000, **params))])
    elif family == "ridge":
        from sklearn.linear_model import Ridge

        est = Pipeline([("prep", _tabular_preprocessor(Xtr)), ("model", Ridge(**params))])
    else:
        raise ValueError(f"Unsupported model family for tabular/text: {family}")

    model = SklearnModel(family, task_type, splits.features, splits.classes, est)
    est.fit(model._prep(splits.train), y_tr)
    return model


# ---------------------------------------------------------------- image (torch)
class TorchImageModel:
    kind = "torch"

    def __init__(self, classes: list, state_dict=None, image_size: int = 224):
        self.classes, self.state_dict, self.image_size = classes, state_dict, image_size

    @staticmethod
    def build(n_classes: int, pretrained: bool = True):
        import torch.nn as nn
        from torchvision import models

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            net = models.resnet18(weights=weights)
        except Exception:  # offline: no pretrained weights available
            net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, n_classes)
        return net

    def _loader(self, paths: list[str], labels=None, batch_size=64, train=False):
        import torch
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms as T

        norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        tf = (T.Compose([T.RandomResizedCrop(self.image_size), T.RandomHorizontalFlip(), T.ToTensor(), norm])
              if train else
              T.Compose([T.Resize(int(self.image_size * 1.14)), T.CenterCrop(self.image_size), T.ToTensor(), norm]))

        class _DS(Dataset):
            def __len__(self):
                return len(paths)

            def __getitem__(self, i):
                img = tf(Image.open(paths[i]).convert("RGB"))
                return img, (torch.tensor(labels[i]) if labels is not None else torch.tensor(-1))

        return DataLoader(_DS(), batch_size=batch_size, shuffle=train, num_workers=2)

    def predict(self, df: pd.DataFrame, batch_size: int = 64):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = self.build(len(self.classes), pretrained=False)
        net.load_state_dict(self.state_dict)
        net.to(device).eval()
        probs = []
        with torch.no_grad():
            for xb, _ in self._loader(df["path"].tolist(), batch_size=batch_size):
                probs.append(torch.softmax(net(xb.to(device)), dim=1).cpu().numpy())
        proba = np.concatenate(probs)
        return proba.argmax(axis=1), proba

    def save(self, path: Path) -> None:
        import torch

        path.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict, "classes": self.classes,
                    "image_size": self.image_size}, path / "model.pt")
        (path / "meta.json").write_text(json.dumps({
            "kind": self.kind, "family": "resnet18", "classes": [str(c) for c in self.classes],
        }, indent=2), encoding="utf-8")


def _fit_torch(splits: SplitData, cfg: dict, params: dict, ckpt_dir: Path) -> TorchImageModel:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError("Image tasks need torch: pip install -e '.[torch]' (Colab has it).") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_cfg, primary = cfg["training"], cfg["task"]["primary_metric"]
    model = TorchImageModel(splits.classes)
    net = model.build(len(splits.classes)).to(device)
    if params.get("freeze_backbone"):
        for name, p in net.named_parameters():
            p.requires_grad = name.startswith("fc.")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=float(params.get("lr", 1e-3)),
                            weight_decay=float(params.get("weight_decay", 1e-4)))
    loss_fn = torch.nn.CrossEntropyLoss()
    bs = int(tr_cfg["batch_size"])
    train_dl = model._loader(splits.train["path"].tolist(), splits.y(splits.train), bs, train=True)
    sign = 1 if cfg["task"]["direction"] == "maximize" else -1

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    start, best_score, bad = 0, -np.inf, 0
    if last.exists():  # resume an interrupted trial
        state = torch.load(last, map_location=device)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, best_score, bad = state["epoch"] + 1, state["best_score"], state["bad"]
        print(f"[train] resuming from epoch {start}")

    for epoch in range(start, int(tr_cfg["max_epochs"])):
        net.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(net(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        model.state_dict = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        pred, proba = model.predict(splits.val, bs)
        val = score(primary, splits.y(splits.val), pred, proba)
        improved = sign * val > best_score
        if improved:
            best_score, bad = sign * val, 0
            torch.save(model.state_dict, best)
        else:
            bad += 1
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "best_score": best_score, "bad": bad}, last)
        print(f"[train] epoch {epoch} {primary}={val:.4f}{' *' if improved else ''}")
        if bad >= int(tr_cfg["patience"]):
            print("[train] early stopping")
            break
    model.state_dict = torch.load(best, map_location="cpu") if best.exists() else model.state_dict
    return model


# ---------------------------------------------------------------- public API
def fit(splits: SplitData, cfg: dict, params: dict, ckpt_dir: Path | None = None):
    """Train one model on train, early-stop on val. Returns (model, val_score)."""
    if cfg["model"]["family"] == "resnet18":
        ckpt_dir = ckpt_dir or Path(cfg["paths"]["drive_root"]) / "checkpoints" / params_key(params)
        model = _fit_torch(splits, cfg, params, ckpt_dir)
    else:
        model = _fit_sklearn(splits, cfg, params)
    pred, proba = model.predict(splits.val)
    return model, score(cfg["task"]["primary_metric"], splits.y(splits.val), pred, proba)


def load_model(path: Path):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta["kind"] == "sklearn":
        return joblib.load(path / "model.joblib")
    if meta["kind"] == "yolo":
        from .detection import YoloModel

        return YoloModel(path / "best.pt", meta.get("classes", []))
    import torch

    state = torch.load(path / "model.pt", map_location="cpu")
    return TorchImageModel(state["classes"], state["state_dict"], state.get("image_size", 224))


def save_model(model, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save(tmp)
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def train_once(cfg: dict, data_dir: str) -> dict:
    """`zgpu train`: one baseline fit with fixed params (no tuning)."""
    from .data_loader import load_splits

    splits = load_splits(cfg, data_dir)
    model, val = fit(splits, cfg, {})
    out = Path(cfg["paths"]["drive_root"]) / "baseline"
    save_model(model, out / "model")
    info = {"val_score": val, "metric": cfg["task"]["primary_metric"], "kind": task_kind(cfg)}
    (out / "baseline.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
