"""Object detection (YOLO) template: fixed format converters + training on Colab.

Uses Ultralytics YOLO (`pip install ultralytics`, licensed AGPL-3.0: if you ship
a product or service built on it, check the license terms or Ultralytics' commercial
license). Agents never write converter code: they only set `data.format`.

Supported input formats (data.format):
  visdrone  VisDrone2019-DET-*/{images,annotations}  (txt: x,y,w,h,score,class,trunc,occl)
  coco      COCO json (instances_*.json) + image folders
  voc       Pascal VOC: Annotations/*.xml + JPEGImages/ (+ ImageSets/Main/{train,val,test}.txt)
  yolo      images/ + labels/ (YOLO txt), optional data.yaml with class names

LOCKED: `assign_splits` decides the hold-out test set. A split the dataset ships
(e.g. VisDrone test-dev) is used as is; otherwise a deterministic, seeded split by
image. Agents must not change it unless the user explicitly asks.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DET_FORMATS = {"visdrone", "coco", "voc", "yolo"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VISDRONE_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
                  "awning-tricycle", "bus", "motor"]
YOLO_TRAIN_KEYS = {"lr0", "lrf", "momentum", "weight_decay", "mosaic", "mixup", "degrees", "scale",
                   "fliplr", "hsv_h", "hsv_s", "hsv_v", "cos_lr", "warmup_epochs", "box", "cls", "dfl",
                   "optimizer", "close_mosaic", "translate", "copy_paste"}

Box = tuple  # (class_id, xc, yc, w, h) normalised to 0..1


@dataclass
class Item:
    image: Path
    boxes: list = field(default_factory=list)


def _split_of(name: str) -> str | None:
    low = name.lower()
    if "test" in low:
        return "test"
    if re.search(r"(^|[^a-z])val|valid", low):
        return "val"
    if "train" in low:
        return "train"
    return None


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def _norm(x: float, y: float, w: float, h: float, W: int, H: int) -> tuple | None:
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(W), x + w), min(float(H), y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


def _images_by_stem(root: Path) -> dict[str, Path]:
    return {p.stem: p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS}


# ------------------------------------------------------------------ format detection
def detect_format(root: Path) -> str | None:
    root = Path(root)
    if any(root.rglob("data.yaml")) or any(d.name == "labels" for d in root.rglob("*") if d.is_dir()):
        if any(d.name == "images" for d in root.rglob("*") if d.is_dir()):
            return "yolo"
    if any(d.is_dir() and d.name == "Annotations" for d in root.rglob("*")) and any(root.rglob("*.xml")):
        return "voc"
    for ann_dir in (d for d in root.rglob("annotations") if d.is_dir()):
        txt = next(ann_dir.glob("*.txt"), None)
        if txt and (ann_dir.parent / "images").is_dir():
            first = txt.read_text(errors="ignore").strip().splitlines()[:1]
            if first and len(first[0].rstrip(",").split(",")) >= 8:
                return "visdrone"
    for js in root.rglob("*.json"):
        with open(js, "rb") as fh:
            head = fh.read(65536)
        if b'"images"' in head or b'"annotations"' in head or js.name.startswith("instances"):
            return "coco"
    return None


# ------------------------------------------------------------------ converters
def read_visdrone(root: Path) -> tuple[dict[str | None, list[Item]], list[str]]:
    splits: dict[str | None, list[Item]] = {}
    for ann_dir in sorted(d for d in root.rglob("annotations") if d.is_dir()):
        img_dir = ann_dir.parent / "images"
        if not img_dir.is_dir():
            continue
        split = _split_of(ann_dir.parent.name)
        images = _images_by_stem(img_dir)
        for txt in sorted(ann_dir.glob("*.txt")):
            img = images.get(txt.stem)
            if img is None:
                continue
            W, H = _image_size(img)
            boxes = []
            for line in txt.read_text(errors="ignore").splitlines():
                parts = [p for p in line.strip().split(",") if p != ""]
                if len(parts) < 6:
                    continue
                x, y, w, h, score, cat = (int(float(v)) for v in parts[:6])
                if score == 0 or not 1 <= cat <= 10:  # ignored regions / "others"
                    continue
                nb = _norm(x, y, w, h, W, H)
                if nb:
                    boxes.append((cat - 1, *nb))
            splits.setdefault(split, []).append(Item(img, boxes))
    return splits, list(VISDRONE_NAMES)


def read_coco(root: Path) -> tuple[dict[str | None, list[Item]], list[str]]:
    images_all = {p.name: p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    jsons = [j for j in sorted(root.rglob("*.json"))]
    cat_ids: dict[int, str] = {}
    loaded = []
    for js in jsons:
        try:
            data = json.loads(js.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
            continue
        for c in data.get("categories", []):
            cat_ids[int(c["id"])] = str(c["name"])
        loaded.append((js, data))
    order = sorted(cat_ids)
    index = {cid: i for i, cid in enumerate(order)}
    splits: dict[str | None, list[Item]] = {}
    for js, data in loaded:
        split = _split_of(js.stem)
        anns: dict[int, list] = {}
        for a in data["annotations"]:
            if a.get("iscrowd"):
                continue
            anns.setdefault(int(a["image_id"]), []).append(a)
        for im in data["images"]:
            path = images_all.get(Path(im["file_name"]).name)
            if path is None:
                continue
            W, H = int(im.get("width") or 0), int(im.get("height") or 0)
            if not W or not H:
                W, H = _image_size(path)
            boxes = []
            for a in anns.get(int(im["id"]), []):
                nb = _norm(*a["bbox"], W, H)
                if nb and int(a["category_id"]) in index:
                    boxes.append((index[int(a["category_id"])], *nb))
            splits.setdefault(split, []).append(Item(path, boxes))
    return splits, [cat_ids[c] for c in order]


def read_voc(root: Path) -> tuple[dict[str | None, list[Item]], list[str]]:
    xmls = sorted(p for p in root.rglob("*.xml") if p.parent.name == "Annotations")
    images = _images_by_stem(root)
    parsed, names = [], set()
    for x in xmls:
        tree = ET.parse(x).getroot()
        objs = []
        for o in tree.findall("object"):
            name = (o.findtext("name") or "").strip()
            if not name or (o.findtext("difficult") or "0").strip() == "1":
                continue
            bb = o.find("bndbox")
            x0, y0, x1, y1 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            objs.append((name, x0, y0, x1 - x0, y1 - y0))
            names.add(name)
        size = tree.find("size")
        W = int(float(size.findtext("width"))) if size is not None else 0
        H = int(float(size.findtext("height"))) if size is not None else 0
        parsed.append((x, objs, W, H))
    classes = sorted(names)
    idx = {n: i for i, n in enumerate(classes)}
    sets: dict[str, str] = {}
    for f in root.rglob("ImageSets/Main/*.txt"):
        sp = _split_of(f.stem)
        if sp and "_" not in f.stem:
            for line in f.read_text().split():
                sets[line.strip()] = sp
    splits: dict[str | None, list[Item]] = {}
    for x, objs, W, H in parsed:
        img = images.get(x.stem)
        if img is None:
            continue
        if not W or not H:
            W, H = _image_size(img)
        boxes = [(idx[n], *nb) for n, *b in objs if (nb := _norm(*b, W, H))]
        splits.setdefault(sets.get(x.stem), []).append(Item(img, boxes))
    return splits, classes


def read_yolo(root: Path) -> tuple[dict[str | None, list[Item]], list[str]]:
    import yaml

    names: list[str] = []
    for y in root.rglob("data.yaml"):
        data = yaml.safe_load(y.read_text()) or {}
        n = data.get("names")
        names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n or [])
        break
    splits: dict[str | None, list[Item]] = {}
    max_cls = -1
    for img in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        parts = list(img.parts)
        if "images" not in parts:
            continue
        i = len(parts) - 1 - parts[::-1].index("images")
        label = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        boxes = []
        if label.exists():
            for line in label.read_text().splitlines():
                v = line.split()
                if len(v) == 5:
                    boxes.append((int(v[0]), *map(float, v[1:])))
                    max_cls = max(max_cls, int(v[0]))
        split = _split_of(parts[i + 1]) if i + 1 < len(parts) - 1 else None
        splits.setdefault(split, []).append(Item(img, boxes))
    if len(names) <= max_cls:
        names += [f"class_{k}" for k in range(len(names), max_cls + 1)]
    return splits, names


READERS = {"visdrone": read_visdrone, "coco": read_coco, "voc": read_voc, "yolo": read_yolo}


# ------------------------------------------------------------------ LOCKED split
def assign_splits(found: dict[str | None, list[Item]], cfg: dict) -> dict[str, list[Item]]:
    """LOCKED: shipped splits first; carve what is missing deterministically by image name."""
    seed = int(cfg["project"]["seed"])
    test_size, val_size = float(cfg["split"]["test_size"]), float(cfg["split"]["val_size"])

    def dedup(items: list[Item]) -> list[Item]:
        seen, out = set(), []
        for it in sorted(items, key=lambda i: i.image.name):
            if it.image.name not in seen:
                seen.add(it.image.name)
                out.append(it)
        return out

    pool = dedup([it for k, v in found.items() if k not in {"train", "val", "test"} for it in v])
    out = {k: dedup(found.get(k, [])) for k in ("train", "val", "test")}
    if pool:
        out["train"] = dedup(out["train"] + pool)
    if not out["train"]:  # only val/test shipped: train on one of them and carve the rest
        for k in ("val", "test"):
            if out[k]:
                out["train"], out[k] = out[k], []
                break

    def carve(items: list[Item], frac: float) -> tuple[list[Item], list[Item]]:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(items))
        k = max(1, int(round(frac * len(items))))
        picked = {int(i) for i in order[:k]}
        return [it for j, it in enumerate(items) if j not in picked], \
               [it for j, it in enumerate(items) if j in picked]

    if not out["test"]:
        out["train"], out["test"] = carve(out["train"], test_size)
    if not out["val"]:
        out["train"], out["val"] = carve(out["train"], val_size / max(1e-9, 1.0 - test_size))
    return out


@dataclass
class PreparedDetection:
    data_yaml: Path
    names: list[str]
    counts: dict[str, int]
    fingerprint: str


def prepare_detection(cfg: dict, data_dir: str | Path, out_dir: str | Path | None = None) -> PreparedDetection:
    """Convert the dataset to YOLO layout (symlinked images + txt labels) and write data.yaml."""
    import yaml

    data_dir = Path(data_dir)
    fmt = cfg["data"].get("format") or detect_format(data_dir)
    if fmt not in DET_FORMATS:
        raise ValueError(f"Unknown detection format '{fmt}'. Set data.format to one of {sorted(DET_FORMATS)}.")
    out = Path(out_dir or Path(cfg["paths"]["local_work"]) / "yolo_data")
    found, names = READERS[fmt](data_dir)
    if not any(found.values()):
        raise FileNotFoundError(f"No labelled images found for format '{fmt}' under {data_dir}")
    splits = assign_splits(found, cfg)

    if out.exists():
        shutil.rmtree(out)
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for it in items:
            dst = out / "images" / split / it.image.name
            try:
                os.symlink(it.image.resolve(), dst)
            except OSError:
                shutil.copy2(it.image, dst)
            lines = [f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in it.boxes]
            (out / "labels" / split / f"{it.image.stem}.txt").write_text("\n".join(lines))
    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: n for i, n in enumerate(names)},
    }, sort_keys=False, allow_unicode=True))

    h = hashlib.sha256()
    h.update(fmt.encode())
    h.update(json.dumps(cfg["split"], sort_keys=True).encode())
    h.update(str(cfg["project"]["seed"]).encode())
    for it in splits["test"]:
        h.update(it.image.name.encode())
        h.update(repr(it.boxes).encode())
    counts = {k: len(v) for k, v in splits.items()}
    print(f"[detection] format={fmt} classes={len(names)} images={counts}", flush=True)
    return PreparedDetection(data_yaml, names, counts, h.hexdigest()[:16])


# ------------------------------------------------------------------ training (Ultralytics)
class YoloModel:
    kind = "yolo"

    def __init__(self, weights: Path, names: list[str]):
        self.weights, self.names = Path(weights), names

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.weights, path / "best.pt")
        (path / "meta.json").write_text(json.dumps({"kind": "yolo", "family": "yolo",
                                                    "classes": self.names}, indent=2), encoding="utf-8")


def _yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - needs the extra
        raise RuntimeError("Detection needs Ultralytics: pip install -e '.[detection]' "
                           "(installed automatically on Colab).") from exc
    return YOLO


def _train_args(cfg: dict, params: dict) -> dict:
    tr = cfg["training"]
    fixed = dict(cfg["model"].get("params") or {})
    fixed.pop("weights", None)
    args = {
        "epochs": int(tr.get("max_epochs", 20)), "imgsz": int(tr.get("imgsz", 640)),
        "batch": int(tr.get("batch_size", 16)), "patience": int(tr.get("patience", 10)),
        "seed": int(cfg["project"]["seed"]), "deterministic": True, "workers": int(tr.get("workers", 2)),
        "fraction": float(tr.get("fraction", 1.0)), "plots": False, "verbose": False,
    }
    args.update({k: v for k, v in {**fixed, **params}.items() if k in YOLO_TRAIN_KEYS or k in args})
    return args


def detection_trial(cfg: dict, params: dict, prep: PreparedDetection, trial_key: str):
    """Train (or resume) one trial; weights live on Drive. Returns (YoloModel, val mAP50-95)."""
    YOLO = _yolo()
    runs = Path(cfg["paths"]["drive_root"]) / "yolo_trials"
    tdir = runs / trial_key
    last, best, done = tdir / "weights" / "last.pt", tdir / "weights" / "best.pt", tdir / "done.json"
    if done.exists():
        info = json.loads(done.read_text())
        return YoloModel(best, prep.names), float(info["map50_95"])
    if last.exists():
        print(f"[detection] resuming trial {trial_key} from {last}", flush=True)
        YOLO(str(last)).train(resume=True)
    else:
        weights = (cfg["model"].get("params") or {}).get("weights", "yolo11n.pt")
        YOLO(weights).train(data=str(prep.data_yaml), project=str(runs), name=trial_key, exist_ok=True,
                            **_train_args(cfg, params))
    weights = best if best.exists() else last
    m = YOLO(str(weights)).val(data=str(prep.data_yaml), split="val", imgsz=int(cfg["training"].get("imgsz", 640)),
                               batch=int(cfg["training"].get("batch_size", 16)), plots=False, verbose=False,
                               project=str(runs), name=f"{trial_key}_val", exist_ok=True)
    score = float(m.box.map)
    done.write_text(json.dumps({"map50_95": score, "map50": float(m.box.map50), "params": params}))
    return YoloModel(weights, prep.names), score


def evaluate_detection(cfg: dict, weights: Path, prep: PreparedDetection) -> dict[str, float]:
    """LOCKED final evaluation on the hold-out test split."""
    YOLO = _yolo()
    m = YOLO(str(weights)).val(data=str(prep.data_yaml), split="test",
                               imgsz=int(cfg["training"].get("imgsz", 640)),
                               batch=int(cfg["training"].get("batch_size", 16)), plots=False, verbose=False,
                               project=str(Path(cfg["paths"]["local_work"]) / "yolo_eval"), name="test",
                               exist_ok=True)
    return {"map50_95": float(m.box.map), "map50": float(m.box.map50),
            "precision": float(m.box.mp), "recall": float(m.box.mr)}
