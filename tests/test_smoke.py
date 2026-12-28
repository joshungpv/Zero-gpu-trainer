"""Smoke tests: fake data, CPU only, a few seconds. No Google credentials, no GPU.

Run with `pytest -q tests/test_smoke.py`, `python tests/test_smoke.py`, or `zgpu check`.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ["ZGPU_IN_SMOKE"] = "1"
# The local backend runs `python` from PATH: make it this interpreter even when the venv is not activated.
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
# Keep spec.md / logs written by tests out of the repo (read at import time by src.config).
os.environ["ZGPU_STATE_DIR"] = tempfile.mkdtemp(prefix="zgpu_smoke_state_")

from src import agent_runner, colab_client, planner, profiler  # noqa: E402
from src.config import deep_merge, load_config, validate_config  # noqa: E402
from src.data_loader import load_splits  # noqa: E402
from src.evaluate import run_final_evaluation  # noqa: E402
from src.templates import apply_template, list_templates  # noqa: E402
from src.tune import run_tuning  # noqa: E402


# ------------------------------------------------------------------ fake data
def make_tabular(path: Path, n: int = 300, regression: bool = False, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customer_id": np.arange(n),
        "age": rng.integers(18, 70, n),
        "income": rng.normal(50, 15, n).round(2),
        "city": rng.choice(["HN", "HCM", "DN"], n),
        "tenure": rng.integers(0, 120, n),
    })
    df.loc[rng.choice(n, 15, replace=False), "income"] = np.nan
    if regression:
        df["price"] = (df["age"] * 1.5 + df["tenure"] * 0.3 + rng.normal(0, 3, n)).round(3) + 0.123
    else:
        df["churn"] = ((df["tenure"] < 30) ^ (rng.random(n) < 0.1)).astype(int)
    path.mkdir(parents=True, exist_ok=True)
    f = path / "train.csv"
    df.to_csv(f, index=False)
    return f


def make_text(path: Path, n: int = 240) -> Path:
    rng = np.random.default_rng(1)
    pos = ["sản phẩm rất tốt, giao hàng nhanh, tôi rất hài lòng với chất lượng này",
           "great quality, fast shipping, would definitely buy again from this shop"]
    neg = ["hàng lỗi, giao chậm, đóng gói tệ, không bao giờ mua lại cửa hàng này nữa",
           "broken on arrival, slow delivery, terrible packaging, never buying again"]
    rows = [{"review": rng.choice(pos if i % 2 else neg) + f" #{i}", "sentiment": "pos" if i % 2 else "neg"}
            for i in range(n)]
    path.mkdir(parents=True, exist_ok=True)
    f = path / "reviews.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    return f


def tmp_cfg(tmp: Path, **override) -> dict:
    cfg = load_config()
    cfg = deep_merge(cfg, {
        "paths": {"drive_root": str(tmp / "drive_root"), "local_data": str(tmp / "data"),
                  "local_work": str(tmp / "work"), "remote_code": str(tmp / "remote_code")},
        "colab": {"backend": "local", "gpu": None},
        "tuning": {"n_trials": 3, "timeout_minutes": 5},
        "training": {"early_stopping_rounds": 10},
        "agent": {"default": "none"},
    })
    return deep_merge(cfg, override)


# ------------------------------------------------------------------ config + templates
def test_default_config_is_valid():
    cfg = load_config()
    assert validate_config(cfg) == [], validate_config(cfg)
    assert cfg["agent"]["default"] == "agy" and cfg["agent"]["fallback"] == "claude"


def test_templates_validate():
    assert {"tabular", "text", "image"} <= set(list_templates())
    base = load_config()
    for name, extra in {"tabular": {}, "text": {"task": {"target": "label", "text_column": "text"}},
                        "image": {}}.items():
        cfg = deep_merge(apply_template(base, name), extra)
        assert validate_config(cfg) == [], (name, validate_config(cfg))


def test_invalid_config_is_reported():
    cfg = deep_merge(load_config(), {"task": {"primary_metric": "rmse"}, "split": {"test_size": 1.5}})
    errors = validate_config(cfg)
    assert any("test_size" in e for e in errors) and any("rmse" in e for e in errors)


# ------------------------------------------------------------------ profiler + planner
def test_profiler_tabular_and_conventions():
    with tempfile.TemporaryDirectory() as d:
        make_tabular(Path(d))
        prof = profiler.profile_local(d, "dự đoán churn của khách hàng")
        assert prof["modality"] == "tabular"
        assert prof["suggested_target"] == "churn"
        assert prof["suggested_task_type"] == "classification"
        assert "customer_id" in prof["suggested_drop_columns"]
        assert planner.check_conventions(prof) == []


def test_profiler_regression_text_image():
    with tempfile.TemporaryDirectory() as d:
        make_tabular(Path(d) / "reg", regression=True)
        assert profiler.profile_local(Path(d) / "reg", "predict price")["suggested_task_type"] == "regression"
        make_text(Path(d) / "txt")
        prof = profiler.profile_local(Path(d) / "txt", "phân loại cảm xúc sentiment")
        assert prof["modality"] == "text" and prof["suggested_text_column"] == "review"
        img = Path(d) / "img"
        for cls in ("cat", "dog"):
            (img / cls).mkdir(parents=True)
            for i in range(6):
                (img / cls / f"{i}.jpg").write_bytes(b"\xff\xd8fake")
        prof = profiler.profile_local(img)
        assert prof["modality"] == "image" and prof["image_classes"] == {"cat": 6, "dog": 6}
        cfg = planner.heuristic_config("phân loại ảnh", prof, "MyDrive/pets/img")
        assert cfg["model"]["family"] == "resnet18" and validate_config(cfg) == []


def test_planner_heuristic_and_budget():
    with tempfile.TemporaryDirectory() as d:
        make_tabular(Path(d))
        prof = profiler.profile_local(d, "churn")
        cfg, spec, used = planner.make_plan("dự đoán churn, 12 trials, tối đa 1.5 giờ", prof,
                                            "MyDrive/data/churn", ["none"], 10, echo=lambda *_: None)
        assert used == "heuristic" and validate_config(cfg) == []
        assert cfg["tuning"]["n_trials"] == 12 and cfg["colab"]["max_runtime_hours"] == 1.5
        assert cfg["paths"]["drive_root"].endswith("/zgpu/churn")
        assert "Ngân sách" in spec and "LOCKED" in spec


# ------------------------------------------------------------------ split (LOCKED)
def test_split_is_deterministic_and_disjoint():
    with tempfile.TemporaryDirectory() as d:
        make_tabular(Path(d) / "data")
        cfg = tmp_cfg(Path(d), task={"target": "churn"})
        a, b = load_splits(cfg, Path(d) / "data"), load_splits(cfg, Path(d) / "data")
        assert a.fingerprint == b.fingerprint
        ids = [set(p["customer_id"]) for p in (a.train, a.val, a.test)]
        assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        assert len(a.test) == 60


# ------------------------------------------------------------------ tune + resume + eval
def test_tune_resume_and_evaluate_classification():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_tabular(tmp / "data", n=1000)
        cfg = tmp_cfg(tmp, task={"target": "churn", "primary_metric": "roc_auc"},
                      data={"drop_columns": ["customer_id"]})
        s1 = run_tuning(cfg)
        assert s1["n_trials"] == 3 and (tmp / "drive_root" / "optuna").exists()
        s2 = run_tuning(cfg, n_trials=4)  # resume: only 1 more trial
        assert s2["n_trials"] == 4
        res = run_final_evaluation(cfg, run_id="smoke")
        assert 0.5 < res["test_metrics"]["roc_auc"] <= 1.0
        assert (tmp / "drive_root" / "runs" / "smoke" / "metrics.json").exists()
        assert (tmp / "drive_root" / "logs" / "experiment_history.csv").exists()


def test_tune_text_and_regression():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_text(tmp / "data")
        cfg = tmp_cfg(tmp, model={"template": "text", "family": "tfidf_logreg"},
                      task={"type": "text_classification", "modality": "text", "target": "sentiment",
                            "text_column": "review"},
                      tuning={"n_trials": 2})
        run_tuning(cfg)
        assert run_final_evaluation(cfg, run_id="txt")["test_metrics"]["f1_macro"] > 0.9

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_tabular(tmp / "data", regression=True)
        cfg = tmp_cfg(tmp, task={"type": "regression", "target": "price", "primary_metric": "rmse",
                                 "direction": "minimize"},
                      split={"stratify": False}, tuning={"n_trials": 2, "target_score": 1e9})
        s = run_tuning(cfg)
        assert s["n_trials"] == 1  # target_score reached after the first trial -> early stop
        assert run_final_evaluation(cfg, run_id="reg")["test_metrics"]["r2"] > 0.5


def test_eval_refuses_changed_split():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_tabular(tmp / "data")
        cfg = tmp_cfg(tmp, task={"target": "churn"}, tuning={"n_trials": 1})
        run_tuning(cfg)
        changed = deep_merge(cfg, {"project": {"seed": 7}})
        try:
            run_final_evaluation(changed, run_id="x")
        except RuntimeError as exc:
            assert "fingerprint" in str(exc)
        else:
            raise AssertionError("evaluation should refuse a changed split")


# ------------------------------------------------------------------ agents
def _fake_agent(tmp: Path, name: str, stdout: str) -> str:
    script = tmp / name
    script.write_text(f"#!/bin/sh\ncat <<'EOF'\n{stdout}\nEOF\n")
    script.chmod(0o755)
    return str(script)


def test_agent_runner_plan_and_fallback():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        plan = {"config": {"tuning": {"n_trials": 7}, "split": {"test_size": 0.5}},
                "spec_markdown": "Giả thuyết: LightGBM đủ tốt."}
        os.environ["ZGPU_AGY_BIN"] = _fake_agent(tmp, "agy", "")  # agy prints nothing -> failure
        os.environ["ZGPU_CLAUDE_BIN"] = _fake_agent(
            tmp, "claude", json.dumps({"type": "result", "is_error": False,
                                       "result": "```json\n" + json.dumps(plan) + "\n```"}))
        cmd = agent_runner.build_command("claude", "hi", 60)
        assert cmd[1:8] == ["-p", "hi", "--output-format", "json", "--permission-mode", "plan", "--tools"]
        assert "--json-schema" in cmd
        assert agent_runner.build_command("agy", "hi", 60)[-2:] == ["--print-timeout", "60s"]

        make_tabular(tmp / "data")
        prof = profiler.profile_local(tmp / "data", "churn")
        cfg, spec, used = planner.make_plan("churn", prof, "MyDrive/churn", ["agy", "claude"], 30,
                                            echo=lambda *_: None)
        assert used == "claude"
        assert cfg["tuning"]["n_trials"] == 7
        assert cfg["split"]["test_size"] == 0.2  # LOCKED section ignored
        assert "LightGBM đủ tốt" in spec and "split" in spec
        os.environ.pop("ZGPU_AGY_BIN"), os.environ.pop("ZGPU_CLAUDE_BIN")


# ------------------------------------------------------------------ auth + colab client
def test_auth_files_are_private():
    from src import auth

    with tempfile.TemporaryDirectory() as d:
        os.environ["ZGPU_HOME"] = str(Path(d) / ".zgpu")
        try:
            auth.setup_drive_local(d, echo=lambda *_: None)
            st = Path(d) / ".zgpu" / "auth.json"
            assert stat.S_IMODE(st.stat().st_mode) == 0o600
            assert stat.S_IMODE((Path(d) / ".zgpu").stat().st_mode) == 0o700
            report = auth.check()
            assert report["drive"]["ok"] and report["insecure_files"] == []
            assert "[REDACTED]" in auth._redact('{"refresh_token": "1//abc"} ya29.secret')
        finally:
            os.environ.pop("ZGPU_HOME")


FAKE_COLAB = """#!/bin/sh
# Fake `colab` CLI: like google-colab-cli, it prints a link and waits for a pasted code.
TOKEN="$HOME/.config/colab-cli/token.json"
if [ -f "$TOKEN" ]; then echo "No active sessions."; exit 0; fi
echo "To authorize colab-cli, visit this URL in any browser: https://accounts.example/auth?x=1" >&2
printf "Enter the authorization code: " >&2
if read code && [ -n "$code" ]; then mkdir -p "$(dirname "$TOKEN")"; echo '{}' > "$TOKEN"; exit 0; fi
echo "EOFError" >&2; exit 1
"""


def _fake_colab_env(tmp: Path) -> dict:
    fake = tmp / "colab"
    fake.write_text(FAKE_COLAB)
    fake.chmod(0o755)
    return {**os.environ, "HOME": str(tmp), "ZGPU_HOME": str(tmp / ".zgpu"), "ZGPU_COLAB_BIN": str(fake),
            "ZGPU_IN_SMOKE": "1"}


def test_auth_shows_the_colab_login_link_and_reads_the_code():
    """Regression: the login link and code prompt must reach the terminal (it used to be captured)."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _fake_colab_env(tmp)
        r = subprocess.run([sys.executable, "-m", "src.cli", "auth", "--drive-backend", "colab"],
                           cwd=REPO, env=env, input="CODE123\n", text=True, capture_output=True, timeout=60)
        out = r.stdout + r.stderr
        assert "https://accounts.example/auth" in out and "Enter the authorization code" in out, out
        assert r.returncode == 0 and "Colab CLI: logged in." in out, out
        # second run: already logged in, no prompt
        r = subprocess.run([sys.executable, "-m", "src.cli", "auth", "--drive-backend", "colab"],
                           cwd=REPO, env=env, input="", text=True, capture_output=True, timeout=60)
        assert "already logged in" in r.stdout and "Enter the authorization code" not in r.stdout + r.stderr


def test_colab_calls_fail_fast_without_login():
    """Captured colab calls must not hang waiting for a hidden authorization code."""
    import time

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _fake_colab_env(tmp)
        code = ("from src.colab_client import ColabCliClient as C\n"
                "c = C('s', binary=__import__('os').environ['ZGPU_COLAB_BIN'])\n"
                "print('exists', c.exists())\n"
                "print('rc', c.run_shell('true'))\n")
        start = time.time()
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, text=True,
                           capture_output=True, timeout=60)
        assert time.time() - start < 30
        assert "exists False" in r.stdout and "rc 1" in r.stdout, r.stdout + r.stderr


def test_colab_client_helpers():
    assert colab_client.parse_drive_ref("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUv") == \
        ("id", "1AbCdEfGhIjKlMnOpQrStUv")
    assert colab_client.parse_drive_ref("MyDrive/datasets/churn") == ("path", "MyDrive/datasets/churn")
    assert colab_client.drive_mount_path("datasets/x") == "/content/drive/MyDrive/datasets/x"
    assert colab_client.drive_mount_path("MyDrive/x") == "/content/drive/MyDrive/x"
    job = colab_client.build_job_script(load_config(), "r1")
    assert "zgpu.cli tune" in job and "zgpu.cli eval" in job and "zgpu.sync_drive to_local" in job
    assert "PYTHONPATH=" in job and "ZGPU_WORKSPACE=" in job
    with tempfile.TemporaryDirectory() as d:
        bundle = colab_client.make_code_bundle(Path(d) / "b.tar.gz")
        names = tarfile.open(bundle).getnames()
        assert "zgpu/cli.py" in names and "zgpu/resources/templates/tabular.yaml" in names
        assert not any("__pycache__" in n or "token.json" in n for n in names)


# ------------------------------------------------------------------ object detection (YOLO)
FAKE_ULTRALYTICS = """
from pathlib import Path
from types import SimpleNamespace


class YOLO:
    calls = []

    def __init__(self, weights):
        self.weights = str(weights)

    def train(self, data=None, project=None, name=None, resume=False, **kw):
        d = Path(self.weights).parent.parent if resume else Path(project) / name
        (d / "weights").mkdir(parents=True, exist_ok=True)
        for f in ("last.pt", "best.pt"):
            (d / "weights" / f).write_text("fake weights")
        YOLO.calls.append(("train", resume, kw.get("lr0"), kw.get("epochs")))

    def val(self, data=None, split="val", **kw):
        assert Path(data).exists(), data
        labels = Path(data).parent / "labels" / split
        assert any(labels.glob("*.txt")), f"no labels for split {split}"
        return SimpleNamespace(box=SimpleNamespace(map=0.31, map50=0.52, mp=0.6, mr=0.45))
"""


def _fake_ultralytics(tmp: Path) -> Path:
    pkg = tmp / "fakepkgs" / "ultralytics"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(FAKE_ULTRALYTICS)
    return pkg.parent


def make_visdrone(root: Path, splits=("train", "val", "test-dev"), n: int = 6) -> Path:
    from PIL import Image

    for sp in splits:
        d = root / f"VisDrone2019-DET-{sp}"
        (d / "images").mkdir(parents=True)
        (d / "annotations").mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (200, 100), (i * 20, 80, 80)).save(d / "images" / f"{sp}_{i:04d}.jpg")
            (d / "annotations" / f"{sp}_{i:04d}.txt").write_text(
                "10,20,40,30,1,4,0,0\n"      # car -> class 3
                "0,0,5,5,0,0,0,0\n"          # ignored region (score 0)
                "150,60,80,60,1,1,0,1\n"     # pedestrian -> class 0, clipped at the border
                "5,5,10,10,1,11,0,0\n")      # "others" -> dropped
    return root


def test_detection_converters_visdrone_coco_voc_yolo():
    from PIL import Image

    from src.detection import detect_format, prepare_detection

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cfg = tmp_cfg(tmp, data={"format": None})
        # VisDrone with shipped train/val/test-dev
        vd = make_visdrone(tmp / "vd")
        assert detect_format(vd) == "visdrone"
        prep = prepare_detection(cfg, vd, tmp / "out_vd")
        assert prep.counts == {"train": 6, "val": 6, "test": 6} and prep.names[3] == "car"
        lab = (tmp / "out_vd" / "labels" / "test" / "test-dev_0000.txt").read_text().splitlines()
        assert lab[0].startswith("3 0.150000 0.350000 0.200000 0.300000") and len(lab) == 2
        assert lab[1].split()[0] == "0" and float(lab[1].split()[3]) == 0.25  # clipped to the image
        again = prepare_detection(cfg, vd, tmp / "out_vd2")
        assert again.fingerprint == prep.fingerprint

        # COCO, one json (no shipped splits) -> seeded train/val/test
        co = tmp / "coco"
        (co / "images").mkdir(parents=True)
        (co / "annotations").mkdir()
        images, anns = [], []
        for i in range(20):
            Image.new("RGB", (100, 100)).save(co / "images" / f"{i}.jpg")
            images.append({"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100})
            anns.append({"id": i, "image_id": i, "category_id": 7 if i % 2 else 3, "bbox": [10, 10, 20, 40]})
        (co / "annotations" / "instances_all.json").write_text(json.dumps(
            {"images": images, "annotations": anns, "categories": [{"id": 3, "name": "car"}, {"id": 7, "name": "dog"}]}))
        assert detect_format(co) == "coco"
        prep = prepare_detection(cfg, co, tmp / "out_coco")
        assert sum(prep.counts.values()) == 20 and prep.counts["test"] == 4 and prep.names == ["car", "dog"]

        # Pascal VOC with ImageSets
        voc = tmp / "voc"
        for sub in ("Annotations", "JPEGImages", "ImageSets/Main"):
            (voc / sub).mkdir(parents=True)
        for i in range(10):
            Image.new("RGB", (50, 50)).save(voc / "JPEGImages" / f"im{i}.jpg")
            (voc / "Annotations" / f"im{i}.xml").write_text(
                f"<annotation><size><width>50</width><height>50</height></size><object><name>"
                f"{'cat' if i % 2 else 'bird'}</name><difficult>0</difficult><bndbox><xmin>5</xmin><ymin>5</ymin>"
                f"<xmax>25</xmax><ymax>45</ymax></bndbox></object></annotation>")
        (voc / "ImageSets/Main/train.txt").write_text("\n".join(f"im{i}" for i in range(6)))
        (voc / "ImageSets/Main/val.txt").write_text("im6\nim7")
        (voc / "ImageSets/Main/test.txt").write_text("im8\nim9")
        assert detect_format(voc) == "voc"
        prep = prepare_detection(cfg, voc, tmp / "out_voc")
        assert prep.counts == {"train": 6, "val": 2, "test": 2} and prep.names == ["bird", "cat"]

        # YOLO folders
        yo = tmp / "yolo"
        for sp in ("train", "val"):
            (yo / "images" / sp).mkdir(parents=True)
            (yo / "labels" / sp).mkdir(parents=True)
            for i in range(5):
                Image.new("RGB", (32, 32)).save(yo / "images" / sp / f"{sp}{i}.png")
                (yo / "labels" / sp / f"{sp}{i}.txt").write_text("1 0.5 0.5 0.2 0.2")
        assert detect_format(yo) == "yolo"
        prep = prepare_detection(cfg, yo, tmp / "out_yolo")
        assert prep.counts["test"] >= 1 and prep.counts["val"] == 5 and len(prep.names) == 2


def test_profiler_and_planner_detect_visdrone():
    with tempfile.TemporaryDirectory() as d:
        vd = make_visdrone(Path(d) / "visdrone")
        prof = profiler.profile_local(vd, "huấn luyện YOLO trên ảnh drone")
        assert prof["modality"] == "detection" and prof["detection_format"] == "visdrone"
        assert set(prof["detection_splits"]) == {"train", "val", "test"}
        cfg, spec, _ = planner.make_plan("YOLO drone, yolo11s, 50 epochs", prof, "MyDrive/zgpu/visdrone",
                                         ["none"], 10, echo=lambda *_: None)
        assert validate_config(cfg) == [], validate_config(cfg)
        assert cfg["model"]["family"] == "yolo" and cfg["data"]["format"] == "visdrone"
        assert cfg["model"]["params"]["weights"] == "yolo11s.pt" and cfg["training"]["max_epochs"] == 50
        assert cfg["task"]["primary_metric"] == "map50_95" and "AGPL" in spec


def test_detection_tune_resume_and_eval_with_fake_yolo():
    import importlib

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sys.path.insert(0, str(_fake_ultralytics(tmp)))
        sys.modules.pop("ultralytics", None)
        try:
            make_visdrone(tmp / "data")
            cfg = tmp_cfg(tmp, model={"template": "detection", "family": "yolo", "params": {"weights": "yolo11n.pt"}},
                          task={"type": "object_detection", "modality": "detection", "target": None,
                                "primary_metric": "map50_95", "direction": "maximize"},
                          data={"format": "visdrone"}, tuning={"n_trials": 2})
            assert validate_config(cfg) == []
            s1 = run_tuning(cfg)
            assert s1["n_trials"] == 2 and s1["best_value"] == 0.31
            trials = sorted((tmp / "drive_root" / "yolo_trials").glob("t_*/done.json"))
            assert len(trials) == 2
            yolo = importlib.import_module("ultralytics").YOLO
            n_train = sum(1 for c in yolo.calls if c[0] == "train")
            run_tuning(cfg, n_trials=3)
            assert sum(1 for c in yolo.calls if c[0] == "train") == n_train + 1
            res = run_final_evaluation(cfg, run_id="det", local_history=False)
            assert res["test_metrics"]["map50_95"] == 0.31 and res["n_test"] == 6
            assert (tmp / "drive_root" / "best" / "model" / "best.pt").exists()
        finally:
            sys.path.pop(0)
            sys.modules.pop("ultralytics", None)


def test_end_to_end_detection_run_on_local_backend():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fake = _fake_ultralytics(tmp)
        make_visdrone(tmp / "visdrone")
        cfg = tmp_cfg(tmp, drive={"backend": "local"})
        conf = tmp / "experiment.yaml"
        from src.config import save_config

        save_config(cfg, conf)
        env = {**os.environ, "ZGPU_STATE_DIR": str(tmp / "state"), "ZGPU_SKIP_PIP": "1",
               "ZGPU_HOME": str(tmp / ".zgpu"), "ZGPU_IN_SMOKE": "1", "PYTHONPATH": str(fake)}
        r = subprocess.run([sys.executable, "-m", "src.cli", "run", "--prompt",
                            "Huấn luyện YOLO phát hiện vật thể trên ảnh drone VisDrone, 2 trials",
                            "--drive", str(tmp / "visdrone"), "--agent", "none", "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=600)
        out = r.stdout + r.stderr
        assert r.returncode == 0, out[-3000:]
        assert "map50_95" in out and "best_model (on Drive)" in out and "stopping runtime" in out
        saved = load_config(conf)
        assert saved["data"]["format"] == "visdrone" and saved["model"]["family"] == "yolo"


FAKE_COLAB_ALLOC = """#!/bin/sh
# Fake `colab` for runtime allocation: refuses the GPUs listed in $REFUSE.
for a in "$@"; do last="$a"; done
case " $* " in
  *" status "*) exit 1 ;;
  *" new "*)
    for g in $REFUSE; do
      case " $* " in *" --gpu $g "*)
        echo "[colab] Allocation refused (precondition failed). This can mean too many active sessions." >&2
        exit 1 ;;
      esac
    done
    echo "[colab] Session created."; exit 0 ;;
esac
exit 0
"""


def test_allocation_refused_retries_then_falls_back():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fake = tmp / "colab"
        fake.write_text(FAKE_COLAB_ALLOC)
        fake.chmod(0o755)
        os.environ["REFUSE"] = "T4"
        try:
            c = colab_client.ColabCliClient("s", "T4", binary=str(fake))
            c.alloc_retries, c.alloc_retry_seconds = 1, 0.01
            try:
                c.ensure_session()
            except colab_client.ColabError as exc:
                assert "--gpu L4" in str(exc) and "colab sessions" in str(exc)
            else:
                raise AssertionError("T4 should be refused")
            c.gpu_fallbacks = ["L4"]
            c.ensure_session()
            assert c.gpu == "L4"
        finally:
            os.environ.pop("REFUSE")


def test_plan_stops_on_unknown_data_and_rejects_wrong_agent_modality():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / "docs").mkdir()
        (tmp / "docs" / "a.pdf").write_bytes(b"%PDF")
        prof = profiler.profile_local(tmp / "docs")
        try:
            planner.make_plan("x", prof, "MyDrive/docs", ["none"], 10, echo=lambda *_: None)
        except planner.PlanError as exc:
            assert "DATA_CONVENTIONS" in str(exc)
        else:
            raise AssertionError("unknown data must stop the plan")

        # the agent may not turn a detection dataset into image classification
        vd = make_visdrone(tmp / "vd")
        wrong = {"config": {"task": {"type": "image_classification", "modality": "image", "target": "label",
                                     "primary_metric": "f1_macro"},
                            "model": {"template": "image", "family": "resnet18"}},
                 "spec_markdown": "phân loại ảnh"}
        os.environ["ZGPU_AGY_BIN"] = _fake_agent(tmp, "agy", json.dumps({"result": json.dumps(wrong)}))
        try:
            cfg, spec, used = planner.make_plan("YOLO", profiler.profile_local(vd), "MyDrive/vd", ["agy"], 30,
                                                echo=lambda *_: None)
        finally:
            os.environ.pop("ZGPU_AGY_BIN")
        assert used == "heuristic" and cfg["model"]["family"] == "yolo" and "agent changed the data type" in spec


def test_numbers_stored_as_text_and_metric_from_prompt():
    from src.data_loader import coerce_numeric_text

    df = pd.DataFrame({"TotalCharges": ["29.85", " ", "1889.5", "108.15"] * 30,
                       "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"] * 30})
    out = coerce_numeric_text(df.copy())
    assert pd.api.types.is_float_dtype(out["TotalCharges"]) and out["TotalCharges"].isna().sum() == 30
    assert not pd.api.types.is_numeric_dtype(out["Contract"])
    assert planner.metric_from_prompt("Dự đoán Churn, tối ưu F1", "classification") == "f1_macro"
    assert planner.metric_from_prompt("predict price, minimise RMSE", "regression") == "rmse"
    assert planner.metric_from_prompt("dự đoán churn", "classification") is None


def test_classify_url():
    from src.data_fetch import classify_url, default_target

    assert classify_url("https://huggingface.co/datasets/imdb/reviews") == ("hf", "imdb/reviews")
    assert classify_url("hf:org/name") == ("hf", "org/name")
    assert classify_url("https://www.kaggle.com/datasets/blastchar/telco-customer-churn") == \
        ("kaggle", "blastchar/telco-customer-churn")
    assert classify_url("https://www.kaggle.com/competitions/titanic") == ("kaggle-comp", "titanic")
    assert classify_url("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing") == \
        ("gdrive", "1AbCdEfGhIjKlMnOp")
    assert classify_url("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp") == \
        ("gdrive", "folder:1AbCdEfGhIjKlMnOp")
    assert classify_url("https://example.com/data/churn.zip")[0] == "http"
    assert default_target("https://example.com/data/churn.zip") == "MyDrive/zgpu-datasets/churn"


def test_data_fetch_then_run_dry_run_on_local_backend():
    import zipfile

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        csv = make_tabular(tmp / "src")
        archive = tmp / "churn.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.write(csv, "churn/train.csv")
        cfg = tmp_cfg(tmp, drive={"backend": "local"})
        conf = tmp / "experiment.yaml"
        from src.config import save_config

        save_config(cfg, conf)
        env = {**os.environ, "ZGPU_STATE_DIR": str(tmp / "state"), "ZGPU_HOME": str(tmp / ".zgpu"),
               "ZGPU_IN_SMOKE": "1", "ZGPU_REMOTE_TMP": str(tmp / "vm")}
        (tmp / "vm").mkdir()
        target = tmp / "drive" / "churn"
        r = subprocess.run([sys.executable, "-m", "src.cli", "data", "fetch", "--url", archive.as_uri(),
                            "--drive", str(target), "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        assert (target / "churn" / "train.csv").exists() and not (target / "churn.zip").exists()
        assert "CPU runtime stopped" in r.stdout

        r = subprocess.run([sys.executable, "-m", "src.cli", "run", "--prompt", "dự đoán churn",
                            "--url", archive.as_uri(), "--drive", str(tmp / "drive" / "again"),
                            "--agent", "none", "--dry-run", "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "Dry run done" in r.stdout
        assert load_config(conf)["task"]["target"] == "churn"


def test_packaged_workspace_matches_repo_rules():
    """The packaged skeleton (used by `zgpu init`) must carry the same agent rules as the repo."""
    res = REPO / "src" / "resources" / "workspace"
    for rel in ("AGENTS.md", "CLAUDE.md", "GEMINI.md", "docs/DATA_CONVENTIONS.md"):
        assert (res / rel).read_text() == (REPO / rel).read_text(), f"{rel} differs: copy it to {res / rel}"
    assert validate_config(load_config(res / "config" / "experiment.yaml")) == []


def test_init_creates_a_workspace():
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "ZGPU_IN_SMOKE": "1"}
        env.pop("ZGPU_WORKSPACE", None)
        env.pop("ZGPU_STATE_DIR", None)
        r = subprocess.run([sys.executable, "-m", "src.cli", "init", d], cwd=REPO, env=env,
                           text=True, capture_output=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        for rel in ("config/experiment.yaml", "AGENTS.md", "CLAUDE.md", ".gitignore", "logs"):
            assert (Path(d) / rel).exists(), rel
        assert ".zgpu/" in (Path(d) / ".gitignore").read_text()


def test_end_to_end_run_on_local_backend():
    """`zgpu run` with colab.backend=local: profile -> plan -> check -> push -> tune -> eval -> stop."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_tabular(tmp / "dataset")
        cfg = tmp_cfg(tmp, tuning={"n_trials": 2})
        conf = tmp / "experiment.yaml"
        from src.config import save_config

        save_config(cfg, conf)
        env = {**os.environ, "ZGPU_STATE_DIR": str(tmp / "state"), "ZGPU_SKIP_PIP": "1",
               "ZGPU_HOME": str(tmp / ".zgpu"), "ZGPU_IN_SMOKE": "1"}
        r = subprocess.run([sys.executable, "-m", "src.cli", "run", "--prompt", "dự đoán churn, 2 trials",
                            "--drive", str(tmp / "dataset"), "--agent", "none", "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=600)
        out = r.stdout + r.stderr
        assert r.returncode == 0, out[-3000:]
        assert "best_model (on Drive)" in out and "stopping runtime" in out
        state = json.loads((tmp / "state" / "logs" / "run_state.json").read_text())
        assert state["stage"] == "done" and state["runtime_stopped"] is True
        assert (tmp / "state" / "spec.md").exists()
        assert (tmp / "drive_root" / "spec.md").exists()

        w = subprocess.run([sys.executable, "-m", "src.cli", "watch", "--once", "--colab-every", "0"],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=60)
        assert w.returncode == 0 and "pipeline" in w.stdout and "done" in w.stdout, w.stdout + w.stderr


def test_runtime_is_stopped_when_the_job_fails():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_tabular(tmp / "dataset")
        cfg = tmp_cfg(tmp)
        cfg["paths"]["remote_code"] = "/proc/zgpu-cannot-write-here"
        conf = tmp / "experiment.yaml"
        from src.config import save_config

        save_config(cfg, conf)
        env = {**os.environ, "ZGPU_STATE_DIR": str(tmp / "state"), "ZGPU_SKIP_PIP": "1",
               "ZGPU_HOME": str(tmp / ".zgpu"), "ZGPU_IN_SMOKE": "1"}
        r = subprocess.run([sys.executable, "-m", "src.cli", "run", "--prompt", "churn",
                            "--drive", str(tmp / "dataset"), "--agent", "none", "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
        assert r.returncode == 1 and "stopping runtime" in r.stdout, r.stdout + r.stderr
        state = json.loads((tmp / "state" / "logs" / "run_state.json").read_text())
        assert state["status"] == "failed" and state["runtime_stopped"] is True


def test_image_template_trains_if_torch_available():
    try:
        import torch  # noqa: F401
        from PIL import Image
    except ImportError:
        print("SKIP image training: torch not installed (pip install -e '.[torch]'; Colab has it)")
        return
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        rng = np.random.default_rng(0)
        for cls, color in (("red", (220, 30, 30)), ("blue", (30, 30, 220))):
            (tmp / "data" / cls).mkdir(parents=True)
            for i in range(12):
                arr = np.clip(np.array(color) + rng.integers(-20, 20, (32, 32, 3)), 0, 255).astype("uint8")
                Image.fromarray(arr).save(tmp / "data" / cls / f"{i}.png")
        cfg = tmp_cfg(tmp, model={"template": "image", "family": "resnet18"},
                      task={"type": "image_classification", "modality": "image", "target": "label",
                            "primary_metric": "accuracy"},
                      training={"max_epochs": 1, "batch_size": 8}, tuning={"n_trials": 1},
                      split={"test_size": 0.25, "val_size": 0.25})
        os.environ["TORCH_HOME"] = str(tmp / "torch")  # offline: falls back to random init
        run_tuning(cfg)
        assert "accuracy" in run_final_evaluation(cfg, run_id="img")["test_metrics"]


if __name__ == "__main__":  # plain runner when pytest is not installed
    failed = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    print(f"{'FAILED' if failed else 'OK'}: {failed} failed")
    sys.exit(1 if failed else 0)


# ------------------------------------------------------------------ ssh backend (fake ssh/scp/rsync)
FAKE_SSH = r"""#!/usr/bin/env python3
# Fake `ssh`: run the remote command locally with HOME = the fake machine's home.
import os, subprocess, sys
args, i = sys.argv[1:], 0
while i < len(args) and args[i].startswith("-"):
    i += 2 if args[i] in ("-p", "-o", "-i", "-P", "-J") else 1
target, cmd = args[i], " ".join(args[i + 1:])
log = os.environ.get("ZGPU_FAKE_SSH_LOG")
if log:
    open(log, "a").write(target + "\n")
if os.environ.get("ZGPU_FAKE_SSH_DOWN"):
    sys.stderr.write("ssh: connect to host fake port 22: Connection refused\n"); sys.exit(255)
env = {"PATH": os.environ["PATH"], "HOME": os.environ["ZGPU_FAKE_REMOTE_HOME"], "LANG": "C.UTF-8"}
sys.exit(subprocess.call(["sh", "-c", cmd], env=env))
"""
FAKE_SCP = r"""#!/usr/bin/env python3
import shutil, sys
args = [a for a in sys.argv[1:]]
paths, i = [], 0
while i < len(args):
    if args[i] in ("-P", "-o", "-i"):
        i += 2; continue
    if args[i].startswith("-"):
        i += 1; continue
    paths.append(args[i]); i += 1
src, dst = [p.split(":", 1)[1] if ":" in p and not p.startswith("/") else p for p in paths[-2:]]
shutil.copy2(src, dst)
"""
FAKE_RSYNC = r"""#!/usr/bin/env python3
import shutil, sys
args, paths, i = sys.argv[1:], [], 0
while i < len(args):
    if args[i] == "-e":
        i += 2; continue
    if args[i].startswith("-"):
        i += 1; continue
    paths.append(args[i]); i += 1
src, dst = [p.split(":", 1)[1] if ":" in p and not p.startswith("/") else p for p in paths[-2:]]
shutil.copytree(src, dst, dirs_exist_ok=True)
"""


def _fake_ssh_env(tmp: Path) -> dict:
    bin_dir = tmp / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in (("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("rsync", FAKE_RSYNC)):
        f = bin_dir / name
        f.write_text(body.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
        f.chmod(0o755)
    (tmp / "remote_home").mkdir(exist_ok=True)
    return {**os.environ, "ZGPU_SSH_BIN": str(bin_dir / "ssh"), "ZGPU_SCP_BIN": str(bin_dir / "scp"),
            "ZGPU_RSYNC_BIN": str(bin_dir / "rsync"), "ZGPU_FAKE_REMOTE_HOME": str(tmp / "remote_home"),
            "ZGPU_FAKE_SSH_LOG": str(tmp / "ssh.log"), "ZGPU_STATE_DIR": str(tmp / "state"),
            "ZGPU_SKIP_PIP": "1", "ZGPU_HOME": str(tmp / ".zgpu"), "ZGPU_IN_SMOKE": "1"}


def _ssh_cfg(tmp: Path, **over) -> Path:
    from src.config import save_config

    cfg = tmp_cfg(tmp, tuning={"n_trials": 2}, compute={"backend": "ssh"},
                  ssh={"host": "gpu-box", "user": "root", "port": 2222, "workdir": "~/zgpu",
                       "python": sys.executable, "venv": False, "max_runtime_hours": 1})
    cfg = deep_merge(cfg, over)
    conf = tmp / "experiment.yaml"
    save_config(cfg, conf)
    return conf


def test_ssh_config_validation():
    from src.config import validate_ssh

    ok = {"host": "h", "port": 22, "max_runtime_hours": 2, "sync_back": "auto", "options": []}
    assert validate_ssh(ok) == []
    assert any("max_runtime_hours" in e for e in validate_ssh({**ok, "max_runtime_hours": None}))
    assert any("max_runtime_hours" in e for e in validate_ssh({**ok, "max_runtime_hours": 500}))
    assert any("password" in e for e in validate_ssh({**ok, "password": "hunter2"}))
    assert any("ssh.host" in e for e in validate_ssh({**ok, "host": None}))
    assert any("inside the workspace" in e for e in validate_ssh({**ok, "key_path": str(REPO / "id_ed25519")}))
    cfg = load_config()
    cfg["compute"]["backend"] = "ssh"
    assert any("ssh.host" in e for e in validate_config(cfg))


def test_end_to_end_run_on_ssh_backend():
    """`zgpu run --backend ssh`: profile on the machine -> plan -> check -> detached job -> state copied
    back after trials -> job stopped, with the billing reminder. Rerun resumes the study."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _fake_ssh_env(tmp)
        remote_data = tmp / "remote_home" / "zgpu" / "data" / "churn"
        make_tabular(remote_data)
        conf = _ssh_cfg(tmp)
        cmd = [sys.executable, "-m", "src.cli", "run", "--prompt", "dự đoán churn, 2 trials",
               "--drive", "churn", "--agent", "none", "--config", str(conf)]
        r = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True, timeout=600)
        out = r.stdout + r.stderr
        assert r.returncode == 0, out[-3000:]
        assert "connected to root@gpu-box" in out and "job started on root@gpu-box" in out
        assert "still running and billing" in out
        saved = load_config(conf)
        project = saved["project"]["name"]
        mirror = tmp / "state" / "runs" / project
        assert any((mirror / "optuna").glob("*.db")), list(mirror.rglob("*"))
        assert (mirror / "best").exists()
        state = json.loads((tmp / "state" / "logs" / "run_state.json").read_text())
        assert state["stage"] == "done" and state["job_stopped"] is True and state["backend"] == "ssh"
        assert saved["paths"]["drive_root"] == str(tmp / "remote_home" / "zgpu" / "state" / project)
        assert saved["tuning"]["timeout_minutes"] <= 51  # clipped under the 1 h hard cap
        assert "root@gpu-box" in (tmp / "ssh.log").read_text()

        # fresh machine: the local mirror is pushed back and the study resumes (2 + 2 trials)
        import shutil

        shutil.rmtree(tmp / "remote_home" / "zgpu" / "state")
        shutil.rmtree(tmp / "remote_home" / "zgpu" / "work")
        r2 = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True, timeout=600)
        out2 = r2.stdout + r2.stderr
        assert r2.returncode == 0, out2[-3000:]
        assert "tuning resumes on this machine" in out2 and "resuming study" in out2
        assert "2 done, 0 to go" in out2

        s = subprocess.run([sys.executable, "-m", "src.cli", "remote", "status", "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=60)
        assert s.returncode == 0 and "job: finished (exit 0)" in s.stdout, s.stdout + s.stderr


def test_ssh_job_is_stopped_on_failure_and_unreachable_host_is_reported():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _fake_ssh_env(tmp)
        make_tabular(tmp / "remote_home" / "zgpu" / "data" / "churn")
        conf = _ssh_cfg(tmp)
        r = subprocess.run([sys.executable, "-m", "src.cli", "run", "--prompt", "predict churn",
                            "--drive", "missing_folder", "--agent", "none", "--config", str(conf)],
                           cwd=REPO, env=env, text=True, capture_output=True, timeout=300)
        assert r.returncode == 1 and "Remote profiling failed" in r.stdout, r.stdout + r.stderr

        down = {**env, "ZGPU_FAKE_SSH_DOWN": "1"}
        r = subprocess.run([sys.executable, "-m", "src.cli", "run", "--prompt", "predict churn",
                            "--drive", "churn", "--agent", "none", "--config", str(conf),
                            "--host", "ubuntu@other-box:2200"],
                           cwd=REPO, env=down, text=True, capture_output=True, timeout=120)
        assert r.returncode == 1 and "Cannot SSH to ubuntu@other-box:2200" in r.stdout, r.stdout + r.stderr

        # a job that fails on the machine: the finally block still stops it and prints the reminder
        from src.ssh_client import SshClient

        os.environ.update({k: env[k] for k in ("ZGPU_SSH_BIN", "ZGPU_SCP_BIN", "ZGPU_RSYNC_BIN",
                                                "ZGPU_FAKE_REMOTE_HOME", "ZGPU_SKIP_PIP")})
        try:
            client = SshClient(load_config(conf))
            client.ensure_session()
            rc = client.run_job("echo working; sleep 1; exit 3", timeout_s=60)
            assert rc == 3
            rc = client.run_job("sleep 30", timeout_s=2)  # remote hard cap via `timeout`
            assert rc == 124
        finally:
            for k in ("ZGPU_SSH_BIN", "ZGPU_SCP_BIN", "ZGPU_RSYNC_BIN", "ZGPU_FAKE_REMOTE_HOME"):
                os.environ.pop(k, None)


# ------------------------------------------------------------------ agent commands: up/push/exec/logs/status/down
FAKE_COLAB_STATEFUL = r"""#!/usr/bin/env python3
# Fake Google Colab CLI with sessions kept in $ZGPU_FAKE_COLAB_STATE; `exec` runs the file locally.
import glob, json, os, shutil, signal, subprocess, sys
state = os.environ["ZGPU_FAKE_COLAB_STATE"]
os.makedirs(state, exist_ok=True)
args = sys.argv[1:]
if args[:1] == ["--auth"]:
    args = args[2:]
cmd = args[0]
open(os.path.join(state, "calls.log"), "a").write(" ".join(args[:3]) + "\n")
def opt(name):
    return args[args.index(name) + 1] if name in args else None
s = opt("-s")
f = os.path.join(state, f"{s}.json") if s else None
exists = bool(f) and os.path.exists(f)
if cmd == "new":
    json.dump({"gpu": opt("--gpu")}, open(f, "w")); print(f"Created session {s}"); sys.exit(0)
if cmd == "status":
    if not exists:
        print(f"session {s} not found", file=sys.stderr); sys.exit(1)
    print(f"Session {s}: running ({json.load(open(f)).get('gpu') or 'CPU'})"); sys.exit(0)
if cmd == "sessions":
    print("\n".join(os.path.basename(x)[:-5] for x in glob.glob(os.path.join(state, "*.json")))); sys.exit(0)
if not exists:
    print(f"session {s} not found", file=sys.stderr); sys.exit(1)
if cmd == "exec":
    sys.exit(subprocess.call([sys.executable, opt("-f")]))
if cmd == "upload":
    os.makedirs(os.path.dirname(args[-1]), exist_ok=True); shutil.copy(args[-2], args[-1]); sys.exit(0)
if cmd == "drivemount":
    os.makedirs(os.path.join(os.environ["ZGPU_DRIVE_MOUNT"], "MyDrive"), exist_ok=True); print("Mounted at /content/drive")
    sys.exit(0)
if cmd == "stop":  # the VM goes away: kill what zgpu started there
    for pid in glob.glob(os.path.join(os.environ["ZGPU_REMOTE_TMP"], "zgpu_jobs", "*", "job.pid")) + \
            glob.glob(os.path.join(os.environ["ZGPU_REMOTE_TMP"], "zgpu_jobs", "cap.pid")):
        subprocess.run(["pkill", "-KILL", "-s", open(pid).read().strip()], capture_output=True)
        subprocess.run(["kill", "-9", open(pid).read().strip()], capture_output=True)
    os.remove(f); sys.exit(0)
sys.exit(2)
"""


def _bridge_env(tmp: Path) -> dict:
    fake = tmp / "colab"
    fake.write_text(FAKE_COLAB_STATEFUL.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
    fake.chmod(0o755)
    (tmp / "vm").mkdir(exist_ok=True)
    return {**os.environ, "ZGPU_COLAB_BIN": str(fake), "ZGPU_FAKE_COLAB_STATE": str(tmp / "colab_state"),
            "ZGPU_DRIVE_MOUNT": str(tmp / "drive"), "ZGPU_REMOTE_TMP": str(tmp / "vm"),
            "ZGPU_HOME": str(tmp / ".zgpu"), "ZGPU_STATE_DIR": str(tmp / "state"), "ZGPU_IN_SMOKE": "1",
            "ZGPU_SKIP_PIP": "1", "ZGPU_WORKSPACE": str(tmp / "proj")}


def _zgpu(env: dict, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "src.cli", *args], cwd=REPO, env=env, text=True,
                          capture_output=True, timeout=timeout)


def test_agent_commands_on_colab_one_runtime_one_drive_mount():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _bridge_env(tmp)
        proj = tmp / "proj"
        (proj / "data").mkdir(parents=True)
        (proj / "data" / "big.csv").write_text("x\n" * 10)
        (proj / ".env").write_text("SECRET=1\n")
        (proj / "train.py").write_text(
            "import os, pathlib\nout = pathlib.Path(os.environ['ZGPU_RUN_DIR'])\n"
            "print('training on', os.environ.get('ZGPU_JOB_ID'))\n(out / 'model.txt').write_text('weights')\n")
        (proj / "pkg").mkdir()
        (proj / "pkg" / "util.py").write_text("X = 1\n")
        calls = tmp / "colab_state" / "calls.log"

        r = _zgpu(env, "status", "--json")
        assert r.returncode == 3 and json.loads(r.stdout)["runtime"]["state"] == "down", r.stdout + r.stderr
        r = _zgpu(env, "exec", "echo hi")
        assert r.returncode == 3 and "zgpu up" in r.stdout, r.stdout + r.stderr

        r = _zgpu(env, "up", "--gpu", "T4", "--max-hours", "1")
        assert r.returncode == 0 and "ready" in r.stdout and "keeps using Colab quota" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "up")
        assert r.returncode == 0 and "already up" in r.stdout, r.stdout + r.stderr
        assert calls.read_text().count("drivemount") == 1 and calls.read_text().count("new -s") == 1

        r = _zgpu(env, "push")
        assert r.returncode == 0 and "pushed" in r.stdout, r.stdout + r.stderr
        code = tmp / "drive" / "MyDrive" / "zgpu" / "proj" / "code"
        assert (code / "train.py").exists() and (code / "pkg" / "util.py").exists()
        assert not (code / ".env").exists() and not (code / "data").exists()

        r = _zgpu(env, "exec", "python train.py", "--name", "first")
        assert r.returncode == 0 and "training on" in r.stdout, r.stdout + r.stderr
        runs = list((tmp / "drive" / "MyDrive" / "zgpu" / "proj" / "runs").glob("*first"))
        assert runs and (runs[0] / "model.txt").read_text() == "weights"
        assert "training on" in (runs[0] / "job.log").read_text() and (runs[0] / "job.rc").read_text().strip() == "0"

        assert _zgpu(env, "exec", "exit 5").returncode == 5

        r = _zgpu(env, "exec", "--detach", "echo started; sleep 60; echo never")
        assert r.returncode == 0 and "started" in r.stdout, r.stdout + r.stderr
        st = json.loads(_zgpu(env, "status", "--json").stdout)
        assert st["runtime"]["state"] == "up" and st["jobs"][-1]["state"] == "running", st
        assert st["runtime"]["minutes_left"] > 50 and st["target"]["kind"] == "colab"
        r = _zgpu(env, "logs")
        assert "started" in r.stdout, r.stdout + r.stderr
        assert _zgpu(env, "kill").returncode == 0
        st = json.loads(_zgpu(env, "status", "--json").stdout)
        assert st["jobs"][-1]["state"] == "failed", st

        # the older flow reuses the same runtime: no new runtime, no second Drive mount
        make_tabular(tmp / "drive" / "MyDrive" / "datasets" / "churn")
        conf = proj / "config" / "experiment.yaml"
        r = _zgpu(env, "run", "--dry-run", "--agent", "none", "--prompt", "churn",
                  "--drive", "MyDrive/datasets/churn", timeout=300)
        assert r.returncode == 0 and "from `zgpu up`" in r.stdout, r.stdout + r.stderr
        assert conf.exists()
        assert calls.read_text().count("drivemount") == 1 and calls.read_text().count("new -s") == 1

        r = _zgpu(env, "down")
        assert r.returncode == 0 and "stopped" in r.stdout, r.stdout + r.stderr
        assert _zgpu(env, "status", "--json").returncode == 3


def test_runtime_auto_stops_at_the_cap():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _bridge_env(tmp)
        (tmp / "proj").mkdir()
        r = _zgpu(env, "up", "--gpu", "cpu", "--max-hours", "0.001")  # 3.6 s
        assert r.returncode == 0, r.stdout + r.stderr
        import time as _t

        _t.sleep(8)
        st = json.loads(_zgpu(env, "status", "--json", "--offline").stdout)
        assert st["runtime"]["state"] == "down" and st["runtime"]["stop_reason"] == "max_hours", st
        assert not list((tmp / "colab_state").glob("*.json")), "the runtime should be stopped"


def test_agent_commands_on_an_ssh_target_from_ssh_config():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = {**_bridge_env(tmp), **{k: v for k, v in _fake_ssh_env(tmp).items() if k.startswith("ZGPU_FAKE")
                                       or k in ("ZGPU_SSH_BIN", "ZGPU_SCP_BIN", "ZGPU_RSYNC_BIN")}}
        (tmp / "ssh_config").write_text("Host gpu0\n  HostName 10.0.0.5\n  User me\n\nHost *\n  ServerAliveInterval 30\n")
        env["ZGPU_SSH_CONFIG"] = str(tmp / "ssh_config")
        proj = tmp / "proj"
        (proj / "config").mkdir(parents=True)
        from src.config import save_config

        cfg = load_config()
        cfg["project"]["name"] = "demo"
        cfg["ssh"].update(python=sys.executable, venv=False)
        save_config(cfg, proj / "config" / "experiment.yaml")
        (proj / "train.py").write_text(
            "import os, pathlib\n(pathlib.Path(os.environ['ZGPU_RUN_DIR']) / 'best.pt').write_text('w')\nprint('ok')\n")

        r = _zgpu(env, "exec", "-t", "nowhere", "echo hi")
        assert r.returncode != 0 and "Unknown target 'nowhere'" in r.stdout and "gpu0" in r.stdout, r.stdout

        r = _zgpu(env, "exec", "-t", "gpu0", "--push", "python train.py")  # prepares gpu0 by itself
        assert r.returncode == 0 and "pushed" in r.stdout and "ok" in r.stdout, r.stdout + r.stderr
        assert "gpu0" in (tmp / "ssh.log").read_text()
        remote_runs = tmp / "remote_home" / "zgpu" / "projects" / "demo" / "runs"
        assert any(remote_runs.glob("*/best.pt"))

        st = json.loads(_zgpu(env, "status", "--json", "-t", "gpu0").stdout)
        assert st["target"] == {"name": "gpu0", "kind": "ssh", "stops_machine": False}, st
        assert st["jobs"][-1]["state"] == "done"

        r = _zgpu(env, "sync", "-t", "gpu0")
        assert r.returncode == 0 and any((proj / "runs" / "demo").glob("*/best.pt")), r.stdout + r.stderr

        r = _zgpu(env, "down", "-t", "gpu0")
        assert r.returncode == 0 and "keeps billing" in r.stdout, r.stdout + r.stderr
        # the default target is still colab, untouched
        assert _zgpu(env, "status", "--json", "--offline").returncode == 3
