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
        assert "best_model on Drive" in out and "stopping runtime" in out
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
