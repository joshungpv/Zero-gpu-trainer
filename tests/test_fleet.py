"""`zgpu fan` (several targets at once) and account profiles, with fake colab / ssh / kaggle CLIs.

One fan-out over four targets: colab@work (a profile: ADC login + its own session list), gpu0 (an
ssh Host), kaggle (default account) and kaggle@team (a second, different Kaggle account). Each target
runs its own Optuna study in its own SQLite file; `gather` merges them into one local study and joins
the sharded predictions. No Google or Kaggle account, no network. Run: pytest -q tests/test_fleet.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import test_kaggle as tk  # noqa: E402
import test_smoke as ts  # noqa: E402

PY = sys.executable

JOB = r'''import os, shutil, sys, pathlib
mode = sys.argv[1]
run = pathlib.Path(os.environ["ZGPU_RUN_DIR"])
scratch = pathlib.Path(os.environ["ZGPU_SCRATCH_DIR"])
scratch.mkdir(parents=True, exist_ok=True)
i, n = int(os.environ["ZGPU_SHARD_INDEX"]), int(os.environ["ZGPU_SHARD_COUNT"])
print("worker", os.environ["ZGPU_WORKER"], "shard", i, "of", n, "trials", os.environ.get("ZGPU_TRIALS"),
      "run", os.environ["ZGPU_FLEET_RUN"], "tag", os.environ.get("TAG"))
if mode == "tune":
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = scratch / "study.db"   # local disk, never shared
    study = optuna.create_study(study_name="demo", storage=f"sqlite:///{db}", direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=100 + i), load_if_exists=True)
    study.optimize(lambda t: (t.suggest_float("x", -5, 5) - 1) ** 2,
                   n_trials=int(os.environ["ZGPU_TRIALS"]),
                   callbacks=[lambda s, t: shutil.copy(db, run / "optuna.db")])
elif mode == "predict":
    N = 10
    with open(run / "predictions.csv", "w") as f:
        f.write("id,pred\n")
        for k in range(N * i // n, N * (i + 1) // n):
            f.write(f"{k},{k * k}\n")
    if os.environ.get("FAIL_SHARD") == str(i):
        sys.exit(7)
'''


def _env(tmp: Path) -> dict:
    env = ts._bridge_env(tmp)
    # fake colab: accept `--auth X --config FILE` (profiles) and record which login each call used
    colab = (tmp / "colab").read_text().replace(
        '''if args[:1] == ["--auth"]:
    args = args[2:]''',
        '''cfgfile = None
while args[:1] in (["--auth"], ["--config"]):
    if args[0] == "--config":
        cfgfile = args[1]
    args = args[2:]
open(os.path.join(state, "logins.log"), "a").write(
    (os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "keyring") + " " + str(cfgfile) + "\\n")''')
    colab = colab.replace('if cmd == "upload":', 'if cmd == "download":\n'
                          '    os.makedirs(os.path.dirname(args[-1]) or ".", exist_ok=True); '
                          'shutil.copy(args[-2], args[-1]); sys.exit(0)\nif cmd == "upload":', 1)
    (tmp / "colab").write_text(colab)
    ssh = ts._fake_ssh_env(tmp)
    env.update({k: v for k, v in ssh.items() if k.startswith("ZGPU_FAKE") or k in ("ZGPU_SSH_BIN", "ZGPU_SCP_BIN",
                                                                               "ZGPU_RSYNC_BIN")})
    (tmp / "ssh_config").write_text("Host gpu0\n  HostName 10.0.0.5\n  User me\n")
    env["ZGPU_SSH_CONFIG"] = str(tmp / "ssh_config")
    kenv = tk._env(tmp)  # writes the default Kaggle token (alice) into ZGPU_HOME
    env.update({k: kenv[k] for k in ("ZGPU_KAGGLE_BIN", "ZGPU_FAKE_KAGGLE_STATE", "ZGPU_KAGGLE_POLL",
                                     "PYTHON_KEYRING_BACKEND")})
    env = {k: v for k, v in env.items() if not k.startswith("KAGGLE_")}
    # the fake Kaggle also knows a second, different account: bob
    fake = Path(env["ZGPU_KAGGLE_BIN"])
    fake.write_text(fake.read_text().replace(
        '''return os.environ.get("KAGGLE_USERNAME") == "alice" and os.environ.get("KAGGLE_KEY") == "good"''',
        '''return (os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")) in (("alice", "good"), ("bob", "good2"))'''))
    return env


def _project(tmp: Path) -> Path:
    from src.config import load_config, save_config

    proj = tmp / "proj"
    (proj / "config").mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cfg["project"]["name"] = "proj"
    cfg["ssh"].update(python=PY, venv=False)
    save_config(cfg, proj / "config" / "experiment.yaml")
    (proj / "job.py").write_text(JOB)
    return proj


def _zgpu(env, *args, timeout=300):
    return ts._zgpu(env, *args, timeout=timeout)


def test_fan_out_over_four_targets_then_gather_and_merge():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _env(tmp)
        proj = _project(tmp)

        # --- profiles: a second Google account for Colab, a second (different) Kaggle account
        adc = tmp / "adc.json"
        adc.write_text(json.dumps({"type": "authorized_user", "client_id": "x", "client_secret": "y",
                                   "refresh_token": "z"}))
        r = _zgpu(env, "auth", "--profile", "work", "--colab", "--adc-file", str(adc), "--note", "my Colab Pro")
        assert r.returncode == 0 and "colab@work" in r.stdout, r.stdout + r.stderr
        saved = tmp / ".zgpu" / "profiles" / "work" / "gcloud" / "application_default_credentials.json"
        assert saved.exists() and oct(saved.stat().st_mode & 0o777) == "0o600"
        bob = tmp / "bob.json"
        bob.write_text(json.dumps({"username": "bob", "key": "good2"}))
        r = _zgpu(env, "auth", "--profile", "team", "--kaggle-json", str(bob))
        assert r.returncode == 0 and "one account per person" in r.stdout, r.stdout + r.stderr
        alice = tmp / "alice.json"
        alice.write_text(json.dumps({"username": "alice", "key": "good"}))
        r = _zgpu(env, "auth", "--profile", "dup", "--kaggle-json", str(alice))
        assert r.returncode == 1 and "already saved as the default account" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "accounts", "--json")
        rows = {x["name"]: x for x in json.loads(r.stdout)}
        assert rows["work"]["colab"] is True and rows["team"]["kaggle"] == "bob" and "dup" not in rows, rows
        assert "good2" not in r.stdout and "refresh_token" not in r.stdout

        # --- refused target lists
        r = _zgpu(env, "fan", "up", "-t", "gpu0,gpu0")
        assert r.returncode == 2 and "listed twice" in r.stdout, r.stdout
        r = _zgpu(env, "fan", "up", "-t", "colab@nobody")
        assert r.returncode == 2 and "No profile 'nobody'" in r.stdout, r.stdout
        r = _zgpu(env, "fan", "status", "--json")
        assert r.returncode == 3 and json.loads(r.stdout)["workers"] == [], r.stdout

        # --- up everywhere, push, tune with 13 trials split 4/3/3/3
        targets = "colab@work,gpu0,kaggle,kaggle@team"
        r = _zgpu(env, "fan", "up", "-t", targets, "--gpu", "T4", "--max-hours", "1")
        assert r.returncode == 0 and "4 of 4 targets ready" in r.stdout, r.stdout + r.stderr
        assert "keeps billing" in r.stdout and "keeps using Colab quota" in r.stdout
        logins = (tmp / "colab_state" / "logins.log").read_text()
        assert str(saved) in logins and "colab-sessions.json" in logins and "keyring" not in logins, logins
        assert (tmp / "colab_state" / "zgpu-work.json").exists()  # the profile's own runtime name
        r = _zgpu(env, "fan", "push")
        assert r.returncode == 0, r.stdout + r.stderr

        r = _zgpu(env, "fan", "exec", "--trials", "13", "--name", "tune", "-e", "TAG=t1", f"{PY} job.py tune")
        assert r.returncode == 0, r.stdout + r.stderr
        for w, share in (("colab@work", 4), ("gpu0", 3), ("kaggle", 3), ("kaggle@team", 3)):
            assert f"[{w}] worker {w} shard" in r.stdout and f"of 4 trials {share} " in r.stdout, (w, r.stdout)
        assert "tag t1" in r.stdout
        st = json.loads(_zgpu(env, "fan", "status", "--json").stdout)
        assert st["up"] == 4 and st["runs"][-1]["state"] == "done", st
        assert {w["worker"]: w.get("profile") for w in st["workers"]}["kaggle@team"] == "team"

        r = _zgpu(env, "fan", "gather", "--json")
        sm = json.loads(r.stdout)
        assert r.returncode == 0 and sm["complete"], r.stdout + r.stderr
        study = sm["optuna"]["demo"]
        assert study["trials"] == 13 and study["workers"] == {"colab@work": 4, "gpu0": 3, "kaggle": 3,
                                                              "kaggle@team": 3}, study
        assert study["best"]["worker"] in study["workers"] and abs(study["best"]["params"]["x"] - 1) < 3
        merged = Path(sm["optuna"]["_file"])
        con = sqlite3.connect(merged)
        assert con.execute("select count(*) from trials").fetchone()[0] == 13
        con.close()
        assert merged.is_relative_to(proj / "runs" / "proj" / "fan")

        # --- inference: each target predicts its part of 10 rows; one shard fails, then is retried
        r = _zgpu(env, "fan", "exec", "--detach", "--name", "pred", "-e", "FAIL_SHARD=2", f"{PY} job.py predict")
        assert r.returncode == 0 and "4 of 4 shards started" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "fan", "logs", "-f")
        assert r.returncode == 1 and "shard 2: exit 7" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "fan", "gather", "-c", "predictions.csv")
        assert r.returncode == 1 and "NOT complete" in r.stdout, r.stdout + r.stderr
        # shard 2 ran on kaggle (exit 7): start it again on gpu0 without the failure switch
        st = json.loads(_zgpu(env, "fan", "status", "--json").stdout)
        assert [s["state"] for s in st["runs"][-1]["shards"]] == ["done", "done", "failed", "done"], st
        run_id = st["runs"][-1]["id"]
        fleet_file = tmp / ".zgpu" / "fleets" / "proj.json"
        data = json.loads(fleet_file.read_text())
        data["runs"][-1]["env"] = {}
        fleet_file.write_text(json.dumps(data))
        r = _zgpu(env, "fan", "retry", run_id, "--shard", "2", "-t", "gpu0")
        assert r.returncode == 0 and "started again on gpu0" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "fan", "logs", "-f", "-w", "2")
        assert r.returncode == 0, r.stdout + r.stderr
        r = _zgpu(env, "fan", "gather", run_id, "-c", "predictions.csv", "--json")
        sm = json.loads(r.stdout)
        assert r.returncode == 0 and sm["complete"], r.stdout + r.stderr
        joined = Path(sm["dest"]) / "merged" / "predictions.csv"
        lines = joined.read_text().splitlines()
        assert lines[0] == "id,pred" and [int(x.split(",")[0]) for x in lines[1:]] == list(range(10)), lines

        # --- down everywhere: ssh machine stays on, Kaggle has nothing to cancel
        r = _zgpu(env, "fan", "down")
        assert r.returncode == 0 and "keeps billing" in r.stdout and "runtime stopped" in r.stdout, r.stdout
        assert not (tmp / "colab_state" / "zgpu-work.json").exists()
        assert _zgpu(env, "fan", "status", "--json", "--offline").returncode == 3
        # single-target commands take the profile too, and the default Colab account was never used
        r = _zgpu(env, "status", "--json", "--offline", "-t", "kaggle", "--profile", "team")
        assert json.loads(r.stdout)["target"]["name"] == "kaggle@team", r.stdout
        r = _zgpu(env, "status", "--json", "--offline", "-t", "gpu0", "--profile", "team")
        assert r.returncode == 2 and "its own ssh login" in r.stdout, r.stdout
        assert "keyring" not in (tmp / "colab_state" / "logins.log").read_text()


def test_merge_and_concat_helpers():
    import optuna

    from src.fleet import concat_shards, merge_optuna, shard_range

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        parts = []
        for i, direction in enumerate(["maximize", "maximize", "minimize"]):
            w = tmp / f"w{i}"
            (w / "sub").mkdir(parents=True)
            s = optuna.create_study(study_name="acc", storage=f"sqlite:///{w / 'sub' / 'o.db'}", direction=direction)
            s.optimize(lambda t: t.suggest_int("k", 0, 10) + i, n_trials=2 + i)
            (w / "notes.db").write_text("not sqlite")
            (w / "preds.jsonl").write_text("".join(f'{{"i": {i}, "j": {j}}}\n' for j in range(2)))
            (w / "out.csv").write_text("a,b\n1,2\n" if i != 1 else "a,c\n1,2\n")
            parts.append((i, f"t{i}", w))
        rep = merge_optuna(parts, tmp / "merged.db")
        assert rep["acc"]["trials"] == 5 and rep["acc"]["workers"] == {"t0": 2, "t1": 3}, rep
        assert "not merged" in rep["_errors"]["t2:acc"]  # a different direction is reported, not mixed in
        assert rep["acc"]["best"]["worker"] in {"t0", "t1"}
        res = {m["file"]: m for m in concat_shards(parts[:2], ["*.jsonl", "out.csv"], tmp / "m", 3)}
        assert res["preds.jsonl"]["rows"] == 4 and res["preds.jsonl"]["missing_shards"] == [2]
        assert "differs" in res["out.csv"]["error"] and not (tmp / "m" / "out.csv").exists()
    assert list(shard_range(10, 0, 3)) == [0, 1, 2] and list(shard_range(10, 2, 3)) == [6, 7, 8, 9]
    assert sum(len(shard_range(7, i, 4)) for i in range(4)) == 7
    os.environ.pop("ZGPU_SHARD_INDEX", None)
    assert shard_range(5) == range(0, 5)


def test_target_names_with_profiles():
    import pytest

    from src.bridge import split_target
    from src.colab_client import ColabError
    from src.fleet import parse_targets

    assert split_target("colab@work") == ("colab", "work")
    assert split_target("kaggle", "team") == ("kaggle", "team")
    assert split_target("me@10.0.0.5:22") == ("me@10.0.0.5:22", None)
    assert split_target("gpu0") == ("gpu0", None)
    with pytest.raises(ColabError):
        split_target("colab@work", "other")
    with pytest.raises(ColabError):
        split_target("colab", "Bad Name!")
    assert parse_targets(["colab,kaggle@a", " gpu0 "]) == ["colab", "kaggle@a", "gpu0"]
