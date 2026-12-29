"""`--target kaggle` with a fake `kaggle` CLI: no Kaggle account, no network.

The fake keeps versions on disk and really runs the generated zgpu_job.py (with /kaggle replaced by a
temp folder), so the code bundle, the runner, logs, exit codes and output download are all exercised.
Run with `pytest -q tests/test_kaggle.py`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src import kaggle_target as kt  # noqa: E402

FAKE_KAGGLE = r'''#!/usr/bin/env python3
import csv, json, os, shutil, subprocess, sys, time
from pathlib import Path

S = Path(os.environ["ZGPU_FAKE_KAGGLE_STATE"])
S.mkdir(parents=True, exist_ok=True)
a = sys.argv[1:]
with open(S / "calls.log", "a") as fh:
    fh.write(json.dumps(a) + "\n")


def authed():
    return os.environ.get("KAGGLE_USERNAME") == "alice" and os.environ.get("KAGGLE_KEY") == "good"


def vdir(ref):
    owner, slug, ver = ref.split("/")
    return S / slug / ("v" + ver)


def status(ref):
    d = vdir(ref)
    return (d / "status").read_text().strip() if (d / "status").exists() else "QUEUED"


if a[:1] == ["--version"]:
    print("Kaggle API " + os.environ.get("ZGPU_FAKE_KAGGLE_VERSION", "2.2.6")); sys.exit(0)
if not authed():
    print("401 - Unauthorized - Unauthenticated"); sys.exit(1)
if a[:2] == ["config", "view"]:
    print("- username: alice"); sys.exit(0)
if a[:2] == ["kernels", "list"]:
    print("ref,title"); sys.exit(0)
if a[:1] == ["quota"]:
    print("resource,used,remaining,total,refreshAt\nGPU,1.50h,28.50h,30.00h,2027-01-02T00:00:00+00:00"); sys.exit(0)
if a[:2] == ["kernels", "push"]:
    src = Path(a[a.index("-p") + 1])
    meta = json.loads((src / "kernel-metadata.json").read_text())
    if os.environ.get("ZGPU_FAKE_KAGGLE_PUSH_ERROR"):
        print("Kernel push error: " + os.environ["ZGPU_FAKE_KAGGLE_PUSH_ERROR"]); sys.exit(1)
    slug = meta["id"].split("/")[1]
    n = len(list((S / slug).glob("v*"))) + 1 if (S / slug).exists() else 1
    d = S / slug / ("v%d" % n)
    shutil.copytree(src, d / "src")
    (d / "push.json").write_text(json.dumps({"args": a, "meta": meta}))
    (d / "root" / "input" / "cats").mkdir(parents=True)
    (d / "status").write_text("QUEUED")
    wrapper = ("import os,subprocess,sys,time\n"
               "d=sys.argv[1]\n"
               "time.sleep(float(os.environ.get('ZGPU_FAKE_KAGGLE_QUEUE','0')))\n"
               "open(d+'/status','w').write('RUNNING')\n"
               "env=dict(os.environ,ZGPU_FAKE_KAGGLE_ROOT=d+'/root')\n"
               "rc=subprocess.call([sys.executable,d+'/src/zgpu_job.py'],env=env,stdout=open(d+'/stdout.log','w'),"
               "stderr=subprocess.STDOUT)\n"
               "open(d+'/status','w').write('COMPLETE' if rc==0 else 'ERROR')\n")
    subprocess.Popen([sys.executable, "-c", wrapper, str(d)], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    print("Kernel version %d successfully pushed.  Please check progress at https://www.kaggle.com/code/alice/%s"
          % (n, slug))
    sys.exit(0)
if a[:2] == ["kernels", "status"]:
    print('%s has status "KernelWorkerStatus.%s"' % (a[2], status(a[2])))
    if status(a[2]) == "ERROR":
        print('Failure message: "runner crashed"')
    sys.exit(0)
if a[:2] == ["kernels", "logs"]:
    d = vdir(a[2])
    log = d / "stdout.log"
    if "-f" in a:
        seen = 0
        while True:
            lines = log.read_text().splitlines(True) if log.exists() else []
            for line in lines[seen:]:
                sys.stdout.write(line); sys.stdout.flush()
            seen = len(lines)
            if status(a[2]) in ("COMPLETE", "ERROR"):
                lines = log.read_text().splitlines(True) if log.exists() else []
                for line in lines[seen:]:
                    sys.stdout.write(line)
                sys.exit(0)
            time.sleep(0.2)
    if status(a[2]) in ("COMPLETE", "ERROR") and log.exists():
        print(json.dumps([{"stream_name": "stdout", "time": 1.0, "data": l} for l in log.read_text().splitlines(True)]))
    sys.exit(0)
if a[:2] == ["kernels", "output"]:
    import re
    d, dest = vdir(a[2]), Path(a[a.index("-p") + 1])
    pat = re.compile(a[a.index("--file-pattern") + 1]) if "--file-pattern" in a else None
    dest.mkdir(parents=True, exist_ok=True)
    for f in (d / "root" / "working").rglob("*"):
        rel = f.relative_to(d / "root" / "working")
        if f.is_file() and (pat is None or pat.search(rel.name)):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest / rel)
    if pat is None and (d / "stdout.log").exists():
        (dest / (a[2].split("/")[1] + ".log")).write_text(json.dumps(
            [{"data": l} for l in (d / "stdout.log").read_text().splitlines(True)]))
    sys.exit(0)
print("fake kaggle: unsupported " + " ".join(a)); sys.exit(2)
'''


def _env(tmp: Path) -> dict:
    fake = tmp / "kaggle"
    fake.write_text(FAKE_KAGGLE.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
    fake.chmod(0o755)
    home = tmp / ".zgpu"
    home.mkdir(mode=0o700)
    (home / "kaggle.json").write_text(json.dumps({"username": "alice", "key": "good"}))
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    return {**env, "ZGPU_KAGGLE_BIN": str(fake), "ZGPU_FAKE_KAGGLE_STATE": str(tmp / "kaggle_state"),
            "ZGPU_HOME": str(home), "ZGPU_STATE_DIR": str(tmp / "state"), "ZGPU_IN_SMOKE": "1",
            "ZGPU_WORKSPACE": str(tmp / "proj"), "ZGPU_KAGGLE_POLL": "0.3",
            "PYTHON_KEYRING_BACKEND": "keyring.backends.fail.Keyring", "ZGPU_SSH_CONFIG": str(tmp / "no_ssh_config")}


def _zgpu(env: dict, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "src.cli", *args], cwd=REPO, env=env, text=True,
                          capture_output=True, timeout=timeout)


def _project(tmp: Path) -> Path:
    proj = tmp / "proj"
    (proj / "data").mkdir(parents=True)
    (proj / "data" / "big.csv").write_text("x\n" * 10)
    (proj / ".env").write_text("SECRET=1\n")
    (proj / "train.py").write_text(
        "import os, pathlib\nout = pathlib.Path(os.environ['ZGPU_RUN_DIR'])\n"
        "print('training on', os.environ['ZGPU_JOB_ID'], 'data in', os.environ['ZGPU_DATA_DIR'])\n"
        "(out / 'model.txt').write_text('weights')\n")
    (proj / "pkg").mkdir()
    (proj / "pkg" / "util.py").write_text("X = 1\n")
    return proj


def _pushes(tmp: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((tmp / "kaggle_state").glob("*/v*/push.json"),
                                                       key=lambda p: int(p.parent.name[1:]))]


def test_kaggle_target_end_to_end_with_fake_cli():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _env(tmp)
        proj = _project(tmp)

        r = _zgpu(env, "status", "-t", "kaggle", "--json")
        assert r.returncode == 3 and json.loads(r.stdout)["target"]["kind"] == "kaggle", r.stdout + r.stderr

        r = _zgpu(env, "up", "-t", "kaggle", "--gpu", "T4", "--max-hours", "1")
        assert r.returncode == 0 and "ready as alice" in r.stdout and "alice/zgpu-proj" in r.stdout, r.stdout + r.stderr
        assert not _pushes(tmp), "up must not start anything on Kaggle"

        r = _zgpu(env, "push", "-t", "kaggle")
        assert r.returncode == 0 and "nothing uploaded now" in r.stdout, r.stdout + r.stderr

        r = _zgpu(env, "exec", "-t", "kaggle", "python train.py", "--name", "first", "--data", "kaggle:bob/cats")
        assert r.returncode == 0 and "training on" in r.stdout and "data in" in r.stdout, r.stdout + r.stderr
        assert "outputs downloaded" in r.stdout, r.stdout
        push = _pushes(tmp)[-1]
        meta, args = push["meta"], push["args"]
        assert meta["id"] == "alice/zgpu-proj" and meta["kernel_type"] == "script" and meta["is_private"] is True
        assert meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaT4"
        assert meta["dataset_sources"] == ["bob/cats"]
        assert args[args.index("-t") + 1] == "3600" and args[args.index("--accelerator") + 1] == "NvidiaTeslaT4"
        # the code bundle: project code only, never .env or data/
        src = (tmp / "kaggle_state" / "zgpu-proj" / "v1" / "src" / "zgpu_job.py").read_text()
        blob = re.search(r'CODE = "([A-Za-z0-9+/=]+)"', src).group(1)
        names = tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz").getnames()
        assert "train.py" in names and "pkg/util.py" in names
        assert ".env" not in names and not any(n.startswith("data") for n in names), names
        runs = list((proj / "runs" / "proj").glob("*first"))
        assert runs and (runs[0] / "model.txt").read_text() == "weights"
        assert (runs[0] / "job.rc").read_text().strip() == "0"

        r = _zgpu(env, "exec", "-t", "kaggle", "echo boom; exit 5")
        assert r.returncode == 5 and "boom" in r.stdout, r.stdout + r.stderr

        r = _zgpu(env, "exec", "-t", "kaggle", "--detach", "echo started; sleep 2; echo finished")
        assert r.returncode == 0 and "queued on Kaggle as version 3" in r.stdout, r.stdout + r.stderr
        st = json.loads(_zgpu(env, "status", "-t", "kaggle", "--json").stdout)
        assert st["runtime"]["state"] == "up" and st["runtime"]["gpu_quota"]["remaining"] == "28.50h", st
        assert st["jobs"][-1]["state"] in {"queued", "running"} and st["jobs"][0]["state"] == "done", st
        assert st["jobs"][1]["exit_code"] == 5
        r = _zgpu(env, "kill", "-t", "kaggle")
        assert r.returncode == 1 and "cannot stop" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "logs", "-t", "kaggle", "-f")
        assert r.returncode == 0 and "finished" in r.stdout, r.stdout + r.stderr
        r = _zgpu(env, "logs", "-t", "kaggle", "-n", "50")
        assert "started" in r.stdout and "finished" in r.stdout, r.stdout + r.stderr

        r = _zgpu(env, "sync", "-t", "kaggle", "--dest", str(tmp / "out"))
        assert r.returncode == 0 and any((tmp / "out").glob("*first/model.txt")), r.stdout + r.stderr

        r = _zgpu(env, "exec", "-t", "kaggle", "--detach", "sleep 3")
        assert r.returncode == 0, r.stdout + r.stderr
        r = _zgpu(env, "down", "-t", "kaggle")
        assert r.returncode == 0 and "cannot stop it" in r.stdout, r.stdout + r.stderr
        assert _zgpu(env, "status", "-t", "kaggle", "--json", "--offline").returncode == 3
        # the default target is still colab, untouched
        assert '"kaggle"' not in _zgpu(env, "status", "--json", "--offline").stdout


def test_kaggle_target_auto_up_cpu_and_errors():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        env = _env(tmp)
        _project(tmp)
        conf = tmp / "proj" / "config"
        conf.mkdir()
        (conf / "experiment.yaml").write_text("project: {name: demo}\nkaggle: {gpu: cpu, max_hours: 2, "
                                              "internet: false, datasets: [carol/birds]}\n")
        r = _zgpu(env, "exec", "-t", "kaggle", "python train.py")  # prepares the target by itself
        assert r.returncode == 0 and "not prepared yet" in r.stdout, r.stdout + r.stderr
        meta, args = _pushes(tmp)[-1]["meta"], _pushes(tmp)[-1]["args"]
        assert meta["id"] == "alice/zgpu-demo" and meta["enable_gpu"] is False and meta["machine_shape"] == ""
        assert meta["enable_internet"] is False and meta["dataset_sources"] == ["carol/birds"]
        assert "--accelerator" not in args and args[args.index("-t") + 1] == "7200"

        r = _zgpu(env, "up", "-t", "kaggle", "--max-hours", "13")
        assert r.returncode == 1 and "<= 12" in r.stdout, r.stdout
        r = _zgpu(env, "up", "-t", "kaggle", "--gpu", "TPU9")
        assert r.returncode == 1 and "Kaggle GPU must be one of" in r.stdout, r.stdout

        env2 = {**env, "ZGPU_FAKE_KAGGLE_PUSH_ERROR": "Phone verification is required to use GPU"}
        r = _zgpu(env2, "exec", "-t", "kaggle", "echo hi")
        assert r.returncode == 1 and "phone-verified" in r.stdout and "Phone verification" in r.stdout, r.stdout

        old = {**env, "ZGPU_FAKE_KAGGLE_VERSION": "1.6.17"}
        (tmp / "state").mkdir(exist_ok=True)
        r = _zgpu(old, "down", "-t", "kaggle")
        r = _zgpu(old, "up", "-t", "kaggle")
        assert r.returncode == 1 and "too old" in r.stdout, r.stdout

        (Path(env["ZGPU_HOME"]) / "kaggle.json").write_text(json.dumps({"username": "alice", "key": "bad"}))
        r = _zgpu(env, "up", "-t", "kaggle")
        assert r.returncode == 1 and "did not accept your token" in r.stdout, r.stdout


def test_kaggle_helpers():
    assert kt.parse_status('alice/x/3 has status "KernelWorkerStatus.RUNNING"') == ("running", None)
    assert kt.parse_status('alice/x has status "complete"') == ("done", None)
    assert kt.parse_status('a/x has status "KernelWorkerStatus.ERROR"\nFailure message: "OOM"') == ("failed", "OOM")
    assert kt.parse_status('a/x has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"')[0] == "cancelled"
    assert kt.parse_status("404 Not Found") == (None, None)
    assert kt.parse_log(json.dumps([{"data": "a\n"}, {"data": "b\n"}])) == "a\nb\n"
    assert kt.parse_log("plain\n") == "plain\n"
    assert kt.parse_source("owner/slug") == ("dataset_sources", "owner/slug")
    assert kt.parse_source("https://www.kaggle.com/datasets/o/s?x=1") == ("dataset_sources", "o/s")
    assert kt.parse_source("kaggle-comp:titanic") == ("competition_sources", "titanic")
    assert kt.parse_source("https://www.kaggle.com/competitions/titanic/data") == ("competition_sources", "titanic")
    assert kt.parse_source("model:google/gemma/pytorch/2b/1") == ("model_sources", "google/gemma/pytorch/2b/1")
    assert kt.kernel_slug("My_Project.v2") == "zgpu-my-project-v2"
    try:
        kt.parse_source("not a source")
        raise AssertionError("should fail")
    except kt.ColabError:
        pass


def test_kaggle_runner_stops_at_its_time_limit_and_rejects_unsafe_bundles():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("run.sh")
            body = b"echo begin; sleep 120; echo never\n"
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
        job = {"job": "j1", "command": "bash run.sh", "cwd": "", "project": "p", "started_at": "now",
               "gpu": None, "limit_seconds": 30}
        script = tmp / "zgpu_job.py"
        script.write_text(kt.build_runner(job, buf.getvalue()).replace("max(30, JOB", "max(1, JOB")
                          .replace("signal.SIGTERM, 60", "signal.SIGTERM, 1"))
        script.write_text(script.read_text().replace('"limit_seconds": 30', '"limit_seconds": 2'))
        t0 = time.time()
        p = subprocess.run([sys.executable, str(script)], env={**os.environ, "ZGPU_FAKE_KAGGLE_ROOT": str(tmp / "k")},
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 0 and time.time() - t0 < 30, p.stdout + p.stderr
        assert (tmp / "k" / "working" / "job.rc").read_text().strip() == "124"
        assert "begin" in p.stdout and "never" not in p.stdout and "time limit" in p.stdout

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("../evil.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        script.write_text(kt.build_runner(job, buf.getvalue()))
        p = subprocess.run([sys.executable, str(script)], env={**os.environ, "ZGPU_FAKE_KAGGLE_ROOT": str(tmp / "k2")},
                           capture_output=True, text=True, timeout=60)
        assert p.returncode != 0 and "unsafe path" in p.stderr + p.stdout
        assert not (tmp / "evil.txt").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
