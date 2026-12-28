"""`zgpu update`: version compare, the cached notice, a GitHub-style install check and a real
clone update against a local git "remote". No network needed."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src import __version__, updater as U  # noqa: E402

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, env={**os.environ, **GIT_ENV}, text=True,
                       capture_output=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.strip()


def test_version_is_single_sourced_and_compares():
    text = (REPO / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in text and 'attr = "zgpu.__version__"' in text
    assert U.parse_version("0.10.0") > U.parse_version("0.9.9") > U.parse_version("0.2")
    assert U.parse_version("v1.0.0") == (1, 0, 0)
    assert U.github_slug("https://github.com/joshungpv/Zero-gpu-trainer") == "joshungpv/Zero-gpu-trainer"
    assert U.github_slug("git@github.com:joshungpv/Zero-gpu-trainer.git") == "joshungpv/Zero-gpu-trainer"
    assert U.github_slug("file:///tmp/x.git") is None


def test_notice_uses_cache_only_and_can_be_turned_off(monkeypatch=None):
    with tempfile.TemporaryDirectory() as d:
        old = {k: os.environ.get(k) for k in ("ZGPU_UPDATE_DIR", "ZGPU_NO_UPDATE_CHECK", "CI")}
        os.environ["ZGPU_UPDATE_DIR"] = d
        os.environ.pop("ZGPU_NO_UPDATE_CHECK", None)
        os.environ.pop("CI", None)
        spawned = []
        real_spawn = U._spawn_refresh
        U._spawn_refresh = lambda: spawned.append(1)
        try:
            cur = U._current_commit("clone") or "a" * 40
            cache = {"method": "clone", "update_available": True, "installed_commit": cur,
                     "installed_version": __version__, "latest_commit": "b" * 40, "latest_version": "9.9.9",
                     "checked_at": 1_000_000}
            U._write_json(U.cache_path(), cache)
            out = io.StringIO()
            # fresh cache: notice printed, no background check started
            msg = U.maybe_notify(out, interactive=True, now=1_000_000 + 60)
            assert msg and "9.9.9" in out.getvalue() and "zgpu update" in msg and not spawned
            # day-old cache: notice + one background check, marked so others don't spawn again
            U.maybe_notify(io.StringIO(), interactive=True, now=1_000_000 + U.CHECK_EVERY_S + 1)
            U.maybe_notify(io.StringIO(), interactive=True, now=1_000_000 + U.CHECK_EVERY_S + 2)
            assert spawned == [1]
            # not a terminal (agents, CI, pipes): silent, nothing started
            assert U.maybe_notify(io.StringIO(), interactive=False) is None
            # turned off
            U.set_notices(False)
            assert U.maybe_notify(io.StringIO(), interactive=True) is None
            U.set_notices(True)
            os.environ["ZGPU_NO_UPDATE_CHECK"] = "1"
            assert U.maybe_notify(io.StringIO(), interactive=True) is None
            os.environ.pop("ZGPU_NO_UPDATE_CHECK")
            # a broken cache never breaks a command
            U.cache_path().write_text("{not json")
            assert U.maybe_notify(io.StringIO(), interactive=True, now=0) is None
            # already on the latest commit: no notice
            assert U.notice_text({**cache, "latest_commit": cur}, cur) is None
        finally:
            U._spawn_refresh = real_spawn
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_check_for_a_github_install_compares_commits():
    real = (U.detect_install, U.remote_head, U.remote_version)
    try:
        U.detect_install = lambda: U.InstallInfo("git", version="0.2.0", commit="a" * 40, ref="main",
                                                 url="https://github.com/joshungpv/Zero-gpu-trainer",
                                                 installer="uv")
        U.remote_version = lambda url, ref, timeout=0: "0.3.0"
        U.remote_head = lambda url, ref, timeout=0: "b" * 40
        res = U.check()
        assert res["update_available"] and res["latest_version"] == "0.3.0" and not res["error"]
        U.remote_head = lambda url, ref, timeout=0: "a" * 40
        U.remote_version = lambda url, ref, timeout=0: "0.2.0"
        assert not U.check()["update_available"]
        U.remote_head = lambda url, ref, timeout=0: None  # offline
        res = U.check()
        assert res["error"] and not res["update_available"]
    finally:
        U.detect_install, U.remote_head, U.remote_version = real


def test_update_a_clone_pulls_and_refuses_local_changes():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        seed = tmp / "seed"
        seed.mkdir()
        files = git(REPO, "ls-files", "-co", "--exclude-standard").splitlines()
        for rel in files:
            src = REPO / rel
            if src.is_file():
                (seed / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, seed / rel)
        git(seed, "init", "-q", "-b", "main")
        git(seed, "add", "-A")
        git(seed, "commit", "-qm", "v1")
        git(tmp, "clone", "-q", "--bare", str(seed), "origin.git")
        git(tmp, "clone", "-q", str(tmp / "origin.git"), "work")
        work = tmp / "work"
        env = {**os.environ, **GIT_ENV, "ZGPU_UPDATE_DIR": str(tmp / "cache"), "ZGPU_IN_SMOKE": "1"}
        env.pop("ZGPU_WORKSPACE", None)

        def zgpu(*args):
            return subprocess.run([sys.executable, "-m", "src.cli", "update", *args], cwd=work, env=env,
                                  text=True, capture_output=True, timeout=120)

        r = zgpu("--check")
        assert r.returncode == 0 and "Up to date" in r.stdout, r.stdout + r.stderr

        init = seed / "src" / "__init__.py"
        init.write_text(init.read_text().replace(f'"{__version__}"', '"99.0.0"'))
        git(seed, "commit", "-qam", "release 99")
        git(seed, "push", "-q", str(tmp / "origin.git"), "main")

        r = zgpu("--check", "--json")
        res = json.loads(r.stdout)
        assert r.returncode == 3 and res["update_available"] and res["latest_version"] == "99.0.0", r.stdout
        assert res["method"] == "clone" and res["behind"] == 1

        # a user's edit to a tracked file: nothing is pulled
        cfg = work / "config" / "experiment.yaml"
        cfg.write_text(cfg.read_text() + "\n# my edit\n")
        r = zgpu()
        assert r.returncode == 1 and "local changes" in r.stdout and "git stash" in r.stdout, r.stdout
        assert "my edit" in cfg.read_text() and "99.0.0" not in (work / "src" / "__init__.py").read_text()
        git(work, "checkout", "--", "config/experiment.yaml")

        r = zgpu()
        assert r.returncode == 0, r.stdout + r.stderr
        assert f"Updated zgpu {__version__}" in r.stdout and "-> 99.0.0" in r.stdout, r.stdout
        assert "release 99" in r.stdout
        r = zgpu("--check")
        assert r.returncode == 0 and "Up to date" in r.stdout, r.stdout + r.stderr
        r = zgpu("--ref", "dev")
        assert r.returncode == 1 and "git -C" in r.stdout
