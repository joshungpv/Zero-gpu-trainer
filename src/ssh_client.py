"""SSH compute backend: run the same zgpu job on any machine you can reach with SSH.

Works with a rented GPU VM (RunPod, Vast.ai, Lambda, a cloud VM...) or your own server.
zgpu only needs an SSH address and a key; it does not talk to the provider's API.

How a job runs:
  1. connect (key auth only, BatchMode, no password prompts) and read the remote $HOME
  2. one-time env under ssh.workdir: a venv (--system-site-packages, so a preinstalled
     torch is reused) or the system python when ssh.venv is false
  3. upload the code bundle (scp), start the job detached (setsid + nohup + `timeout`),
     so it survives a dropped connection and is hard-capped by ssh.max_runtime_hours
     on the remote side as well
  4. follow the job log; if the connection drops, reconnect and resume the log
  5. after every finished trial, copy the state folder (Optuna DB, best model, metrics)
     back to a local mirror with rsync (or scp), optionally also rclone it to Drive on the VM
  6. stop = kill the remote job. The machine itself keeps running and BILLING until you
     stop it at your provider. zgpu says so every time.

State lives on the VM disk under <workdir>/state/<project>; a re-run resumes the Optuna
study from there, or from the local mirror when the VM is a fresh one.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Callable

from .colab_client import ColabClient, ColabError

BILLING_WARNING = ("The machine {host} is still running and billing until you stop it at your provider "
                   "(RunPod / Vast.ai / Lambda / cloud console). zgpu only stopped the job.")
TRIAL_DONE_RE = re.compile(r"Trial \d+ (finished|pruned|failed)")
JOB_DIR = "jobs"


class SshClient(ColabClient):
    """Same interface as the Colab clients, for a machine reachable by SSH."""

    persistent = True  # zgpu does not create or destroy the machine

    def __init__(self, cfg: dict):
        s = cfg["ssh"]
        super().__init__(session=str(s.get("host")), gpu=None)
        self.cfg = cfg
        self.host, self.user = s.get("host"), s.get("user")
        # None = let ~/.ssh/config (Host alias) or ssh's default decide
        self.port = int(s["port"]) if s.get("port") else None
        self.key_path = os.path.expanduser(s["key_path"]) if s.get("key_path") else None
        self.workdir_raw = str(s.get("workdir") or "~/zgpu")
        self.python_raw = str(s.get("python") or "python3")
        self.use_venv = bool(s.get("venv", True))
        self.sync_back = str(s.get("sync_back") or "auto")
        self.rclone_remote = s.get("rclone_remote")
        self.extra_options = [str(o) for o in (s.get("options") or [])]
        self.reconnects = int(s.get("reconnects", 5))
        self.ssh_bin = shutil.which(os.environ.get("ZGPU_SSH_BIN", "ssh"))
        self.scp_bin = shutil.which(os.environ.get("ZGPU_SCP_BIN", "scp"))
        self.rsync_bin = shutil.which(os.environ.get("ZGPU_RSYNC_BIN", "rsync"))
        if not self.host:
            raise ColabError("ssh.host is not set. Put the machine's address in config (ssh.host, ssh.user, "
                             "ssh.port, ssh.key_path) or pass --host.")
        if not self.ssh_bin or not self.scp_bin:
            raise ColabError("ssh/scp not found on this machine (install OpenSSH client).")
        self.home: str | None = None
        self.env_ready = False
        self.tmp_dir = "/tmp/zgpu"
        self.kaggle_path = "~/.kaggle/kaggle.json"
        self._last_sync = 0.0

    # ------------------------------------------------------------ plumbing
    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else str(self.host)

    def _opts(self) -> list[str]:
        opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=4", "-o", "StrictHostKeyChecking=accept-new"]
        if self.key_path:
            opts += ["-i", self.key_path, "-o", "IdentitiesOnly=yes"]
        for o in self.extra_options:
            opts += ["-o", o]
        return opts

    def ssh_cmd(self) -> list[str]:
        return [self.ssh_bin, *self._port("-p"), *self._opts()]

    def _port(self, flag: str) -> list[str]:
        return [flag, str(self.port)] if self.port else []

    @property
    def address(self) -> str:
        return f"{self.target}:{self.port}" if self.port else self.target

    def _remote(self, script: str) -> list[str]:
        return [*self.ssh_cmd(), self.target, "bash -c " + shlex.quote(script)]

    @property
    def workdir(self) -> str:
        return self.resolve(self.workdir_raw)

    def resolve(self, path: str) -> str:
        """Expand a leading ~ with the remote $HOME (read on connect)."""
        if path == "~" or path.startswith("~/"):
            if not self.home:
                raise ColabError("Not connected yet (remote $HOME unknown)")
            return self.home + path[1:]
        return path

    @property
    def bin_dir(self) -> str:
        return f"{self.workdir}/venv/bin" if self.use_venv else f"{self.workdir}/bin"

    def _prefix(self) -> str:
        return f"export PATH={shlex.quote(self.bin_dir)}:$PATH PYTHONUNBUFFERED=1; " if self.env_ready else ""

    def _capture(self, script: str, timeout: float = 120) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(self._remote(script), text=True, capture_output=True,
                                  stdin=subprocess.DEVNULL, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ColabError(f"SSH to {self.target} timed out") from exc

    # ------------------------------------------------------------ interface
    def connect(self) -> None:
        r = self._capture('echo "ZGPU_HOME=$HOME"', timeout=60)
        m = re.search(r"ZGPU_HOME=(\S+)", r.stdout or "")
        if r.returncode != 0 or not m:
            msg = (r.stderr or r.stdout or "").strip().splitlines()
            port = f"-p {self.port} " if self.port else ""
            raise ColabError(f"Cannot SSH to {self.address}. {msg[-1] if msg else ''}\n"
                             "Check the host / user / port / key (ssh.* in config, or the Host entry in ~/.ssh/config), "
                             f"that the machine is running, and try `ssh {port}{self.target}` yourself (key auth only).")
        self.home = m.group(1)
        self.tmp_dir = f"{self.workdir}/tmp"
        self.kaggle_path = f"{self.home}/.kaggle/kaggle.json"

    def exists(self) -> bool:
        try:
            return self._capture("true", timeout=30).returncode == 0
        except ColabError:
            return False

    def ensure_session(self) -> None:
        if self.home is None:
            self.connect()
        r = self._capture("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1",
                          timeout=60)
        self.gpu = (r.stdout or "").strip() or None
        print(f"[ssh] connected to {self.target} · {self.gpu or 'no NVIDIA GPU found (CPU)'}", flush=True)
        self.ensure_env()

    def ensure_env(self) -> None:
        if self.env_ready:
            return
        q = shlex.quote
        wd, py = q(self.workdir), q(self.python_raw)
        if self.use_venv:
            script = (f"mkdir -p {wd}/tmp {wd}/{JOB_DIR} && cd {wd} && "
                      f"if [ ! -x venv/bin/python ]; then {py} -m venv --system-site-packages venv "
                      f"|| {{ echo 'ZGPU_VENV_FAILED'; exit 3; }}; fi && venv/bin/python -V")
        else:
            # a wrapper, not a symlink: a symlinked venv/conda python would lose its environment
            script = (f"mkdir -p {wd}/tmp {wd}/{JOB_DIR} {wd}/bin && p=\"$(command -v {py})\" && "
                      f"[ -n \"$p\" ] && printf '#!/bin/sh\\nexec %s \"$@\"\\n' \"$p\" > {wd}/bin/python && "
                      f"chmod +x {wd}/bin/python && {wd}/bin/python -V")
        r = self._capture(script, timeout=300)
        if r.returncode != 0:
            hint = (" (python venv module missing: install python3-venv, or set ssh.venv: false)"
                    if "ZGPU_VENV_FAILED" in (r.stdout or "") else "")
            raise ColabError(f"Could not prepare Python on {self.target}{hint}: "
                             f"{(r.stderr or r.stdout or '').strip()[-400:]}")
        version = (r.stdout or r.stderr or "").strip().splitlines()[-1:]
        m = re.search(r"Python (\d+)\.(\d+)", version[0] if version else "")
        if m and (int(m.group(1)), int(m.group(2))) < (3, 10):
            raise ColabError(f"{version[0]} on {self.target}; zgpu needs Python >= 3.10 (set ssh.python)")
        self.env_ready = True
        # base deps for profiling/fetching; the job script installs the rest
        from .colab_client import runtime_requirements

        reqs = " ".join(q(x) for x in runtime_requirements())
        if not os.environ.get("ZGPU_SKIP_PIP"):
            self.run_shell(f"python -m pip install -q --disable-pip-version-check {reqs} 2>&1 | tail -n 2", timeout_s=1800)

    def status(self) -> str:
        if self.home is None:
            try:
                self.connect()
            except ColabError as exc:
                return f"ssh {self.target}: unreachable ({str(exc).splitlines()[0][:80]})"
        jd = f"{self.workdir}/{JOB_DIR}"
        r = self._capture(
            f"g=$(nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader 2>/dev/null | head -n1); "
            f"if [ -f {shlex.quote(jd)}/job.pid ] && kill -0 $(cat {shlex.quote(jd)}/job.pid) 2>/dev/null; "
            f"then j=running; elif [ -f {shlex.quote(jd)}/job.rc ]; then j=\"finished (exit $(cat {shlex.quote(jd)}/job.rc))\"; "
            f"else j=none; fi; echo \"ssh {self.target} · ${{g:-CPU}} · job: $j\"", timeout=60)
        return (r.stdout or "").strip() or f"ssh {self.target}: reachable"

    def sessions(self) -> str:
        return self.status()

    def upload(self, local: Path, remote: str) -> None:
        remote = self.resolve(remote)
        self._capture(f"mkdir -p {shlex.quote(str(Path(remote).parent))}", timeout=60)
        cmd = [self.scp_bin, "-q", *self._port("-P"), *self._opts(), str(local), f"{self.target}:{remote}"]
        r = subprocess.run(cmd, text=True, capture_output=True, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise ColabError(f"scp to {self.target}:{remote} failed: {(r.stderr or '').strip()[-300:]}")

    def data_path(self, ref: str) -> str:
        """--drive / data.drive_path on this backend = a folder on the remote machine.
        Absolute or ~ paths are used as given; 'name' or 'MyDrive/name' -> <workdir>/data/name."""
        raw = ref.strip()
        if raw.startswith("/") or raw.startswith("~"):
            return self.resolve(raw)
        for prefix in ("MyDrive/", "My Drive/"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):]
        return f"{self.workdir}/data/{raw.strip('/')}"

    def mount_drive(self) -> None:  # no Drive on a rented machine
        return None

    def stop(self) -> None:
        """Kill the remote zgpu job (whole process group). The machine keeps running."""
        if self.home is not None or self.exists():
            if self.home is None:
                self.connect()
            jd = shlex.quote(f"{self.workdir}/{JOB_DIR}")
            # job.sh is a session leader (setsid); `timeout` moves the job into its own process
            # group, so kill the whole session, not just the group.
            self._capture(f"if [ -f {jd}/job.pid ]; then p=$(cat {jd}/job.pid); "
                          f"pkill -TERM -s $p 2>/dev/null; kill -TERM -- -$p 2>/dev/null; sleep 3; "
                          f"pkill -KILL -s $p 2>/dev/null; kill -KILL -- -$p 2>/dev/null; rm -f {jd}/job.pid; fi; true",
                          timeout=60)
        print("[ssh] " + BILLING_WARNING.format(host=self.target), flush=True)

    def run_shell(self, cmd: str, timeout_s: int | None = None,
                  on_line: Callable[[str], None] | None = None) -> int:
        p = subprocess.Popen(self._remote(self._prefix() + cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, text=True, bufsize=1)
        assert p.stdout is not None
        start = time.time()
        for line in p.stdout:
            (on_line or (lambda s: print(s, end="", flush=True)))(line)
            if timeout_s and time.time() - start > timeout_s:
                p.kill()
                return 124
        try:
            return p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            return 124

    # ------------------------------------------------------------ jobs
    def apply_paths(self, cfg: dict) -> dict:
        """Point the run paths at the remote disk. Call after connect()."""
        project = cfg["project"]["name"]
        wd = self.workdir
        data = self.data_path(str(cfg["data"]["drive_path"]))
        cfg["data"]["drive_path"] = data
        cfg["paths"].update(drive_root=f"{wd}/state/{project}", local_data=data,
                            local_work=f"{wd}/work/{project}", remote_code=f"{wd}/code")
        hours = float(cfg["ssh"]["max_runtime_hours"])
        budget = int(hours * 60 * 0.85)  # leave room for setup + final eval inside the hard cap
        if not cfg["tuning"].get("timeout_minutes") or cfg["tuning"]["timeout_minutes"] > budget:
            cfg["tuning"]["timeout_minutes"] = max(budget, 1)
        return cfg

    def job_script(self, job: str, timeout_s: int) -> tuple[str, str]:
        """Wrap the job: torch/ultralytics if needed, rclone loop, hard timeout, exit code file."""
        q = shlex.quote
        lines = ["set -uo pipefail", f"export PATH={q(self.bin_dir)}:$PATH PYTHONUNBUFFERED=1"]
        if self.cfg["model"].get("template") == "image" and not os.environ.get("ZGPU_SKIP_PIP"):
            lines.append("python -c 'import torch, torchvision' 2>/dev/null || "
                         "python -m pip install -q --disable-pip-version-check torch torchvision 2>&1 | tail -n 2")
        root = self.cfg["paths"]["drive_root"]
        if self.rclone_remote:
            dst = q(str(self.rclone_remote))
            lines.append(f"( while sleep 120; do rclone copy {q(root)} {dst} --quiet || true; done ) &")
            lines.append("RCLONE_LOOP=$!")
        inner = q(f"{self.workdir}/{JOB_DIR}/inner.sh")
        lines.append(f"timeout --signal=TERM --kill-after=120 {int(timeout_s)} bash {inner}")
        lines.append("rc=$?")
        lines.append("[ $rc -eq 124 ] && echo '[zgpu] remote job hit ssh.max_runtime_hours, killed'")
        if self.rclone_remote:
            lines.append("kill $RCLONE_LOOP 2>/dev/null || true")
            lines.append(f"rclone copy {q(root)} {q(str(self.rclone_remote))} --quiet "
                         "&& echo '[zgpu] state copied with rclone' || echo '[zgpu] rclone copy failed'")
        lines.append(f"echo $rc > {q(self.workdir + '/' + JOB_DIR + '/job.rc')}")
        lines.append("exit $rc")
        return job + "\n", "\n".join(lines) + "\n"

    def run_job(self, job: str, timeout_s: int, on_line: Callable[[str], None] | None = None,
                on_trial: Callable[[], None] | None = None) -> int:
        """Start `job` detached on the VM and follow its log until it ends (reconnecting if needed)."""
        q = shlex.quote
        jd = f"{self.workdir}/{JOB_DIR}"
        inner, outer = self.job_script(job, timeout_s)
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("inner.sh", inner), ("job.sh", outer)):
                f = Path(tmp) / name
                f.write_text(text, encoding="utf-8")
                self.upload(f, f"{jd}/{name}")
        start = (f"cd {q(jd)} && if [ -f job.pid ] && kill -0 $(cat job.pid) 2>/dev/null; then "
                 f"echo 'ZGPU_BUSY'; exit 9; fi; rm -f job.rc job.log; "
                 f"setsid nohup bash job.sh > job.log 2>&1 < /dev/null & echo $! > job.pid; echo ZGPU_STARTED")
        r = self._capture(start, timeout=60)
        if "ZGPU_BUSY" in (r.stdout or ""):
            raise ColabError(f"A zgpu job is already running on {self.target}. "
                             "Watch it with `zgpu watch`, or stop it with `zgpu remote stop`.")
        if r.returncode != 0 or "ZGPU_STARTED" not in (r.stdout or ""):
            raise ColabError(f"Could not start the job on {self.target}: {(r.stderr or '').strip()[-300:]}")
        print(f"[ssh] job started on {self.target} (log: {jd}/job.log, hard cap {timeout_s // 60} min)", flush=True)
        return self.follow(on_line, on_trial, deadline=time.time() + timeout_s + 600)

    def follow(self, on_line: Callable[[str], None] | None = None, on_trial: Callable[[], None] | None = None,
               deadline: float | None = None) -> int:
        q = shlex.quote
        jd = q(f"{self.workdir}/{JOB_DIR}")
        seen, failures = 0, 0
        # The job runs detached, so a dropped connection only interrupts this view of it.
        emit = on_line or (lambda s: print(s, end="", flush=True))
        while True:
            follow = (f"cd {jd} && while [ ! -f job.log ]; do sleep 1; done; "
                      f"if [ -f job.pid ]; then tail -n +{seen + 1} -F --pid=$(cat job.pid) job.log 2>/dev/null; "
                      f"else tail -n +{seen + 1} job.log; fi")
            p = subprocess.Popen(self._remote(follow), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 stdin=subprocess.DEVNULL, text=True, bufsize=1)
            assert p.stdout is not None
            for line in p.stdout:
                seen += 1
                emit(line)
                if on_trial and TRIAL_DONE_RE.search(line):
                    on_trial()
                if deadline and time.time() > deadline:
                    p.kill()
                    self.stop()
                    return 124
            p.wait()
            rc = self._capture(f"cat {jd}/job.rc 2>/dev/null; "
                               f"if [ -f {jd}/job.pid ] && kill -0 $(cat {jd}/job.pid) 2>/dev/null; then echo RUNNING; fi",
                               timeout=60) if self.exists() else None
            out = (rc.stdout if rc else "") or ""
            if rc is not None and "RUNNING" not in out and out.strip().splitlines():
                try:
                    return int(out.strip().splitlines()[0])
                except ValueError:
                    pass
            if rc is not None and "RUNNING" in out:
                time.sleep(5)  # tail ended early (log rotated, no --pid support); keep following
                continue
            if rc is not None:  # reachable, job gone, no exit code: it was killed
                return 137
            failures += 1
            if failures > self.reconnects:
                raise ColabError(f"Lost the connection to {self.target}. The job keeps running there; "
                                 "follow it again with `zgpu watch` / `zgpu remote status`.")
            wait = min(60, 5 * failures)
            emit(f"[ssh] connection lost, reconnecting in {wait}s ({failures}/{self.reconnects})\n")
            time.sleep(wait)

    # ------------------------------------------------------------ state copy
    def mirror_dir(self, cfg: dict) -> Path:
        from .config import STATE_DIR

        base = Path(os.path.expanduser(str(cfg["ssh"].get("local_mirror") or "runs")))
        return (base if base.is_absolute() else STATE_DIR / base) / cfg["project"]["name"]

    def pull_state(self, cfg: dict, throttle_s: float = 0) -> Path | None:
        """Copy <workdir>/state/<project> (Optuna DB, best model, metrics) to the local mirror."""
        if self.sync_back == "none":
            return None
        if throttle_s and time.time() - self._last_sync < throttle_s:
            return None
        self._last_sync = time.time()
        return self.pull(cfg["paths"]["drive_root"], self.mirror_dir(cfg))

    def pull(self, remote: str, dest: Path) -> Path | None:
        """Copy a remote folder into a local one (rsync, else tar + scp). Never deletes local files."""
        remote = remote.rstrip("/")
        dest.mkdir(parents=True, exist_ok=True)
        if self.sync_back in {"auto", "rsync"} and self.rsync_bin:
            rsh = " ".join(shlex.quote(x) for x in self.ssh_cmd())
            r = subprocess.run([self.rsync_bin, "-az", "--partial", "-e", rsh, f"{self.target}:{remote}/", f"{dest}/"],
                               text=True, capture_output=True, stdin=subprocess.DEVNULL)
            if r.returncode == 0:
                return dest
            if self.sync_back == "rsync":
                print(f"[ssh] rsync failed: {(r.stderr or '').strip()[-200:]}", flush=True)
                return None
        # scp fallback: tar on the VM, copy one file, unpack locally
        q = shlex.quote
        tarball = f"{self.workdir}/tmp/state.tar.gz"
        r = self._capture(f"mkdir -p {q(self.workdir + '/tmp')} && [ -d {q(remote)} ] && "
                          f"tar -czf {q(tarball)} -C {q(remote)} .", timeout=1800)
        if r.returncode != 0:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            local_tar = Path(tmp) / "state.tar.gz"
            r = subprocess.run([self.scp_bin, "-q", *self._port("-P"), *self._opts(),
                                f"{self.target}:{tarball}", str(local_tar)], capture_output=True, text=True,
                               stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                print(f"[ssh] scp of state failed: {(r.stderr or '').strip()[-200:]}", flush=True)
                return None
            with tarfile.open(local_tar) as tf:
                for m in tf.getmembers():
                    if m.issym() or m.islnk() or not (dest / m.name).resolve().is_relative_to(dest.resolve()):
                        raise ColabError(f"Unsafe entry in state archive: {m.name}")
                tf.extractall(dest)
        return dest

    def push_state(self, cfg: dict) -> bool:
        """Fresh VM? Send the local mirror's Optuna DB + best model so tuning resumes. Never overwrites."""
        src = self.mirror_dir(cfg)
        parts = [p for p in ("optuna", "best") if (src / p).exists()]
        if not parts:
            return False
        q = shlex.quote
        remote = cfg["paths"]["drive_root"]
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "resume.tar.gz"
            with tarfile.open(bundle, "w:gz") as tar:
                for p in parts:
                    tar.add(src / p, arcname=p)
            remote_tar = f"{self.workdir}/tmp/resume.tar.gz"
            self.upload(bundle, remote_tar)
        r = self._capture(f"mkdir -p {q(remote)} && tar -xzf {q(remote_tar)} -C {q(remote)} --skip-old-files "
                          f"&& rm -f {q(remote_tar)}", timeout=600)
        return r.returncode == 0
