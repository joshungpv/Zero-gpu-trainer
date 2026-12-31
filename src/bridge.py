"""One command set for coding agents, many places to run: Colab or your SSH machines.

The agent (Claude Code, agy...) writes its own code. zgpu only makes the GPU quick to use.
Every command takes --target (default: config `bridge.target`, else colab):
  colab            a Google Colab runtime; code and outputs live on Google Drive
  kaggle           Kaggle's free GPU, one batch run per exec (see kaggle_target.py)
  gpu0, gpu1, ...  a Host from ~/.ssh/config (or `targets:` in config); code and outputs live
                   on that machine under <workdir>/projects/<project>/, `zgpu sync` copies outputs back
  colab@NAME, kaggle@NAME   the same, with the account saved as profile NAME (see profiles.py)
Several targets at once: `zgpu fan ...` (fleet.py).
New platforms are added as another Target adapter; the commands stay the same.

  zgpu up [--gpu T4] [--max-hours 3]   start ONE runtime, mount Drive ONCE, keep it for the session
  zgpu push [--delete]                 copy this project's code to MyDrive/zgpu/<project>/code
  zgpu exec "python train.py" [--detach] [--push]
                                       run in that code folder on the runtime; output + files the
                                       command writes to $ZGPU_RUN_DIR land in MyDrive/zgpu/<project>/runs/<job>/
  zgpu logs [JOB] [-f]                 show / follow a job's log
  zgpu kill [JOB]                      stop a job
  zgpu status [--json]                 runtime, time left, jobs (exit 0 = runtime up, 3 = no runtime)
  zgpu down                            stop the runtime (also done automatically at the --max-hours cap)
  zgpu sync                            ssh targets: copy <project>/runs/ back to ./runs/<project>/

Session state (runtime name, deadline, jobs) is kept in ~/.zgpu/sessions/<session>.json so every
command, from any terminal, talks to the same runtime. Nothing secret is stored there.

A runtime from `zgpu up` keeps using Colab quota until `zgpu down` or the cap. The cap is enforced
three ways: a small local watchdog process, a check at the start of every zgpu command, and a timer
on the VM that kills running jobs (and asks Colab to release the runtime, best effort).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from .colab_client import ColabClient, ColabError, make_client

EXIT_NO_RUNTIME = 3
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
ALWAYS_SKIP = re.compile(
    r"(^|/)(\.git|\.zgpu|__pycache__|\.venv|venv|node_modules|\.ipynb_checkpoints|\.pytest_cache|\.mypy_cache)(/|$)"
    r"|(^|/)(\.env[^/]*|credentials\.json|token\.json|client_secret[^/]*\.json|kaggle\.json|[^/]*\.pem|id_rsa[^/]*|"
    r"id_ed25519[^/]*|id_ecdsa[^/]*|[^/]*\.token)$")
DEFAULT_SKIP_DIRS = {"data", "runs", "outputs", "artifacts", "wandb", "mlruns", "lightning_logs", "build", "dist"}


# ------------------------------------------------------------------ paths & state
def drive_mount() -> str:
    return os.environ.get("ZGPU_DRIVE_MOUNT", "/content/drive")


def vm_tmp() -> str:
    return os.environ.get("ZGPU_REMOTE_TMP", "/content")


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-").lower() or "project"


def project_name(cfg: dict, workspace: Path, explicit: str | None = None) -> str:
    """--project, else project.name of a zgpu workspace config, else the folder name."""
    if explicit:
        return slug(explicit)
    if (workspace / "config" / "experiment.yaml").is_file() and cfg.get("project", {}).get("name"):
        return slug(cfg["project"]["name"])
    return slug(workspace.name)


def project_dirs(project: str) -> dict[str, str]:
    root = f"{drive_mount()}/MyDrive/zgpu/{project}"
    return {"root": root, "code": f"{root}/code", "runs": f"{root}/runs", "data": f"{root}/data",
            "drive_path": f"MyDrive/zgpu/{project}"}


def _sessions_dir() -> Path:
    from .auth import zgpu_home

    d = zgpu_home() / "sessions"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def state_path(session: str) -> Path:
    return _sessions_dir() / f"{slug(session)}.json"


def load_session(session: str) -> dict:
    p = state_path(session)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_session(session: str, st: dict) -> None:
    p = state_path(session)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def minutes_left(st: dict) -> float | None:
    if not st.get("deadline"):
        return None
    return round((datetime.fromisoformat(st["deadline"]) - _now()).total_seconds() / 60, 1)


def session_name(cfg: dict, explicit: str | None = None) -> str:
    return explicit or cfg["colab"].get("session") or "zgpu"


def list_project_files(root: Path, max_mb: float) -> tuple[list[Path], list[str]]:
    """Files of a project to send: git-tracked + untracked (.gitignore respected), never secrets."""
    try:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
                           capture_output=True, text=True, timeout=60)
        names = [n for n in r.stdout.split("\0") if n] if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        names = None
    if names is None:  # not a git repo: walk, skipping the usual heavy/output folders
        names = []
        for dirpath, dirnames, filenames in os.walk(root):
            rel = Path(dirpath).relative_to(root)
            dirnames[:] = [d for d in dirnames if not (rel == Path(".") and d in DEFAULT_SKIP_DIRS)
                           and not ALWAYS_SKIP.search(str(rel / d))]
            names += [str(rel / f) if str(rel) != "." else f for f in filenames]
    files, skipped = [], []
    for n in sorted(set(names)):
        p = root / n
        if ALWAYS_SKIP.search(n) or not p.is_file() or p.is_symlink():
            continue
        if p.stat().st_size > max_mb * 1e6:
            skipped.append(f"{n} ({p.stat().st_size / 1e6:.0f} MB)")
            continue
        files.append(p)
    return files, skipped


# ------------------------------------------------------------------ targets (adapters)
class ColabTarget:
    """Google Colab runtime via the official Colab CLI; Drive mounted at /content/drive."""

    kind = "colab"
    stops_machine = True

    def __init__(self, cfg: dict, profile: str | None = None):
        self.cfg, self.profile = cfg, profile
        self.name = f"colab@{profile}" if profile else "colab"
        self.session = session_name(cfg) + (f"-{profile}" if profile else "")

    def client(self, gpu) -> ColabClient:
        return make_client(self.cfg, session=self.session, gpu=gpu, profile=self.profile)

    def connect(self, client: ColabClient, st: dict) -> None:
        return None

    def start(self, client: ColabClient) -> str | None:
        client.ensure_session()
        return client.gpu

    def alive(self, client: ColabClient) -> bool:
        if self.cfg["colab"]["backend"] == "local":
            return True
        try:
            return client.exists()
        except ColabError:
            return False

    def root(self, client: ColabClient, project: str) -> str:
        return f"{drive_mount()}/MyDrive/zgpu/{project}"

    def display_root(self, project: str) -> str:
        return f"MyDrive/zgpu/{project}"

    def tmp(self, client: ColabClient) -> str:
        return vm_tmp()

    def needs_mount(self) -> bool:
        return True

    def release_snippet(self) -> str:  # on the VM at the cap
        if self.cfg["colab"]["backend"] == "local":
            return ""
        return ("python - <<'PY' >/dev/null 2>&1\n"
                "try:\n    from google.colab import runtime; runtime.unassign()\nexcept Exception:\n    pass\nPY")

    def after_job(self, run_dir: str, project: str, job: str) -> str:
        return ""

    def after_push(self, code_dir: str, project: str) -> str:
        return ""

    def reminder(self) -> str:
        return "Runtime '{session}' keeps using Colab quota until `zgpu down` (auto-stop at {deadline}, {left} min left)."


class SshTarget:
    """A machine reachable with `ssh <name>`: a Host alias in ~/.ssh/config (gpu0), or `targets.<name>`
    in config. Reuses the SSH backend: key auth only, venv under <workdir>, detached jobs."""

    kind = "ssh"
    stops_machine = False
    profile = None

    def __init__(self, cfg: dict, name: str, spec: dict):
        self.cfg, self.name = cfg, name
        self.session = f"ssh-{slug(name)}"
        base = dict(cfg.get("ssh") or {})
        # A Host alias carries its own HostName/User/Port/IdentityFile: do not override them.
        base.update(host=None, user=None, port=None, key_path=None, rclone_remote=None, options=[])
        base.update({k: v for k, v in spec.items() if v is not None})
        self.spec = base

    def client(self, gpu):
        from .ssh_client import SshClient

        return SshClient({**self.cfg, "ssh": self.spec})

    def connect(self, client, st: dict) -> None:
        if client.home is None:
            client.connect()
        client.env_ready = bool(st.get("env_ready"))

    def start(self, client) -> str | None:
        client.ensure_session()  # connect, detect GPU, venv + base deps
        return client.gpu

    def alive(self, client) -> bool:
        return client.exists()

    def root(self, client, project: str) -> str:
        return f"{client.workdir}/projects/{project}"

    def display_root(self, project: str) -> str:
        return f"{self.name}:{self.spec.get('workdir') or '~/zgpu'}/projects/{project}"

    def tmp(self, client) -> str:
        return f"{client.workdir}/tmp"

    def needs_mount(self) -> bool:
        return False

    def release_snippet(self) -> str:
        return ""

    def _rclone(self, local_dir: str, sub: str) -> str:
        remote = self.spec.get("rclone_remote")
        if not remote:
            return ""
        q = shlex.quote
        return (f"rclone copy {q(local_dir)} {q(str(remote).rstrip('/') + '/' + sub)} --quiet "
                f"&& echo '[zgpu] copied to {remote}/{sub} with rclone' || echo '[zgpu] rclone copy failed'")

    def after_job(self, run_dir: str, project: str, job: str) -> str:
        return self._rclone(run_dir, f"runs/{job}")

    def after_push(self, code_dir: str, project: str) -> str:
        return self._rclone(code_dir, "code")

    def reminder(self) -> str:
        return ("Target '" + self.name + "': zgpu stops jobs at the cap ({deadline}, {left} min left) and on "
                "`zgpu down`, but never the machine itself. A rented machine keeps billing until you stop it "
                "at your provider.")


def ssh_config_hosts(path: Path | None = None) -> list[str]:
    """Host aliases from ~/.ssh/config (and files it Includes), without wildcards."""
    path = path or Path(os.path.expanduser(os.environ.get("ZGPU_SSH_CONFIG", "~/.ssh/config")))
    hosts: list[str] = []
    seen: set[Path] = set()

    def read(p: Path) -> None:
        if p in seen or not p.is_file():
            return
        seen.add(p)
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, rest = line.partition(" ")
            if key.lower() == "host":
                hosts.extend(h for h in rest.split() if not any(c in h for c in "*?!"))
            elif key.lower() == "include":
                for pat in rest.split():
                    pat = os.path.expanduser(pat)
                    base = pat if os.path.isabs(pat) else str(path.parent / pat)
                    for f in sorted(Path("/").glob(base.lstrip("/"))):
                        read(f)
    read(path)
    return hosts


def default_target(cfg: dict) -> str:
    return os.environ.get("ZGPU_TARGET") or (cfg.get("bridge") or {}).get("target") or "colab"


PROFILE_TARGET_RE = re.compile(r"^(colab|kaggle)@([A-Za-z0-9_-]{1,31})$")


def split_target(spec: str | None, profile: str | None = None) -> tuple[str | None, str | None]:
    """'colab@work' -> ('colab', 'work'). Only colab and kaggle take a profile; anything else
    (gpu0, user@host:port) is returned as is. --profile and @NAME must agree when both are given."""
    from .profiles import ProfileError, normalize

    try:
        profile = normalize(profile)
        m = PROFILE_TARGET_RE.match(spec.strip()) if spec else None
        if m:
            named = normalize(m.group(2))
            if profile and named != profile:
                raise ColabError(f"Target '{spec}' and --profile {profile} name different accounts")
            return m.group(1), named
    except ProfileError as exc:
        raise ColabError(str(exc))
    return spec, profile


def resolve_target(cfg: dict, name: str | None = None, profile: str | None = None):
    name, profile = split_target((name or default_target(cfg)).strip(), profile)
    if name in {"colab", "local"}:
        _require_profile(profile)
        return ColabTarget(cfg, profile)
    targets = cfg.get("targets") or {}
    if profile and name != "kaggle":
        raise ColabError(f"--profile is for colab and kaggle targets; '{name}' uses its own ssh login")
    if name == "kaggle" and name not in targets:
        raise ColabError("The kaggle target has its own bridge: use make_bridge()")
    if name in targets:
        return SshTarget(cfg, name, dict(targets[name] or {}))
    if name in ssh_config_hosts():
        return SshTarget(cfg, name, {"host": name})
    if "@" in name or "." in name or ":" in name:  # user@host[:port] or a plain DNS name / IP
        user, _, rest = name.rpartition("@")
        host, _, port = rest.partition(":")
        return SshTarget(cfg, name, {"host": host, "user": user or None, "port": int(port) if port else None})
    known = ", ".join(["colab", "kaggle", *targets, *ssh_config_hosts()][:12])
    raise ColabError(f"Unknown target '{name}'. Known: {known}. Add a Host to ~/.ssh/config or `targets.{name}` "
                     "to config/experiment.yaml.")


def _require_profile(profile: str | None) -> None:
    from .profiles import exists

    if profile and not exists(profile):
        raise ColabError(f"No profile '{profile}'. Create it with `zgpu auth --profile {profile} --colab` "
                         f"or `--kaggle-json FILE`; list them with `zgpu accounts`.")


def is_kaggle(cfg: dict, name: str | None = None) -> bool:
    base, _ = split_target((name or default_target(cfg)).strip())
    return base == "kaggle" and "kaggle" not in (cfg.get("targets") or {})


def make_bridge(cfg: dict, workspace: Path, session: str | None = None, project: str | None = None,
                echo: Callable[[str], None] = print, target: str | None = None, profile: str | None = None):
    """Bridge for colab / ssh targets, KaggleBridge for `--target kaggle` (batch runs, same commands).
    target may carry a profile (colab@work, kaggle@team); profile= does the same."""
    if is_kaggle(cfg, target):
        from .kaggle_target import KaggleBridge

        _, prof = split_target((target or default_target(cfg)).strip(), profile)
        _require_profile(prof)
        return KaggleBridge(cfg, workspace, project=project, echo=echo, profile=prof)
    return Bridge(cfg, workspace, session=session, project=project, echo=echo, target=target, profile=profile)


def up_defaults(cfg: dict, b, gpu: str | None, max_hours: float | None) -> tuple[str | None, float, bool]:
    """(accelerator or None for CPU, hours cap, gpu_explicit) for `zgpu up`, per target kind."""
    kind = b.t.kind
    default_gpu = (cfg.get("kaggle") or {}).get("gpu", "T4") if kind == "kaggle" else cfg["colab"].get("gpu")
    choice = default_gpu if gpu is None else (None if gpu.lower() == "cpu" else gpu.upper())
    if choice and str(choice).lower() == "cpu":
        choice = None
    if kind == "ssh":
        choice = None
    if max_hours is not None:
        hours = float(max_hours)
    elif kind == "colab":
        hours = float((cfg.get("bridge") or {}).get("max_hours") or 3)
    elif kind == "kaggle":
        hours = float((cfg.get("kaggle") or {}).get("max_hours") or 3)
    else:
        hours = float(b.t.spec.get("max_runtime_hours") or 2)
    return choice, hours, gpu is not None and kind == "colab"


# ------------------------------------------------------------------ the bridge
class Bridge:
    def __init__(self, cfg: dict, workspace: Path, session: str | None = None, project: str | None = None,
                 echo: Callable[[str], None] = print, target: str | None = None, profile: str | None = None):
        self.cfg, self.workspace, self.echo = cfg, workspace, echo
        self.t = resolve_target(cfg, target, profile)
        if session and self.t.kind == "colab":
            self.t.session = session
        self.session = self.t.session
        self.st = load_session(self.session)
        self.project = project_name(cfg, workspace, project)
        self._client = None
        self._connected = False

    # ---------------------------------------------------------- helpers
    @property
    def client(self):
        if self._client is None:
            self._client = self.t.client(self.st.get("gpu") or None)
        if not self._connected and self.t.kind != "colab" and self.st.get("state") == "up":
            self.t.connect(self._client, self.st)
            self._connected = True
        return self._client

    @property
    def dirs(self) -> dict[str, str]:
        root = self.t.root(self.client, self.project)
        return {"root": root, "code": f"{root}/code", "runs": f"{root}/runs", "data": f"{root}/data",
                "drive_path": self.t.display_root(self.project)}

    @property
    def tmp(self) -> str:
        return self.t.tmp(self.client)

    def is_local(self) -> bool:
        return self.t.kind == "colab" and self.cfg["colab"]["backend"] == "local"

    def runtime_up(self) -> bool:
        """The session file says up AND the runtime / machine is still reachable."""
        if self.st.get("state") != "up":
            return False
        try:
            return self.t.alive(self._client or self.t.client(self.st.get("gpu") or None))
        except ColabError:
            return False

    def enforce_cap(self) -> bool:
        """Stop the runtime if its deadline passed. Returns True if it was stopped now."""
        left = minutes_left(self.st)
        if self.st.get("state") == "up" and left is not None and left <= 0:
            self.echo(f"[zgpu] runtime '{self.session}' passed its {self.st.get('max_hours')} h cap; stopping it")
            self.down(reason="max_hours")
            return True
        return False

    def require_up(self) -> None:
        if self.t.kind == "ssh" and self.st.get("state") != "up" and not self.enforce_cap():
            # a server is already running: `up` is cheap, so do it for the agent (default cap)
            hours = float(self.cfg.get("bridge", {}).get("max_hours_ssh") or self.t.spec.get("max_runtime_hours") or 2)
            self.echo(f"[zgpu] target '{self.t.name}' not prepared yet; running `zgpu up --target {self.t.name}` "
                      f"(cap {hours:g} h)")
            self.up(None, hours)
            return
        if self.enforce_cap() or not self.runtime_up():
            if self.st.get("state") == "up":  # runtime vanished (Colab idle timeout, stopped elsewhere)
                self.st.update(state="down", stopped_at=_iso(_now()), stop_reason="runtime_gone")
                save_session(self.session, self.st)
            raise ColabError(f"No runtime '{self.session}' is running. Start one with `zgpu up` "
                             "(add --gpu cpu for a CPU runtime)." if self.t.kind == "colab" else
                             f"Target '{self.t.name}' is not reachable. Check `ssh {self.t.name}`.")

    def reminder(self) -> str:
        dl = self.st.get("deadline")
        local = datetime.fromisoformat(dl).astimezone().strftime("%H:%M") if dl else "?"
        return self.t.reminder().format(session=self.session, deadline=local, left=minutes_left(self.st))

    def sh(self, cmd: str, timeout_s: int | None = 600, on_line=None) -> tuple[int, str]:
        out: list[str] = []

        def collect(line: str) -> None:
            out.append(line)
            if on_line:
                on_line(line)
        rc = self.client.run_shell(cmd, timeout_s=timeout_s, on_line=collect)
        return rc, "".join(out)

    # ---------------------------------------------------------- up / down
    def up(self, gpu: str | None, max_hours: float, mount: bool = True, gpu_explicit: bool = False) -> dict:
        limit = 24 if self.t.kind == "colab" else 72
        if max_hours <= 0 or max_hours > limit:
            raise ColabError(f"--max-hours must be > 0 and <= {limit}"
                             + (" (Colab runtimes end after ~12-24 h anyway)" if self.t.kind == "colab" else ""))
        self.enforce_cap()
        reuse = self.runtime_up()
        if reuse and gpu_explicit and (self.st.get("gpu") or None) != gpu:
            raise ColabError(f"Runtime '{self.session}' is already up with {self.st.get('gpu') or 'CPU'}. "
                             f"Run `zgpu down` first to switch to {gpu or 'CPU'}.")
        if not reuse:
            self._client = self.t.client(gpu)
            found_gpu = self.t.start(self._client)
            self._connected = True
            jobs = self.st.get("jobs", []) if self.t.kind == "ssh" else []  # a server keeps its job folders
            self.st = {"session": self.session, "target": self.t.name, "kind": self.t.kind, "state": "up",
                       "profile": self.t.profile,
                       "gpu": found_gpu, "backend": self.cfg["colab"]["backend"] if self.t.kind == "colab" else "ssh",
                       "started_at": _iso(_now()), "drive_mounted": False, "jobs": jobs,
                       "env_ready": self.t.kind == "ssh"}
        deadline = _now() + timedelta(hours=max_hours)
        self.st.update(state="up", max_hours=max_hours, deadline=_iso(deadline), project=self.project)
        save_session(self.session, self.st)
        if mount and self.t.needs_mount() and not self.st.get("drive_mounted"):
            self.mount()
        self._prepare_dirs()
        self._start_vm_timer(max_hours)
        self._start_watchdog()
        save_session(self.session, self.st)
        return self.st

    def mount(self) -> None:
        if not self.is_local():
            self.echo("[zgpu] mounting Google Drive on the runtime (once per runtime; open the link if one is shown)")
            self.client.mount_drive()
        else:
            Path(drive_mount(), "MyDrive").mkdir(parents=True, exist_ok=True)
        self.st["drive_mounted"] = True
        save_session(self.session, self.st)

    def _prepare_dirs(self) -> None:
        q = shlex.quote
        rc, out = self.sh(f"mkdir -p {q(self.dirs['code'])} {q(self.dirs['runs'])} {q(self.tmp + '/zgpu_jobs')} "
                          f"&& echo ok")
        if rc != 0:
            raise ColabError(f"Could not create {self.dirs['root']} on the {'runtime (is Drive mounted?)' if self.t.kind == 'colab' else 'machine'}: {out[-300:]}")

    def _start_vm_timer(self, max_hours: float) -> None:
        """On the VM: at the cap, kill zgpu jobs and ask Colab to release the runtime (best effort)."""
        q = shlex.quote
        jobs = self.tmp + "/zgpu_jobs"
        secs = int(max_hours * 3600)
        script = (f"for f in {q(jobs)}/*/job.pid; do [ -f \"$f\" ] && pkill -TERM -s $(cat \"$f\") 2>/dev/null; done; "
                  + self.t.release_snippet())
        timer = f"{jobs}/cap.sh"
        # `if ...; then X & fi` backgrounds X alone: a bare `a && b & c` would background (and wait on)
        # the whole list, keeping this shell's output open until the timer fires.
        cmd = (f"mkdir -p {q(jobs)}; [ -f {q(jobs)}/cap.pid ] && kill $(cat {q(jobs)}/cap.pid) 2>/dev/null; "
               f"if printf '%s\\n' {q('sleep ' + str(secs) + '; ' + script)} > {q(timer)}; then "
               f"setsid nohup bash {q(timer)} >/dev/null 2>&1 < /dev/null & echo $! > {q(jobs)}/cap.pid; fi; echo ok")
        self.sh(cmd)

    def _start_watchdog(self) -> None:
        """Local process that runs `zgpu down` at the deadline even if nothing else calls zgpu."""
        self._stop_watchdog()
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "ZGPU_WORKSPACE": str(self.workspace),
               "PYTHONPATH": pkg_parent + os.pathsep + os.environ.get("PYTHONPATH", "")}
        log = state_path(self.session).with_suffix(".watchdog.log")
        with open(log, "a", encoding="utf-8") as fh:
            p = subprocess.Popen([sys.executable, "-m", f"{__package__}.bridge", "watchdog", self.session,
                                  self.t.name, self.project],  # t.name carries the profile (colab@work)
                                 stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, env=env, cwd=str(self.workspace))
        self.st["watchdog_pid"] = p.pid

    def _stop_watchdog(self) -> None:
        pid = self.st.get("watchdog_pid")
        if pid and pid != os.getpid():
            try:
                os.kill(int(pid), signal.SIGTERM)
            except (OSError, ValueError):
                pass
        self.st.pop("watchdog_pid", None)

    def down(self, reason: str = "user") -> None:
        if self.t.kind == "colab" and not self.is_local():
            try:
                make_client(self.cfg, session=self.session, gpu=None, profile=self.t.profile).stop()
            except ColabError as exc:
                self.echo(f"[zgpu] stop failed ({exc}); run `colab stop -s {self.session}`")
                raise
        else:  # ssh / local: kill the detached jobs and the cap timer; the machine itself stays on
            q = shlex.quote
            jobs = q(self.tmp + "/zgpu_jobs")
            try:
                self.sh(f"for f in {jobs}/*/job.pid; do [ -f \"$f\" ] || continue; p=$(cat \"$f\"); "
                        f"pkill -TERM -s $p 2>/dev/null; sleep 1; pkill -KILL -s $p 2>/dev/null; "
                        f"d=$(dirname \"$f\"); [ -f $d/job.rc ] || echo 137 > $d/job.rc; done; "
                        f"[ -f {jobs}/cap.pid ] && kill $(cat {jobs}/cap.pid) 2>/dev/null; rm -f {jobs}/cap.pid; true")
            except ColabError as exc:
                self.echo(f"[zgpu] could not reach {self.t.name} to stop jobs ({exc}); they stop at the cap anyway")
        self._stop_watchdog()
        self.st.update(state="down", stopped_at=_iso(_now()), stop_reason=reason, drive_mounted=False)
        save_session(self.session, self.st)

    # ---------------------------------------------------------- push
    def list_files(self, max_mb: float) -> tuple[list[Path], list[str]]:
        return list_project_files(self.workspace, max_mb)

    def push(self, delete: bool = False, max_mb: float = 50.0) -> dict:
        self.require_up()
        files, skipped = self.list_files(max_mb)
        if not files:
            raise ColabError(f"No files to push from {self.workspace}")
        q = shlex.quote
        code = self.dirs["code"]
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "code.tar.gz"
            manifest = Path(tmp) / ".zgpu_manifest"
            rels = [str(f.relative_to(self.workspace)) for f in files]
            manifest.write_text("\n".join(rels) + "\n", encoding="utf-8")
            with tarfile.open(bundle, "w:gz") as tar:
                for f, rel in zip(files, rels):
                    tar.add(f, arcname=rel)
                tar.add(manifest, arcname=".zgpu_manifest")
            size = bundle.stat().st_size
            remote = f"{self.tmp}/zgpu_jobs/push-{uuid.uuid4().hex[:6]}.tar.gz"
            self.client.upload(bundle, remote)
        cmd = (f"mkdir -p {q(code)} && tar -xzf {q(remote)} -C {q(code)} --no-same-owner && rm -f {q(remote)}")
        if delete:  # remove files in the Drive code folder that are no longer in the project
            cmd += (f" && cd {q(code)} && find . -type f ! -name .zgpu_manifest | sed 's|^\\./||' | sort > /tmp/zgpu_have"
                    f" && sort .zgpu_manifest > /tmp/zgpu_want && comm -23 /tmp/zgpu_have /tmp/zgpu_want"
                    f" | while IFS= read -r f; do rm -f -- \"$f\" && echo \"removed $f\"; done")
        cmd += " && echo ZGPU_PUSH_OK"
        extra = self.t.after_push(code, self.project)
        if extra:
            cmd += f"; {extra}"
        rc, out = self.sh(cmd, timeout_s=1800)
        if rc != 0 or "ZGPU_PUSH_OK" not in out:
            raise ColabError(f"push failed: {out[-400:]}")
        removed = [line[8:].strip() for line in out.splitlines() if line.startswith("removed ")]
        self.st["last_push"] = {"at": _iso(_now()), "files": len(files), "project": self.project}
        save_session(self.session, self.st)
        return {"files": len(files), "bytes": size, "skipped": skipped, "removed": removed,
                "code_dir": self.dirs["drive_path"] + "/code"}

    # ---------------------------------------------------------- jobs
    def _job_paths(self, job: str) -> dict[str, str]:
        return {"vm": f"{self.tmp}/zgpu_jobs/{job}", "run": f"{self.dirs['runs']}/{job}"}

    def exec(self, command: str, detach: bool = False, cwd: str | None = None, name: str | None = None,
             on_line: Callable[[str], None] | None = None, env: dict | None = None) -> dict:
        """env: extra variables for the job (zgpu fan sets ZGPU_SHARD_INDEX and friends)."""
        self.require_up()
        left = minutes_left(self.st) or 0
        if left < 1:
            raise ColabError("Less than a minute left before the runtime cap; `zgpu up --max-hours N` to extend.")
        job = f"{_now().strftime('%Y%m%d-%H%M%S')}-{slug(name)[:30] if name else uuid.uuid4().hex[:4]}"
        p = self._job_paths(job)
        q = shlex.quote
        workdir = self.dirs["code"] + (f"/{cwd.strip('/')}" if cwd else "")
        extra = {str(k): str(v) for k, v in (env or {}).items() if re.match(r"^[A-Z_][A-Z0-9_]*$", str(k))}
        env = {**extra, "ZGPU_JOB_ID": job, "ZGPU_RUN_DIR": p["run"], "ZGPU_PROJECT_DIR": self.dirs["root"],
               "ZGPU_CODE_DIR": self.dirs["code"], "ZGPU_DATA_DIR": self.dirs["data"],
               "ZGPU_SCRATCH_DIR": p["vm"] + "/scratch", "PYTHONUNBUFFERED": "1"}
        exports = " ".join(f"{k}={q(v)}" for k, v in env.items())
        limit = max(int(left * 60), 60)
        body = "\n".join([
            "#!/bin/bash",
            f"mkdir -p {q(p['vm'])} {q(p['run'])} {q(p['vm'] + '/scratch')}",
            f"cd {q(workdir)} || {{ echo 'zgpu: code folder {workdir} not found: run zgpu push' > {q(p['vm'])}/job.log;"
            f" echo 2 > {q(p['vm'])}/job.rc; cp {q(p['vm'])}/job.log {q(p['vm'])}/job.rc {q(p['run'])}/; exit 2; }}",
            f"export {exports}",
            f"timeout --signal=TERM --kill-after=60 {limit} bash -c {q(command)} 2>&1 "
            f"| tee {q(p['vm'] + '/job.log')} > {q(p['run'] + '/job.log')}",
            "rc=${PIPESTATUS[0]}",
            f"[ $rc -eq 124 ] && echo '[zgpu] job hit the runtime cap and was stopped' | tee -a {q(p['vm'] + '/job.log')}"
            f" >> {q(p['run'] + '/job.log')}",
            f"echo $rc > {q(p['vm'] + '/job.rc')}; echo $rc > {q(p['run'] + '/job.rc')}",
            f"date -u +%Y-%m-%dT%H:%M:%SZ > {q(p['run'] + '/finished_at')}",
            self.t.after_job(p["run"], self.project, job),
        ])
        meta = json.dumps({"job": job, "command": command, "cwd": workdir, "started_at": _iso(_now()),
                           "session": self.session, "gpu": self.st.get("gpu")})
        start = (f"if mkdir -p {q(p['vm'])} {q(p['run'])} && printf '%s\\n' {q(body)} > {q(p['vm'] + '/job.sh')} && "
                 f"printf '%s\\n' {q(meta)} > {q(p['run'] + '/job.json')} && printf '%s\\n' {q(command)} > "
                 f"{q(p['run'] + '/command.txt')} && cd {q(p['vm'])}; then "
                 f"setsid nohup bash job.sh > /dev/null 2>&1 < /dev/null & echo $! > {q(p['vm'] + '/job.pid')}; "
                 f"echo ZGPU_JOB_STARTED; fi")
        rc, out = self.sh(start, timeout_s=300)
        if rc != 0 or "ZGPU_JOB_STARTED" not in out:
            raise ColabError(f"Could not start the job: {out[-400:]}")
        rec = {"id": job, "command": command, "started_at": _iso(_now()), "run_dir": f"{self.dirs['drive_path']}/runs/{job}",
               "project": self.project}
        self.st.setdefault("jobs", []).append(rec)
        self.st["jobs"] = self.st["jobs"][-50:]
        save_session(self.session, self.st)
        if detach:
            return {**rec, "state": "running"}
        rc = self.follow(job, on_line=on_line)
        return {**rec, "state": "done" if rc == 0 else "failed", "exit_code": rc}

    def resolve_job(self, job: str | None) -> str:
        jobs = self.st.get("jobs") or []
        if not job:
            if not jobs:
                raise ColabError("No jobs yet. Start one with `zgpu exec \"...\"`.")
            return jobs[-1]["id"]
        if not JOB_ID_RE.match(job):
            raise ColabError(f"Not a job id: {job}")
        matches = [j["id"] for j in jobs if j["id"] == job or j["id"].endswith(job)]
        return matches[-1] if matches else job

    def logs(self, job: str | None = None, lines: int = 100, on_line=None) -> int:
        job = self.resolve_job(job)
        self.require_up()
        log = shlex.quote(self._job_paths(job)["vm"] + "/job.log")
        rc, _ = self.sh(f"[ -f {log} ] && tail -n {int(lines)} {log} || echo 'no log yet for {job}'",
                        on_line=on_line or (lambda s: print(s, end="", flush=True)))
        return rc

    def follow(self, job: str | None = None, on_line=None, reconnects: int = 5) -> int:
        """Stream the log until the job ends. A dropped connection only stops the view, not the job."""
        job = self.resolve_job(job)
        vm = self._job_paths(job)["vm"]
        q = shlex.quote
        emit = on_line or (lambda s: print(s, end="", flush=True))
        seen, failures = 0, 0
        while True:
            cmd = (f"cd {q(vm)} 2>/dev/null || {{ echo 'ZGPU_NO_JOB'; exit 4; }}; "
                   f"while [ ! -f job.log ] && [ ! -f job.rc ]; do sleep 1; done; "
                   f"if [ -f job.pid ] && [ ! -f job.rc ]; then tail -n +{seen + 1} -F --pid=$(cat job.pid) job.log "
                   f"2>/dev/null; else tail -n +{seen + 1} job.log 2>/dev/null; fi; "
                   f"echo ZGPU_RC=$(cat job.rc 2>/dev/null || echo running)")
            marker: list[str] = []

            def on(line: str) -> None:
                nonlocal seen
                if line.startswith("ZGPU_RC="):
                    marker.append(line.strip()[8:])
                elif line.startswith("ZGPU_NO_JOB"):
                    marker.append("missing")
                else:
                    seen += 1
                    emit(line)
            try:
                self.client.run_shell(cmd, timeout_s=None, on_line=on)
            except (ColabError, OSError, subprocess.SubprocessError) as exc:
                marker.append(f"error {exc}")
            m = marker[-1] if marker else ""
            if m.lstrip("-").isdigit():
                return int(m)
            if m == "missing":
                raise ColabError(f"Job {job} not found on the runtime (was the runtime restarted?). "
                                 f"Its log is on Drive: {self.dirs['drive_path']}/runs/{job}/job.log")
            if m == "running":
                continue
            failures += 1
            if failures > reconnects or not self.runtime_up():
                raise ColabError(f"Lost the connection while following {job}. It keeps running on the runtime: "
                                 "`zgpu logs -f` to follow again.")
            emit(f"[zgpu] connection lost, reconnecting ({failures}/{reconnects})\n")
            time.sleep(min(30, 5 * failures))

    def kill(self, job: str | None = None) -> None:
        job = self.resolve_job(job)
        self.require_up()
        vm = shlex.quote(self._job_paths(job)["vm"])
        self.sh(f"[ -f {vm}/job.pid ] && p=$(cat {vm}/job.pid) && pkill -TERM -s $p; sleep 2; "
                f"pkill -KILL -s $p 2>/dev/null; [ -f {vm}/job.rc ] || echo 137 > {vm}/job.rc; true")

    # ---------------------------------------------------------- status
    def status(self, probe: bool = True) -> dict:
        self.enforce_cap()
        up = self.runtime_up() if probe else self.st.get("state") == "up"
        if self.st.get("state") == "up" and not up:
            self.st.update(state="down", stopped_at=_iso(_now()), stop_reason="runtime_gone")
            save_session(self.session, self.st)
        jobs = [dict(j) for j in (self.st.get("jobs") or [])][-10:]
        gpu_line = None
        if up and probe:
            q = shlex.quote
            checks = " ; ".join(
                f"d={q(self._job_paths(j['id'])['vm'])}; if [ -f $d/job.rc ]; then echo \"J {j['id']} rc $(cat $d/job.rc)\"; "
                f"elif [ -f $d/job.pid ] && kill -0 $(cat $d/job.pid) 2>/dev/null; then echo \"J {j['id']} running\"; "
                f"else echo \"J {j['id']} unknown\"; fi" for j in jobs)
            rc, out = self.sh(f"g=$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total "
                              f"--format=csv,noheader 2>/dev/null | head -n1); echo \"G ${{g:-CPU}}\"; {checks or 'true'}",
                              timeout_s=120)
            found = {}
            for line in out.splitlines():
                parts = line.split()
                if line.startswith("G "):
                    gpu_line = line[2:].strip()
                elif len(parts) >= 3 and parts[0] == "J":
                    found[parts[1]] = parts[2:]
            for j in jobs:
                f = found.get(j["id"], ["unknown"])
                if f[0] == "rc":
                    j.update(state="done" if f[1] == "0" else "failed", exit_code=int(f[1]))
                else:
                    j["state"] = f[0]
        return {
            "target": {"name": self.t.name, "kind": self.t.kind, "stops_machine": self.t.stops_machine,
                       **({"profile": self.t.profile} if self.t.profile else {})},
            "runtime": {"session": self.session, "state": "up" if up else "down", "gpu": self.st.get("gpu"),
                        "gpu_usage": gpu_line, "started_at": self.st.get("started_at"),
                        "deadline": self.st.get("deadline"), "minutes_left": minutes_left(self.st) if up else None,
                        "drive_mounted": bool(self.st.get("drive_mounted")) if up else False,
                        "stop_reason": None if up else self.st.get("stop_reason")},
            "project": self.project,
            "drive": {"code": self.dirs["drive_path"] + "/code", "runs": self.dirs["drive_path"] + "/runs"}
            if (up or self.t.kind == "colab") else {"code": None, "runs": None},
            "jobs": jobs,
        }


    # ---------------------------------------------------------- one job's outputs to this computer
    def fetch_job(self, job: str, dest: Path) -> Path:
        """Copy runs/<job>/ (job.log, models, optuna DB, predictions) into dest/. Needs the runtime up."""
        self.require_up()
        dest.mkdir(parents=True, exist_ok=True)
        run = self._job_paths(job)["run"]
        if self.t.kind == "ssh":
            if self.client.pull(run, dest) is None:
                raise ColabError(f"Could not copy {run} from {self.t.name}")
            return dest
        if self.is_local():
            shutil.copytree(run, dest, dirs_exist_ok=True)
            return dest
        q = shlex.quote
        tarball = f"{self.tmp}/zgpu_jobs/{job}-out.tar.gz"
        rc, out = self.sh(f"tar -czf {q(tarball)} -C {q(run)} . && echo ZGPU_TAR_OK", timeout_s=1800)
        if rc != 0 or "ZGPU_TAR_OK" not in out:
            raise ColabError(f"Could not pack {run} on the runtime: {out[-300:]}")
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "out.tar.gz"
            self.client.download(tarball, local)
            _safe_extract(local, dest)
        self.sh(f"rm -f {q(tarball)}")
        return dest

    # ---------------------------------------------------------- sync
    def sync(self, dest: Path) -> Path | None:
        """ssh targets: copy <project>/runs/ to a local folder. Colab: outputs are already on Drive."""
        if self.t.kind == "colab":
            return None
        self.require_up()
        return self.client.pull(self.dirs["runs"], dest)


def _safe_extract(tarball: Path, dest: Path) -> None:
    with tarfile.open(tarball, "r:gz") as tar:
        for m in tar.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                raise ColabError(f"unsafe path in downloaded outputs: {m.name}")
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python without tar filters
            tar.extractall(dest)


# ------------------------------------------------------------------ helpers used by the older flows
def active_session(cfg: dict) -> dict | None:
    """The runtime opened with `zgpu up`, if it is still within its cap (zgpu run/profile/fetch reuse it,
    so Drive is not mounted, and authorized, again)."""
    if default_target(cfg) not in {"colab", "local"}:
        return None
    name = session_name(cfg)
    st = load_session(name)
    left = minutes_left(st)
    if st.get("state") != "up" or (left is not None and left <= 0) or st.get("backend") != cfg["colab"]["backend"]:
        return None
    return st


def _watchdog(session: str, target: str = "colab", project: str | None = None) -> None:
    """Sleep until the session deadline, then stop the runtime (unless it was stopped or extended)."""
    from .config import WORKSPACE, load_config

    time.sleep(2)  # let `zgpu up` record this watchdog's pid first
    while True:
        st = load_session(session)
        if st.get("state") != "up" or st.get("watchdog_pid") not in (None, os.getpid()):
            return  # stopped, or a newer watchdog took over
        left = minutes_left(st)
        if left is None:
            return
        if left <= 0:
            b = Bridge(load_config(), WORKSPACE, project=project or st.get("project"), target=target)
            b.st = st
            print(f"[{_iso(_now())}] cap reached, stopping runtime {session}", flush=True)
            b.down(reason="max_hours")
            return
        time.sleep(min(60.0, max(1.0, left * 60)))


if __name__ == "__main__":  # python -m zgpu.bridge watchdog <session>
    if len(sys.argv) >= 3 and sys.argv[1] == "watchdog":
        _watchdog(*sys.argv[2:5])
