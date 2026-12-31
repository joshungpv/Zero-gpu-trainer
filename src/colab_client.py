"""Adapter around Google's official Colab CLI (`colab`, PyPI: google-colab-cli).

Verified against google-colab-cli 0.8.1. Commands used:
  colab new -s NAME [--gpu T4|L4|A100|H100|G4]   create a runtime (session)
  colab status -s NAME                           does it exist / what hardware
  colab exec -s NAME -f script.py --timeout 0    run a local .py on the VM, output streams back
  colab upload -s NAME LOCAL REMOTE              copy a file to the VM
  colab drivemount -s NAME                       mount Drive at /content/drive (may print a consent link)
  colab stop -s NAME                             terminate the VM and release quota
  colab sessions                                 list active sessions

The backend is chosen with `colab.backend` in config: `colab_cli` (default) or
`local` (runs the same steps on this machine; used by tests and for debugging).
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Callable

from .config import PACKAGE_DIR, WORKSPACE

PROFILE_MARKER = "ZGPU_PROFILE_JSON="
FOLDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,}$")
FOLDER_URL_RE = re.compile(r"drive\.google\.com/.*?(?:folders/|id=)([A-Za-z0-9_-]{20,})")


class ColabError(RuntimeError):
    pass


# ------------------------------------------------------------------ Drive paths
def parse_drive_ref(ref: str) -> tuple[str, str]:
    """Return ("id", folder_id) or ("path", path) for a --drive argument."""
    ref = ref.strip()
    m = FOLDER_URL_RE.search(ref)
    if m:
        return "id", m.group(1)
    if FOLDER_ID_RE.match(ref) and "/" not in ref:
        return "id", ref
    return "path", ref


def drive_mount_path(drive_path: str, mount: str | None = None) -> str:
    """Map 'MyDrive/x', 'x' or '/content/drive/MyDrive/x' to the path on the Colab VM."""
    mount = mount or os.environ.get("ZGPU_DRIVE_MOUNT", "/content/drive")
    raw = drive_path.strip()
    if raw.startswith("/"):  # already a filesystem path (/content/drive/..., or local for tests)
        return raw
    raw = raw.strip("/")
    first = raw.split("/")[0]
    if first in {"MyDrive", "Shareddrives", ".shortcut-targets-by-id"}:
        return f"{mount}/{raw}"
    if first in {"My Drive"}:
        return f"{mount}/MyDrive/{raw[len('My Drive/'):]}"
    return f"{mount}/MyDrive/{raw}"


# ------------------------------------------------------------------ helpers
def _python_wrapper(shell_cmd: str, timeout_s: int | None) -> str:
    """A tiny Python script that runs a shell command on the VM and streams its output."""
    return (
        "import subprocess, sys\n"
        f"cmd = {shell_cmd!r}\n"
        f"timeout = {timeout_s!r}\n"
        "p = subprocess.Popen(['bash', '-lc', cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,"
        " text=True, bufsize=1)\n"
        "try:\n"
        "    for line in p.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = p.wait(timeout=timeout)\n"
        "except subprocess.TimeoutExpired:\n"
        "    p.kill(); print('[zgpu] remote job hit max_runtime_hours, killed', flush=True); rc = 124\n"
        "if rc:\n"
        "    raise SystemExit(rc)\n"
    )


def make_code_bundle(dest: Path, overrides: dict[str, Path] | None = None) -> Path:
    """Tar the installed `zgpu` package (works for a clone or a `pip install git+...` install)
    plus the workspace's generated config/spec. No secrets, no data, no caches."""
    blocked = re.compile(r"(__pycache__|\.pyc$|\.zgpu|credentials\.json$|token\.json$|client_secret.*\.json$|\.token$)")
    with tarfile.open(dest, "w:gz") as tar:
        for p in sorted(PACKAGE_DIR.rglob("*")):
            rel = p.relative_to(PACKAGE_DIR).as_posix()
            if p.is_file() and not blocked.search(rel):
                tar.add(p, arcname=f"zgpu/{rel}")
        for arcname, path in (overrides or {}).items():
            if path and Path(path).exists():
                tar.add(path, arcname=arcname)
    return dest


def runtime_requirements() -> list[str]:
    """Base dependencies of this package (no extras), for `pip install` on the VM."""
    try:
        from importlib.metadata import requires

        reqs = [r for r in (requires("zero-gpu-trainer") or []) if "extra ==" not in r]
        if reqs:
            return [r.split(";")[0].strip() for r in reqs]
    except Exception:
        pass
    return ["pyyaml>=6.0", "typer>=0.12", "optuna>=3.6", "pandas>=2.0", "scikit-learn>=1.3", "lightgbm>=4.0"]


def is_allocation_refusal(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ("allocation refused", "precondition failed", "capacity",
                                  "usage limit", "too many active sessions", "quota"))


def allocation_hint(tried: list, last: str) -> str:
    names = ", ".join(g or "CPU" for g in tried)
    return (f"Colab refused a runtime ({names}). {last.splitlines()[-1] if last else ''}\n"
            "What usually helps:\n"
            "  1. `zgpu colab status` (or `colab sessions`): stop leftovers with `colab stop -s <name>`.\n"
            "  2. Wait a while: free-tier GPU time has a usage limit that resets over time.\n"
            "  3. Try another accelerator: `zgpu run ... --gpu L4` (Colab Pro), or `--gpu cpu` for tabular/text,\n"
            "     or list fallbacks in config: colab.gpu_fallbacks: [L4].\n"
            "Nothing ran on Colab; re-run the same command when a runtime is available.")


# ------------------------------------------------------------------ backends
class ColabClient:
    """Common interface. All methods raise ColabError on failure."""

    persistent = False           # True when zgpu does not own the machine (ssh backend, or a `zgpu up` runtime)
    drive_mounted = False        # skip `colab drivemount` (and Google's consent prompt) when already mounted
    tmp_dir = os.environ.get("ZGPU_REMOTE_TMP", "/content")  # scratch space on the VM
    kaggle_path = "/root/.kaggle/kaggle.json"

    def __init__(self, session: str, gpu: str | None = None):
        self.session, self.gpu = session, gpu

    def data_path(self, ref: str) -> str:
        """Where a --drive folder is seen on the VM."""
        return drive_mount_path(ref)

    def ensure_session(self) -> None: ...
    def exists(self) -> bool: ...
    def status(self) -> str: ...
    def sessions(self) -> str: ...
    def upload(self, local: Path, remote: str) -> None: ...
    def mount_drive(self) -> None: ...
    def stop(self) -> None: ...

    def run_shell(self, cmd: str, timeout_s: int | None = None,
                  on_line: Callable[[str], None] | None = None) -> int: ...


class ColabCliClient(ColabClient):
    def __init__(self, session: str, gpu: str | None = None, binary: str | None = None,
                 use_adc: bool = False, profile: str | None = None):
        super().__init__(session, gpu)
        self.binary = binary or shutil.which(os.environ.get("ZGPU_COLAB_BIN", "colab"))
        if not self.binary:
            raise ColabError("Colab CLI not found. Install: pip install google-colab-cli, then `zgpu auth`.")
        # google-colab-cli 0.8.1 defaults to --auth oauth2; pass it explicitly so a changed default
        # in a later release does not silently switch strategies.
        self.profile = profile
        self.env: dict | None = None
        if profile:  # a second Google account: its own ADC login and its own session list
            from .profiles import colab_cli_options

            opts, extra = colab_cli_options(profile)
            self.prefix = [self.binary, *opts]
            self.env = {**os.environ, **extra}
        else:
            self.prefix = [self.binary, "--auth", "adc" if use_adc else "oauth2"]

    def _run(self, args: list[str], capture: bool = True, check: bool = True,
             timeout: float | None = None) -> subprocess.CompletedProcess:
        # Captured calls get stdin=/dev/null: if the login expired, colab fails fast instead of
        # silently waiting for an authorization code the user cannot see.
        r = subprocess.run(self.prefix + args, text=True, capture_output=capture, timeout=timeout,
                           stdin=subprocess.DEVNULL if capture else None, env=self.env)
        if check and r.returncode != 0:
            msg = (r.stderr or r.stdout or "").strip() if capture else ""
            if "authorization code" in msg.lower() or "EOFError" in msg:
                msg = "Colab login missing or expired: run `zgpu auth" + (
                    f" --profile {self.profile} --colab`." if self.profile else "`.")
            raise ColabError(f"`colab {' '.join(args[:2])}` failed (exit {r.returncode}). {msg[-800:]}")
        return r

    def exists(self) -> bool:
        return self._run(["status", "-s", self.session], check=False).returncode == 0

    # Set by make_client from config: other accelerators to try, and bounded retries.
    gpu_fallbacks: list = []
    alloc_retries: int = 2
    alloc_retry_seconds: float = 60.0

    def ensure_session(self) -> None:
        if self.exists():
            return
        candidates = [self.gpu] + [g for g in self.gpu_fallbacks if g != self.gpu]
        last = ""
        for gpu in candidates:
            for attempt in range(self.alloc_retries + 1):
                print(f"[colab] creating runtime '{self.session}' ({gpu or 'CPU'})"
                      + (f", retry {attempt}/{self.alloc_retries}" if attempt else "") + "…", flush=True)
                r = self._run(["new", "-s", self.session] + (["--gpu", gpu] if gpu else []),
                              check=False, timeout=900)
                text = ((r.stdout or "") + (r.stderr or "")).strip()
                if text:
                    print(text, flush=True)
                if r.returncode == 0:
                    self.gpu = gpu
                    return
                last = text
                if not is_allocation_refusal(text):
                    raise ColabError(f"`colab new` failed (exit {r.returncode}). {text[-800:]}")
                if attempt < self.alloc_retries:
                    wait = self.alloc_retry_seconds * (attempt + 1)
                    print(f"[colab] no {gpu or 'CPU'} runtime available right now; waiting {wait:.0f}s", flush=True)
                    time.sleep(wait)
        raise ColabError(allocation_hint(candidates, last))

    def status(self) -> str:
        r = self._run(["status", "-s", self.session], check=False)
        return (r.stdout or r.stderr).strip()

    def sessions(self) -> str:
        return self._run(["sessions"], check=False).stdout.strip()

    def upload(self, local: Path, remote: str) -> None:
        self._run(["upload", "-s", self.session, str(local), remote])

    def download(self, remote: str, local: Path) -> None:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        self._run(["download", "-s", self.session, remote, str(local)], timeout=3600)

    def mount_drive(self) -> None:
        # Interactive on purpose: the first mount may print a consent link and wait for Enter.
        if self.drive_mounted:
            return
        self._run(["drivemount", "-s", self.session], capture=False)
        self.drive_mounted = True

    def stop(self) -> None:
        self._run(["stop", "-s", self.session], check=False)

    def run_shell(self, cmd: str, timeout_s: int | None = None,
                  on_line: Callable[[str], None] | None = None) -> int:
        with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="zgpu_job_", delete=False) as fh:
            fh.write(_python_wrapper(cmd, timeout_s))
            script = fh.name
        try:
            args = self.prefix + ["exec", "-s", self.session, "-f", script, "--timeout", "0"]
            p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                 stdin=subprocess.DEVNULL, env=self.env)  # never wait on a hidden login prompt
            assert p.stdout is not None
            deadline = time.time() + timeout_s + 300 if timeout_s else None
            for line in p.stdout:
                (on_line or (lambda s: print(s, end="", flush=True)))(line)
                if deadline and time.time() > deadline:
                    p.kill()
                    raise ColabError("Remote job exceeded max_runtime_hours")
            return p.wait()
        finally:
            os.unlink(script)


class LocalClient(ColabClient):
    """Runs the same steps on this machine (tests / debugging). No GPU needed."""

    def __init__(self, session: str = "local", gpu: str | None = None):
        super().__init__(session, gpu)
        self.started = False
        self.log: list[str] = []

    def exists(self) -> bool:
        return self.started

    def ensure_session(self) -> None:
        self.started = True
        self.log.append("ensure_session")

    def status(self) -> str:
        return f"local session '{self.session}' {'running' if self.started else 'stopped'}"

    def sessions(self) -> str:
        return self.status()

    def upload(self, local: Path, remote: str) -> None:
        Path(remote).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, remote)
        self.log.append(f"upload {remote}")

    def download(self, remote: str, local: Path) -> None:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(remote, local)
        self.log.append(f"download {remote}")

    def mount_drive(self) -> None:
        self.log.append("mount_drive")

    def stop(self) -> None:
        self.started = False
        self.log.append("stop")

    def run_shell(self, cmd: str, timeout_s: int | None = None,
                  on_line: Callable[[str], None] | None = None) -> int:
        self.log.append(f"run {cmd[:60]}")
        p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        assert p.stdout is not None
        for line in p.stdout:
            (on_line or (lambda s: print(s, end="", flush=True)))(line)
        try:
            return p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
            return 124


def compute_backend(cfg: dict) -> str:
    """colab (default) or ssh. colab.backend: local still runs everything on this machine (tests)."""
    return (cfg.get("compute") or {}).get("backend") or "colab"


def make_client(cfg: dict, session: str | None = None, gpu: str | None | bool = True,
                profile: str | None = None) -> ColabClient:
    if compute_backend(cfg) == "ssh":
        from .ssh_client import SshClient

        return SshClient(cfg)
    colab = cfg["colab"]
    name = session or colab["session"]
    the_gpu = colab.get("gpu") if gpu is True else (gpu or None)
    if colab["backend"] == "local":
        return LocalClient(name, the_gpu)
    from .auth import load_state

    use_adc = load_state().get("colab", {}).get("auth_mode") == "adc"
    client = ColabCliClient(name, the_gpu, use_adc=use_adc, profile=profile)
    if gpu is True:  # fallbacks only for the GPU runtime, not the short CPU helper runtimes
        client.gpu_fallbacks = [g for g in (colab.get("gpu_fallbacks") or [])]
    client.alloc_retries = int(colab.get("alloc_retries", 2))
    client.alloc_retry_seconds = float(colab.get("alloc_retry_seconds", 60))
    return client


# ------------------------------------------------------------------ remote job
def build_job_script(cfg: dict, run_id: str, steps: tuple[str, ...] = ("tune", "eval")) -> str:
    code = cfg["paths"].get("remote_code", "/content/zero-gpu-trainer")
    q = shlex.quote
    lines = [
        "set -euo pipefail",
        f"cd {q(code)}",
        f"export ZGPU_RUN_ID={q(run_id)} PYTHONUNBUFFERED=1",
    ]
    if cfg["colab"].get("code_sync") == "git":
        if not os.environ.get("ZGPU_SKIP_PIP"):
            spec = ".[detection]" if cfg["model"].get("family") == "yolo" else "."
            lines.append(f"python -m pip install -q --disable-pip-version-check -e {q(spec)} 2>&1 | tail -n 3")
    else:  # uploaded bundle: the package sits in ./zgpu, run it from there
        lines.append(f"export PYTHONPATH={q(code)}${{PYTHONPATH:+:$PYTHONPATH}} ZGPU_WORKSPACE={q(code)}")
        if not os.environ.get("ZGPU_SKIP_PIP"):
            extra = ["ultralytics>=8.3"] if cfg["model"].get("family") == "yolo" else []
            reqs = " ".join(q(r) for r in runtime_requirements() + extra)
            lines.append(f"python -m pip install -q --disable-pip-version-check {reqs} 2>&1 | tail -n 3")
    conf = q(f"{code}/config/experiment.yaml")
    lines.append(f"python -m zgpu.sync_drive to_local --config {conf}")
    if "tune" in steps:
        lines.append(f"python -m zgpu.cli tune --config {conf}")
    if "eval" in steps:
        lines.append(f"python -m zgpu.cli eval --config {conf} --run-id {q(run_id)}")
    lines.append(f"python -m zgpu.sync_drive to_drive --config {conf}")
    return "\n".join(lines)


def push_code(client: ColabClient, cfg: dict, config_path: Path | None = None,
              spec_path: Path | None = None) -> None:
    """Send the code (with the generated config/spec) to the VM."""
    code = cfg["paths"].get("remote_code", "/content/zero-gpu-trainer")
    q = shlex.quote
    colab = cfg["colab"]
    state_files = {"config/experiment.yaml": config_path or WORKSPACE / "config" / "experiment.yaml",
                   "spec.md": spec_path or WORKSPACE / "spec.md"}
    with tempfile.TemporaryDirectory() as tmp:
        if colab.get("code_sync") == "git":
            ref = colab.get("repo_ref")
            cmd = (f"if [ -d {q(code)}/.git ]; then git -C {q(code)} pull --ff-only; "
                   f"else git clone {q(colab['repo_url'])} {q(code)}; fi"
                   + (f" && git -C {q(code)} checkout {q(ref)}" if ref else ""))
            if client.run_shell(cmd) != 0:
                raise ColabError("git clone/pull failed on the VM (private repo? use code_sync: upload)")
            bundle = Path(tmp) / "state.tar.gz"
            with tarfile.open(bundle, "w:gz") as tar:
                for arcname, f in state_files.items():
                    if Path(f).exists():
                        tar.add(f, arcname=arcname)
        else:
            bundle = make_code_bundle(Path(tmp) / "code.tar.gz", state_files)
            if client.run_shell(f"rm -rf {q(code)} && mkdir -p {q(code)}") != 0:
                raise ColabError("Could not prepare the code folder on the VM")
        remote_bundle = f"{code}.bundle.tar.gz"
        client.upload(bundle, remote_bundle)
        if client.run_shell(f"tar -xzf {q(remote_bundle)} -C {q(code)} && rm -f {q(remote_bundle)}") != 0:
            raise ColabError("Could not unpack the code on the VM")


def profile_remote(client: ColabClient, drive_path: str, prompt: str) -> dict:
    """Profile a Drive folder on a (CPU) Colab VM with Drive mounted. Reads metadata + a sample only."""
    import json

    client.mount_drive()
    remote_script = f"{client.tmp_dir}/zgpu_profiler.py"
    client.upload(PACKAGE_DIR / "profiler.py", remote_script)
    found: list[str] = []

    def on_line(line: str) -> None:
        if line.startswith(PROFILE_MARKER):
            found.append(line[len(PROFILE_MARKER):])
        else:
            print(line, end="", flush=True)

    cmd = f"python {remote_script} {shlex.quote(client.data_path(drive_path))} {shlex.quote(prompt)}"
    rc = client.run_shell(cmd, timeout_s=900, on_line=on_line)
    if rc != 0 or not found:
        raise ColabError(f"Remote profiling failed (exit {rc}). Check the data path: {drive_path}")
    return json.loads(found[-1])


def python_exe() -> str:
    return sys.executable
