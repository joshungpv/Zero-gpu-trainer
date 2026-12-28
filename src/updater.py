"""`zgpu update`: find out how zgpu was installed and update it the same way.

Two install kinds are supported:
- clone: a git clone with `pip install -e .`  ->  `git pull --ff-only` (+ reinstall if
  pyproject.toml changed). Refuses when tracked files have local changes.
- git:   install.sh / install.ps1 / `pip|uv tool|pipx install git+...`  ->  reinstall the
  same ref (default main) with the same installer and extras.

Plus a light "new version available" notice: other commands read a small cache file and,
at most once a day, refresh it in a detached background process. The notice never blocks,
never needs the network in the foreground, and is shown only on an interactive terminal.

This module never reads or writes ~/.zgpu/ (credentials) or config/experiment.yaml.
"""
from __future__ import annotations

import json
import os
import re
import site
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import __version__

DIST = "zero-gpu-trainer"
DEFAULT_REPO = "https://github.com/joshungpv/Zero-gpu-trainer"
DEFAULT_REF = "main"
CHECK_EVERY_S = 24 * 3600
NET_TIMEOUT_S = 8
# Extras that install.sh / users add, detected by one of their packages being present.
EXTRA_MARKERS = {"keyring": "keyring", "drive": "google-api-python-client",
                 "torch": "torch", "detection": "ultralytics"}
_SHA = re.compile(r"^[0-9a-f]{40}$")


# ------------------------------------------------------------------ where state lives
def cache_path() -> Path:
    base = os.environ.get("ZGPU_UPDATE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "zgpu")
    return Path(base) / "update_check.json"


def settings_path() -> Path:
    base = os.environ.get("ZGPU_UPDATE_DIR") or os.path.join(
        os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "zgpu")
    return Path(base) / "update.json"


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def notices_enabled() -> bool:
    if os.environ.get("ZGPU_NO_UPDATE_CHECK", "").strip() not in ("", "0", "false", "no"):
        return False
    return _read_json(settings_path()).get("notify", True) is not False


def set_notices(enabled: bool) -> Path:
    path = settings_path()
    data = _read_json(path)
    data["notify"] = bool(enabled)
    _write_json(path, data)
    return path


# ------------------------------------------------------------------ helpers
def parse_version(v: str) -> tuple:
    """'0.10.2' -> (0, 10, 2). Non-numeric parts sort lowest."""
    out = []
    for part in re.split(r"[.+-]", (v or "").strip().lstrip("v")):
        out.append(int(part) if part.isdigit() else -1)
    return tuple(out)


def short(sha: Optional[str]) -> str:
    return (sha or "")[:7] or "?"


def _git(args: list[str], cwd: Optional[Path] = None, timeout: float = 60) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "LC_ALL": "C"}
    return subprocess.run(["git", *args], cwd=str(cwd) if cwd else None, env=env, text=True,
                          capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)


def _git_out(args: list[str], cwd: Optional[Path] = None, timeout: float = 60) -> Optional[str]:
    try:
        r = _git(args, cwd, timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.rstrip() if r.returncode == 0 else None


def github_slug(url: str) -> Optional[str]:
    m = re.match(r"^(?:git\+)?(?:https?://|ssh://git@|git@)github\.com[/:]([^/]+)/([^/]+?)(?:\.git)?/?$",
                 (url or "").strip())
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _http_get(url: str, accept: Optional[str] = None, timeout: float = NET_TIMEOUT_S) -> Optional[str]:
    req = urllib.request.Request(url, headers={"User-Agent": "zgpu-update-check",
                                               **({"Accept": accept} if accept else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https hosts
            return resp.read(200_000).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - offline / rate limited: just "unknown"
        return None


def remote_version(url: str, ref: str, timeout: float = NET_TIMEOUT_S) -> Optional[str]:
    """__version__ on <ref> of a GitHub repo (raw file), None if unknown/offline."""
    slug = github_slug(url)
    if not slug:
        return None
    text = _http_get(f"https://raw.githubusercontent.com/{slug}/{ref}/src/__init__.py", timeout=timeout)
    m = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", text or "")
    return m.group(1) if m else None


def remote_head(url: str, ref: str, timeout: float = NET_TIMEOUT_S) -> Optional[str]:
    """Commit that <ref> (branch or tag) points to on the remote; None if offline/unknown."""
    if _SHA.match(ref or ""):
        return ref
    out = _git_out(["ls-remote", url, f"refs/heads/{ref}", f"refs/tags/{ref}", f"refs/tags/{ref}^{{}}"],
                   timeout=timeout)
    if out:
        refs = {name: sha for sha, name in (line.split("\t", 1) for line in out.splitlines() if "\t" in line)}
        for name in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}"):
            if name in refs:
                return refs[name]
    slug = github_slug(url)
    if out is None and slug:  # git missing or blocked: GitHub API (60 requests/hour without a token)
        sha = _http_get(f"https://api.github.com/repos/{slug}/commits/{ref}",
                        accept="application/vnd.github.sha", timeout=timeout)
        if sha and _SHA.match(sha.strip()):
            return sha.strip()
    return None


# ------------------------------------------------------------------ how was zgpu installed?
@dataclass
class InstallInfo:
    method: str                      # clone | git | unknown
    version: str = __version__
    commit: Optional[str] = None
    url: Optional[str] = None        # git remote URL
    ref: Optional[str] = None        # branch / tag being followed
    root: Optional[str] = None       # clone folder
    installer: Optional[str] = None  # uv | pipx | pip (git installs)
    pip_user: bool = False
    editable_installed: bool = False
    extras: list = field(default_factory=list)
    detail: str = ""

    def describe(self) -> str:
        if self.method == "clone":
            return f"git clone at {self.root} (branch {self.ref or '?'})"
        if self.method == "git":
            return f"{self.installer} install from {self.url}@{self.ref}"
        return self.detail or "unknown install"


def _distribution():
    try:
        from importlib.metadata import PackageNotFoundError, distribution
    except ImportError:  # pragma: no cover
        return None
    try:
        return distribution(DIST)
    except PackageNotFoundError:
        return None


def _have(dist_name: str) -> bool:
    try:
        from importlib.metadata import PackageNotFoundError, distribution

        distribution(dist_name)
        return True
    except (ImportError, PackageNotFoundError):
        return False


def _installer() -> str:
    parts = [p.lower() for p in Path(sys.prefix).resolve().parts]
    if "tools" in parts and any(p in ("uv", ".uv") or p.startswith("uv") for p in parts):
        return "uv"
    if os.environ.get("UV_TOOL_DIR") and str(Path(sys.prefix).resolve()).startswith(
            str(Path(os.environ["UV_TOOL_DIR"]).expanduser().resolve())):
        return "uv"
    if "pipx" in parts and "venvs" in parts:
        return "pipx"
    return "pip"


def _clone_root(start: Path) -> Optional[Path]:
    root = start.parent  # src/ -> repo root
    if (root / ".git").exists() and (root / "pyproject.toml").is_file():
        text = (root / "pyproject.toml").read_text(encoding="utf-8", errors="replace")
        if f'name = "{DIST}"' in text:
            return root
    return None


def detect_install() -> InstallInfo:
    here = Path(__file__).resolve().parent
    dist = _distribution()
    direct = {}
    if dist is not None:
        try:
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
        except ValueError:
            direct = {}
    root = _clone_root(here)
    if root is not None:
        info = InstallInfo("clone", root=str(root))
        info.commit = _git_out(["rev-parse", "HEAD"], root, 15)
        info.ref = _git_out(["symbolic-ref", "--short", "-q", "HEAD"], root, 15)
        upstream = _git_out(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], root, 15)
        if upstream and "/" in upstream:
            remote_name = upstream.split("/", 1)[0]
            info.url = _git_out(["remote", "get-url", remote_name], root, 15)
        # Only reinstall when the installed package really is this clone (pip install -e .).
        dir_info = direct.get("dir_info") or {}
        url = str(direct.get("url") or "")
        if dir_info.get("editable") and url.startswith("file:"):
            from urllib.parse import unquote, urlparse

            info.editable_installed = Path(unquote(urlparse(url).path)).resolve() == root.resolve()
        return info
    vcs = direct.get("vcs_info") or {}
    if vcs.get("vcs") == "git":
        info = InstallInfo("git", url=direct.get("url"), commit=vcs.get("commit_id"),
                           ref=vcs.get("requested_revision") or DEFAULT_REF, installer=_installer())
        if dist is not None:
            info.version = dist.version
        info.extras = [extra for extra, pkg in EXTRA_MARKERS.items() if _have(pkg)]
        info.pip_user = (info.installer == "pip" and sys.prefix == sys.base_prefix
                         and dist is not None and str(Path(str(dist.locate_file(""))).resolve()).startswith(
                             str(Path(site.getusersitepackages()).resolve())))
        return info
    if (direct.get("dir_info") or {}).get("editable"):
        return InstallInfo("unknown", detail="editable install without a git folder")
    if dist is None:
        return InstallInfo("unknown", detail="running from source, not installed")
    return InstallInfo("unknown", detail="installed from a file or package index")


# ------------------------------------------------------------------ check
def check(fetch: bool = False, timeout: float = NET_TIMEOUT_S, ref: Optional[str] = None) -> dict:
    """Is a newer zgpu available? fetch=True lets a clone run `git fetch` (only updates
    remote-tracking refs); the background check uses read-only `git ls-remote`."""
    info = detect_install()
    if ref and info.method == "git":
        info.ref = ref
    res = {"method": info.method, "install": info.describe(), "installed_version": info.version,
           "installed_commit": info.commit, "ref": info.ref, "url": info.url,
           "latest_version": None, "latest_commit": None, "update_available": False,
           "behind": None, "ahead": None, "error": None, "checked_at": int(time.time())}
    if info.method == "unknown":
        res["error"] = f"can't tell how to update ({info.detail}); reinstall with install.sh"
        return res
    if info.method == "git" and _SHA.match(info.ref or ""):
        res.update(latest_commit=info.ref, latest_version=info.version,
                   error="pinned to a commit; use `zgpu update --ref main` to follow main")
        return res
    if info.method == "clone":
        root = Path(info.root)
        if not info.url or not info.ref:
            res["error"] = "this clone's branch has no upstream (git branch -u origin/main)"
            return res
        if fetch:
            if _git_out(["fetch", "--quiet"], root, timeout=max(timeout, 60)) is None:
                res["error"] = "git fetch failed (offline?)"
                return res
            latest = _git_out(["rev-parse", "@{u}"], root, 15)
        else:
            latest = remote_head(info.url, _upstream_branch(root) or info.ref, timeout)
        if not latest:
            res["error"] = "could not reach the remote (offline?)"
            return res
        res["latest_commit"] = latest
        if _git_out(["cat-file", "-e", f"{latest}^{{commit}}"], root, 15) is not None:
            counts = _git_out(["rev-list", "--left-right", "--count", f"HEAD...{latest}"], root, 15)
            if counts:
                ahead, behind = (int(x) for x in counts.split())
                res.update(ahead=ahead, behind=behind, update_available=behind > 0)
            text = _git_out(["show", f"{latest}:src/__init__.py"], root, 15) or ""
            m = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", text)
            res["latest_version"] = m.group(1) if m else None
        else:  # not fetched yet: the remote has commits we don't have
            res["update_available"] = latest != info.commit
            res["latest_version"] = remote_version(info.url, _upstream_branch(root) or info.ref, timeout)
        return res
    latest = remote_head(info.url, info.ref, timeout)
    if not latest:
        res["error"] = "could not reach the remote (offline?)"
        return res
    res["latest_commit"] = latest
    res["latest_version"] = remote_version(info.url, info.ref, timeout)
    res["update_available"] = latest != info.commit or (
        res["latest_version"] is not None and parse_version(res["latest_version"]) > parse_version(info.version))
    return res


def _upstream_branch(root: Path) -> Optional[str]:
    up = _git_out(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], root, 15)
    return up.split("/", 1)[1] if up and "/" in up else None


# ------------------------------------------------------------------ update
class UpdateError(RuntimeError):
    pass


def _run(cmd: list[str], echo: Callable[[str], None], cwd: Optional[Path] = None) -> None:
    echo("$ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise UpdateError(f"command failed (exit {r.returncode}): {' '.join(cmd)}")


def _pip_cmd(editable_root: Optional[Path] = None, spec: Optional[str] = None,
             user: bool = False) -> list[list[str]]:
    """Reinstall commands for the running interpreter's environment (pip, or uv pip when
    the venv has no pip)."""
    has_pip = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True,
                             stdin=subprocess.DEVNULL).returncode == 0
    if has_pip:
        base = [sys.executable, "-m", "pip", "install", "-q"] + (["--user"] if user else [])
    elif _which("uv"):
        base = ["uv", "pip", "install", "-q", "--python", sys.executable]
    else:
        raise UpdateError("neither pip nor uv is available to reinstall zgpu")
    if editable_root is not None:
        return [base + ["-e", str(editable_root)]]
    # Force a fresh build of zgpu itself (same version number, new commit), then let the
    # resolver add any new dependency.
    return [base + ["--upgrade", "--force-reinstall", "--no-deps", spec], base + [spec]]


def _which(name: str) -> Optional[str]:
    from shutil import which

    return which(name)


def installed_now() -> dict:
    """Version/commit of zgpu in this environment, read in a fresh interpreter (after an update)."""
    snippet = ("import json\nfrom importlib.metadata import distribution\n"
               f"d = distribution({DIST!r})\n"
               "u = json.loads(d.read_text('direct_url.json') or '{}')\n"
               "print(json.dumps({'version': d.version, 'commit': (u.get('vcs_info') or {}).get('commit_id')}))")
    try:
        r = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
    except Exception:  # noqa: BLE001
        return {}


def update(echo: Callable[[str], None], ref: Optional[str] = None, dry_run: bool = False) -> dict:
    """Update zgpu in place. Returns {'old': (version, commit), 'new': (...), 'changed': bool}."""
    info = detect_install()
    old = (info.version, info.commit)
    if info.method == "unknown":
        raise UpdateError(f"can't tell how zgpu was installed ({info.detail}). Reinstall with:\n"
                          f"  curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash")
    if info.method == "clone":
        return _update_clone(info, echo, ref, dry_run, old)
    return _update_git(info, echo, ref, dry_run, old)


def _update_clone(info: InstallInfo, echo, ref, dry_run, old) -> dict:
    root = Path(info.root)
    if ref:
        raise UpdateError(f"--ref is for installs from GitHub. In a clone, switch branches with git: "
                          f"git -C {root} switch {ref}")
    dirty = _git_out(["status", "--porcelain", "--untracked-files=no"], root, 30)
    if dirty is None:
        raise UpdateError("git status failed in " + str(root))
    if dirty:
        files = "\n".join("  " + line for line in dirty.splitlines()[:15])
        raise UpdateError(f"{root} has local changes, so nothing was updated:\n{files}\n"
                          "Commit them, or put them aside and bring them back after the update:\n"
                          "  git stash && zgpu update && git stash pop")
    if not info.ref:
        raise UpdateError(f"{root} is not on a branch (detached HEAD). Run: git -C {root} switch main")
    if not _upstream_branch(root):
        raise UpdateError(f"branch {info.ref} has no upstream. Run: git -C {root} branch -u origin/{info.ref}")
    echo(f"Updating the clone at {root} (branch {info.ref}) with git pull --ff-only")
    if dry_run:
        return {"old": old, "new": old, "changed": False, "dry_run": True}
    r = _git(["pull", "--ff-only", "--quiet"], root, timeout=600)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()[-3:]
        raise UpdateError("git pull --ff-only failed (your branch and the remote have diverged, or you are "
                          "offline):\n  " + "\n  ".join(msg))
    new_commit = _git_out(["rev-parse", "HEAD"], root, 15)
    text = (root / "src" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", text)
    new = (m.group(1) if m else info.version, new_commit)
    changed = new_commit != info.commit
    if changed:
        log = _git_out(["log", "--oneline", "--no-decorate", f"{info.commit}..{new_commit}"], root, 30) or ""
        lines = log.splitlines()
        for line in lines[:10]:
            echo("  " + line)
        if len(lines) > 10:
            echo(f"  ... and {len(lines) - 10} more")
        deps_changed = _git(["diff", "--quiet", info.commit, new_commit, "--", "pyproject.toml"],
                            root, 30).returncode != 0
        if deps_changed and info.editable_installed:
            echo("pyproject.toml changed: reinstalling dependencies")
            if os.name == "nt":
                echo(f"Windows: run this yourself after zgpu exits:  py -m pip install -e \"{root}\"")
            else:
                for cmd in _pip_cmd(editable_root=root):
                    _run(cmd, echo)
        elif deps_changed:
            echo(f"pyproject.toml changed: run `pip install -e {root}` in the environment that runs zgpu")
    return {"old": old, "new": new, "changed": changed}


def _update_git(info: InstallInfo, echo, ref, dry_run, old) -> dict:
    target_ref = ref or info.ref or DEFAULT_REF
    url = info.url or DEFAULT_REPO
    extras = f"[{','.join(info.extras)}]" if info.extras else ""
    spec = f"{DIST}{extras} @ git+{url}@{target_ref}"
    if info.installer == "uv":
        cmds = [["uv", "tool", "install", "--force", "--refresh-package", DIST, "--reinstall-package", DIST, spec]]
        if not _which("uv"):
            raise UpdateError("zgpu was installed with `uv tool`, but uv is not on PATH")
    elif info.installer == "pipx":
        cmds = [["pipx", "install", "--force", spec]]
        if not _which("pipx"):
            raise UpdateError("zgpu was installed with pipx, but pipx is not on PATH")
    else:
        cmds = None
    echo(f"Updating zgpu from {url}@{target_ref} ({info.installer})")
    if os.name == "nt":
        shown = cmds or [["py", "-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps", spec]]
        echo("Windows can't replace zgpu.exe while it is running. Close this and run:")
        for c in shown:
            echo("  " + " ".join(f'"{a}"' if " " in a else a for a in c))
        return {"old": old, "new": old, "changed": False, "manual": True}
    if dry_run:
        for c in cmds or _pip_cmd(spec=spec, user=info.pip_user):
            echo("  would run: " + " ".join(c))
        return {"old": old, "new": old, "changed": False, "dry_run": True}
    for c in cmds or _pip_cmd(spec=spec, user=info.pip_user):
        _run(c, echo)
    now = installed_now()
    new = (now.get("version") or "?", now.get("commit"))
    return {"old": old, "new": new, "changed": new != old}


# ------------------------------------------------------------------ background notice
def refresh_cache(timeout: float = NET_TIMEOUT_S) -> dict:
    """Run a check and store it (called in a detached process, or after `zgpu update`)."""
    try:
        res = check(fetch=False, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - a background check must never fail loudly
        res = {"error": str(exc)[:200], "checked_at": int(time.time()), "update_available": False}
    try:
        _write_json(cache_path(), res)
    except OSError:
        pass
    return res


def _spawn_refresh() -> None:
    module = __name__  # zgpu.updater when installed, src.updater from a source tree
    code = f"import importlib; importlib.import_module({module!r}).refresh_cache()"
    kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                  close_fds=True)
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([sys.executable, "-c", code], **kwargs)  # noqa: S603


def _current_commit(method: str) -> Optional[str]:
    if method == "clone":
        root = _clone_root(Path(__file__).resolve().parent)
        return _git_out(["rev-parse", "HEAD"], root, 5) if root else None
    dist = _distribution()
    if dist is None:
        return None
    try:
        return (json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info") or {}).get("commit_id")
    except ValueError:
        return None


def notice_text(cache: dict, current_commit: Optional[str]) -> Optional[str]:
    if not cache.get("update_available") or cache.get("error"):
        return None
    if current_commit and cache.get("installed_commit") and current_commit != cache["installed_commit"]:
        return None  # zgpu changed since the check; the next check decides
    if current_commit and current_commit == cache.get("latest_commit"):
        return None
    new = cache.get("latest_version") or short(cache.get("latest_commit"))
    return (f"zgpu: a newer version is available ({cache.get('installed_version') or __version__} -> {new}). "
            "Run: zgpu update   (hide this: zgpu update --notify off)")


def maybe_notify(stream=None, interactive: Optional[bool] = None, now: Optional[float] = None) -> Optional[str]:
    """Print the cached notice and start a background check when the cache is a day old.
    Silent unless stderr is a terminal; never raises; never touches the network here."""
    stream = stream or sys.stderr
    try:
        if interactive is None:
            interactive = bool(getattr(stream, "isatty", lambda: False)()) and not os.environ.get("CI")
        if not interactive or not notices_enabled():
            return None
        path = cache_path()
        cache = _read_json(path)
        now = time.time() if now is None else now
        method = cache.get("method") or detect_install().method
        if method == "unknown":
            return None
        msg = notice_text(cache, _current_commit(method))
        if msg:
            stream.write(msg + "\n")
        last = max(cache.get("checked_at", 0) or 0, cache.get("started_at", 0) or 0)
        if now - last >= CHECK_EVERY_S:
            cache["started_at"] = int(now)  # mark first so parallel commands don't all spawn
            _write_json(path, cache)
            _spawn_refresh()
        return msg
    except Exception:  # noqa: BLE001 - the notice must never break a command
        return None


def as_json(obj) -> str:
    if isinstance(obj, InstallInfo):
        obj = asdict(obj)
    return json.dumps(obj, indent=2, ensure_ascii=False)
