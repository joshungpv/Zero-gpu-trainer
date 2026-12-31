"""One-time authentication for Google Colab (official `colab` CLI) and Google Drive.

Everything lives in ~/.zgpu/ (directory 0700, files 0600) or the OS keyring,
outside the repository. Nothing here ever prints a token.

  ~/.zgpu/auth.json          non-secret state: what was verified, Drive backend, local Drive folder
  ~/.zgpu/client_secret.json your own OAuth client (only for drive backend "api")
  keyring "zgpu"/"drive_token"  Drive API token (fallback file ~/.zgpu/drive_token.json, 0600)

The Colab CLI keeps its own OAuth token in the OS keyring (service
"google-colab-cli"); zgpu only checks that it exists and never copies it.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
KEYRING_SERVICE = "zgpu"
KEYRING_DRIVE_USER = "drive_token"
COLAB_KEYRING_SERVICE = "google-colab-cli"
COLAB_KEYRING_USER = "oauth_token"
COLAB_LEGACY_TOKEN = Path("~/.config/colab-cli/token.json").expanduser()


def zgpu_home() -> Path:
    home = Path(os.environ.get("ZGPU_HOME", "~/.zgpu")).expanduser()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(home, 0o700)
    except OSError:
        pass
    return home


def _write_private(path: Path, text: str) -> None:
    """Write a file readable only by the owner (0600), created that way from the start."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(path, 0o600)


def file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def load_state() -> dict[str, Any]:
    path = zgpu_home() / "auth.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_state(state: dict[str, Any]) -> Path:
    path = zgpu_home() / "auth.json"
    _write_private(path, json.dumps(state, indent=2))
    return path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ keyring helpers
def _keyring():
    try:
        import keyring
        from keyring.backends.fail import Keyring as FailKeyring

        if isinstance(keyring.get_keyring(), FailKeyring):
            return None
        return keyring
    except Exception:
        return None


def _secret_exists(service: str, user: str) -> bool:
    kr = _keyring()
    if kr is None:
        return False
    try:
        return kr.get_password(service, user) is not None
    except Exception:
        return False


# ------------------------------------------------------------------ Colab CLI
def colab_cli_path() -> str | None:
    return shutil.which(os.environ.get("ZGPU_COLAB_BIN", "colab"))


def colab_cli_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("google-colab-cli")
    except Exception:
        return None


def colab_token_present() -> bool:
    # The keyring may be unreadable from here (e.g. WSL); a login verified by `zgpu auth`
    # counts too. `zgpu auth --check --verify-remote` asks Colab for real.
    return (_secret_exists(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USER)
            or COLAB_LEGACY_TOKEN.exists()
            or bool(load_state().get("colab", {}).get("verified_at")))


def _colab_cmd(path: str, use_adc: bool, *args: str) -> list[str]:
    return [path, "--auth", "adc" if use_adc else "oauth2", *args]


def colab_login_works(path: str, use_adc: bool = False, timeout: int = 120) -> bool:
    """Silent check. stdin is /dev/null, so a missing login fails fast instead of waiting
    for an authorization code nobody can see."""
    try:
        r = subprocess.run(_colab_cmd(path, use_adc, "sessions"), text=True, capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0


def setup_colab(echo=print, use_adc: bool = False) -> bool:
    """Make sure the `colab` CLI is installed and logged in.

    google-colab-cli does not open a browser: it prints a Google sign-in link and waits
    for the authorization code shown after you approve. That exchange must reach your
    terminal, so the login runs with the terminal attached (nothing captured)."""
    path = colab_cli_path()
    if not path:
        echo("Google Colab CLI is not installed. Install it (Linux/macOS, Python >= 3.12):\n"
             "    pip install google-colab-cli      # or: uv tool install google-colab-cli\n"
             "then run `zgpu auth` again.")
        return False

    if colab_login_works(path, use_adc):
        ok = True
        echo("Colab CLI: already logged in.")
    elif use_adc:
        ok = colab_login_works(path, use_adc=True)
        if not ok:
            echo("Colab CLI with ADC failed. Run first:\n  gcloud auth application-default login --scopes="
                 "openid,https://www.googleapis.com/auth/cloud-platform,"
                 "https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory")
    else:
        echo("Colab CLI login: it prints a link below (no browser window opens by itself).\n"
             "  1. Open the link in any browser (also fine on another device).\n"
             "  2. Sign in with your Google account and allow access.\n"
             "  3. Copy the code Google shows and paste it here, then press Enter.\n")
        r = subprocess.run(_colab_cmd(path, False, "sessions"))  # terminal attached: link + prompt visible
        ok = r.returncode == 0 and colab_login_works(path)
        if not ok:
            echo("Colab login did not finish. Try `colab sessions` directly, then `zgpu auth` again.")
    if not ok:
        return False
    state = load_state()
    state["colab"] = {"verified_at": _now(), "cli": path, "cli_version": colab_cli_version(),
                      "auth_mode": "adc" if use_adc else "oauth2"}
    save_state(state)
    echo("Colab CLI: logged in.")
    return True


# ------------------------------------------------------------------ Drive
def _drive_token_file() -> Path:
    return zgpu_home() / "drive_token.json"


def _save_drive_token(token_json: str) -> str:
    kr = _keyring()
    if kr is not None:
        try:
            kr.set_password(KEYRING_SERVICE, KEYRING_DRIVE_USER, token_json)
            if _drive_token_file().exists():
                _drive_token_file().unlink()
            return "keyring"
        except Exception:
            pass
    _write_private(_drive_token_file(), token_json)
    return "file"


def _load_drive_token() -> str | None:
    kr = _keyring()
    if kr is not None:
        try:
            value = kr.get_password(KEYRING_SERVICE, KEYRING_DRIVE_USER)
            if value:
                return value
        except Exception:
            pass
    f = _drive_token_file()
    return f.read_text(encoding="utf-8") if f.exists() else None


def drive_service():
    """Return an authorised Drive API client (drive backend "api")."""
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError("Drive backend 'api' needs: pip install -e '.[drive]'") from exc
    token = _load_drive_token()
    if not token:
        raise RuntimeError("No Drive token. Run `zgpu auth --drive-backend api`.")
    creds = Credentials.from_authorized_user_info(json.loads(token), DRIVE_SCOPES)
    if not creds.valid and creds.refresh_token:
        creds.refresh(Request())
        _save_drive_token(creds.to_json())
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def setup_drive_api(client_secret: str | None, echo=print) -> bool:
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        echo("Drive backend 'api' needs extra packages: pip install -e '.[drive]'")
        return False
    secret_path = zgpu_home() / "client_secret.json"
    if client_secret:
        src = Path(client_secret).expanduser()
        if not src.exists():
            echo(f"OAuth client file not found: {src}")
            return False
        _write_private(secret_path, src.read_text(encoding="utf-8"))
    if not secret_path.exists():
        echo("Drive API needs your own OAuth client (Google Cloud Console > APIs & Services >\n"
             "Credentials > Create OAuth client ID > Desktop app, with the Drive API enabled).\n"
             "Download the JSON and run: zgpu auth --drive-backend api --client-secret <file.json>")
        return False
    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), DRIVE_SCOPES)
    echo("Drive login: a browser should open. If it does not (SSH, WSL without a browser),\n"
         "open the link printed below in a browser on this same machine.")
    try:
        creds = flow.run_local_server(port=0, open_browser=True,
                                      authorization_prompt_message="Open this link to sign in: {url}")
    except Exception as exc:  # noqa: BLE001
        echo(f"Drive login failed: {_redact(str(exc))}")
        creds = None
    if creds is None:
        echo("Drive login was not completed.")
        return False
    where = _save_drive_token(creds.to_json())
    try:
        drive_service().about().get(fields="user(displayName)").execute()
    except Exception as exc:
        echo(f"Drive API check failed: {_redact(str(exc))}")
        return False
    state = load_state()
    state["drive"] = {"backend": "api", "verified_at": _now(), "token_store": where}
    save_state(state)
    echo(f"Drive API: connected (token stored in {'OS keyring' if where == 'keyring' else '~/.zgpu/ (0600)'}).")
    return True


def setup_drive_local(local_root: str, echo=print) -> bool:
    root = Path(local_root).expanduser()
    if not root.is_dir():
        echo(f"Folder not found: {root}. Point --drive-local-root at your Google Drive for desktop folder.")
        return False
    state = load_state()
    state["drive"] = {"backend": "local", "local_root": str(root), "verified_at": _now()}
    save_state(state)
    echo(f"Drive: using the local Drive folder {root}")
    return True


def setup_drive_colab(echo=print) -> bool:
    state = load_state()
    state["drive"] = {"backend": "colab", "verified_at": _now()}
    save_state(state)
    echo("Drive: read through Colab (Drive is mounted on the Colab VM with the same Google login).\n"
         "The first mount on a new VM may print a consent link: open it and press Enter.")
    return True


# ------------------------------------------------------------------ Kaggle (optional)
KEYRING_KAGGLE_USER = "kaggle_json"


def _kaggle_slot(profile: str | None) -> tuple[str, Path]:
    """Keyring user name and fallback file for the default account or a named profile."""
    if not profile:
        return KEYRING_KAGGLE_USER, zgpu_home() / "kaggle.json"
    from .profiles import profile_dir

    return f"{KEYRING_KAGGLE_USER}@{profile}", profile_dir(profile, create=True) / "kaggle.json"


def setup_kaggle(kaggle_json: str, echo=print, profile: str | None = None) -> bool:
    """Store the Kaggle API token (kaggle.json) in the keyring or ~/.zgpu/kaggle.json (0600).
    With a profile: keyring user kaggle_json@<profile>, else ~/.zgpu/profiles/<profile>/kaggle.json."""
    src = Path(kaggle_json).expanduser()
    try:
        raw = src.read_text(encoding="utf-8").strip()
        if raw.startswith("KGAT_"):  # a new-style API token saved as plain text (~/.kaggle/access_token)
            data = {"username": None, "key": raw}
        else:
            data = json.loads(raw)
            if not {"username", "key"} <= set(data):
                raise ValueError("needs 'username' and 'key'")
    except (OSError, ValueError) as exc:
        echo(f"Not a valid kaggle.json ({exc}). Download it from kaggle.com > Settings > API.")
        return False
    if data["username"] is None:
        echo("Saved a KGAT_ API token. For `--target kaggle`, also set kaggle.username in config/experiment.yaml.")
    text = json.dumps({"username": data["username"], "key": data["key"]})
    user, fallback = _kaggle_slot(profile)
    if profile and data["username"]:
        from .profiles import kaggle_account_in_use

        other = kaggle_account_in_use(str(data["username"]), exclude=profile)
        if other:
            echo(f"This Kaggle account ({data['username']}) is already saved as {other}. One profile per "
                 "account: zgpu does not keep the same account twice.")
            return False
    where = "file"
    kr = _keyring()
    if kr is not None:
        try:
            kr.set_password(KEYRING_SERVICE, user, text)
            where = "keyring"
        except Exception:
            pass
    if where == "file":
        _write_private(fallback, text)
    if profile:
        from .profiles import update_profile

        update_profile(profile, kaggle={"verified_at": _now(), "token_store": where,
                                        "username": data["username"]})
        shown = f"~/.zgpu/profiles/{profile}/kaggle.json, 0600"
    else:
        state = load_state()
        state["kaggle"] = {"verified_at": _now(), "token_store": where}
        save_state(state)
        shown = "~/.zgpu/kaggle.json, 0600"
    echo(f"Kaggle token saved{' for profile ' + profile if profile else ''} "
         f"({'OS keyring' if where == 'keyring' else shown}). You can delete the downloaded kaggle.json.")
    return True


def load_kaggle_token(profile: str | None = None) -> str | None:
    user, f = _kaggle_slot(profile)
    kr = _keyring()
    if kr is not None:
        try:
            value = kr.get_password(KEYRING_SERVICE, user)
            if value:
                return value
        except Exception:
            pass
    return f.read_text(encoding="utf-8") if f.exists() else None


def guess_drive_desktop_root() -> str | None:
    home = Path.home()
    candidates = list((home / "Library" / "CloudStorage").glob("GoogleDrive-*/My Drive")) + [
        home / "Google Drive" / "My Drive", home / "My Drive", Path("/Volumes/GoogleDrive/My Drive"),
    ]
    for c in candidates:
        if c.is_dir():
            return str(c)
    return None


# ------------------------------------------------------------------ check
def check(verify_remote: bool = False) -> dict[str, Any]:
    """Quick, non-interactive status. Never opens a browser unless verify_remote=True."""
    state = load_state()
    home = zgpu_home()
    report: dict[str, Any] = {"home": str(home), "home_mode": oct(file_mode(home))}
    cli = colab_cli_path()
    report["colab"] = {
        "cli_installed": bool(cli), "cli_version": colab_cli_version(),
        "token_present": colab_token_present(),
        "verified_at": state.get("colab", {}).get("verified_at"),
    }
    if verify_remote and cli:
        report["colab"]["remote_ok"] = colab_login_works(
            cli, state.get("colab", {}).get("auth_mode") == "adc")
    drive = state.get("drive", {})
    backend = drive.get("backend")
    d: dict[str, Any] = {"backend": backend, "verified_at": drive.get("verified_at")}
    if backend == "local":
        d["ok"] = Path(drive.get("local_root", "")).is_dir()
        d["local_root"] = drive.get("local_root")
    elif backend == "api":
        d["ok"] = _load_drive_token() is not None
        d["token_store"] = drive.get("token_store")
    elif backend == "colab":
        d["ok"] = report["colab"]["token_present"]
    else:
        d["ok"] = False
    report["drive"] = d
    report["kaggle"] = {"token_present": load_kaggle_token() is not None}
    bad_files = [p.name for p in home.iterdir() if p.is_file() and file_mode(p) & 0o077]
    report["insecure_files"] = bad_files
    report["ok"] = bool(report["colab"]["cli_installed"] and report["colab"]["token_present"]
                        and d["ok"] and not bad_files)
    return report


def logout(echo=print) -> None:
    kr = _keyring()
    if kr is not None:
        try:
            kr.delete_password(KEYRING_SERVICE, KEYRING_DRIVE_USER)
        except Exception:
            pass
    if kr is not None:
        try:
            kr.delete_password(KEYRING_SERVICE, "kaggle_json")
        except Exception:
            pass
    for name in ("drive_token.json", "auth.json", "client_secret.json", "kaggle.json"):
        p = zgpu_home() / name
        if p.exists():
            p.unlink()
    echo("zgpu credentials removed from ~/.zgpu/ and the keyring. (Colab CLI: run `colab logout`.)")


def _redact(text: str) -> str:
    import re

    text = re.sub(r"(ya29\.[\w\-.]+)", "[REDACTED]", text or "")
    text = re.sub(r'("?(access_token|refresh_token|id_token|client_secret|token)"?\s*[:=]\s*)"?[^",\s]+',
                  r"\1[REDACTED]", text, flags=re.I)
    return text.strip()
