"""Account profiles: keep your accounts for different purposes apart (for example a work account whose
Colab plan your company pays for, next to your personal one).

  ~/.zgpu/profiles/<name>/profile.json     what was set up (no secrets), 0600
  ~/.zgpu/profiles/<name>/kaggle.json      Kaggle token if no OS keyring (keyring user kaggle_json@<name>)
  ~/.zgpu/profiles/<name>/gcloud/          Google login for Colab (Application Default Credentials)
  ~/.zgpu/profiles/<name>/colab-sessions.json   that account's Colab CLI session list

The default account (no profile) is unchanged: `zgpu auth`, Colab token in the OS keyring.

Colab: google-colab-cli keeps ONE OAuth token in the keyring, so a second Google account goes through
its `--auth adc` mode with GOOGLE_APPLICATION_CREDENTIALS pointing at that profile's file, and its own
`--config` session file. zgpu only passes these to the `colab` command; it never reads the token.

Not for: more GPU from extra or other people's accounts, free or paid. Colab's FAQ forbids using
multiple accounts to work around resource limits on every runtime; Kaggle allows one account per
person. zgpu refuses to save the same Kaggle account twice.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROFILE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,30}$")
DEFAULT_NAMES = {None, "", "default"}
COLAB_ADC_SCOPES = ",".join([
    "openid", "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email", "https://www.googleapis.com/auth/colaboratory",
])


class ProfileError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize(name: str | None) -> str | None:
    """None for the default account, else a checked profile name."""
    if name in DEFAULT_NAMES:
        return None
    name = str(name).strip().lower()
    if not PROFILE_RE.match(name):
        raise ProfileError(f"Profile name '{name}' must be 1-31 characters: a-z, 0-9, '-' or '_'")
    return name


def profiles_root() -> Path:
    from .auth import zgpu_home

    return zgpu_home() / "profiles"


def profile_dir(name: str, create: bool = False) -> Path:
    name = normalize(name)
    if name is None:
        raise ProfileError("The default account has no profile folder")
    d = profiles_root() / name
    if create:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d.parent, 0o700)
        os.chmod(d, 0o700)
    return d


def exists(name: str | None) -> bool:
    name = normalize(name)
    return name is None or (profiles_root() / name / "profile.json").is_file()


def load_profile(name: str) -> dict[str, Any]:
    f = profile_dir(name) / "profile.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def update_profile(name: str, **sections: Any) -> dict[str, Any]:
    from .auth import _write_private

    d = profile_dir(name, create=True)
    data = load_profile(name) or {"name": normalize(name), "created_at": _now()}
    for key, value in sections.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    _write_private(d / "profile.json", json.dumps(data, indent=2, ensure_ascii=False))
    return data


def list_profiles() -> list[dict[str, Any]]:
    root = profiles_root()
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and PROFILE_RE.match(d.name) and (d / "profile.json").is_file():
            p = load_profile(d.name)
            out.append({"name": d.name,
                        "colab": bool(p.get("colab")) and adc_path(d.name).is_file(),
                        "kaggle": (p.get("kaggle") or {}).get("username") if p.get("kaggle") else None,
                        "note": p.get("note"), "created_at": p.get("created_at")})
    return out


def remove_profile(name: str) -> bool:
    from .auth import KEYRING_KAGGLE_USER, KEYRING_SERVICE, _keyring

    name = normalize(name)
    if name is None:
        raise ProfileError("Use `zgpu auth --logout` for the default account")
    kr = _keyring()
    if kr is not None:
        try:
            kr.delete_password(KEYRING_SERVICE, f"{KEYRING_KAGGLE_USER}@{name}")
        except Exception:
            pass
    d = profiles_root() / name
    if not d.is_dir():
        return False
    shutil.rmtree(d)
    return True


def kaggle_username(profile: str | None) -> str | None:
    from .auth import load_kaggle_token

    raw = load_kaggle_token(profile)
    try:
        return (json.loads(raw) or {}).get("username") if raw else None
    except json.JSONDecodeError:
        return None


def kaggle_account_in_use(username: str, exclude: str | None = None) -> str | None:
    """Where this Kaggle account is already saved ('the default account' / 'profile X'), if anywhere."""
    names: list[str | None] = [None] + [p["name"] for p in list_profiles()]
    for n in names:
        if n == exclude:
            continue
        if (kaggle_username(n) or "").lower() == username.lower():
            return "the default account" if n is None else f"profile '{n}'"
    return None


# ------------------------------------------------------------------ Colab (second Google account)
def adc_path(name: str) -> Path:
    return profile_dir(name) / "gcloud" / "application_default_credentials.json"


def colab_cli_options(profile: str | None) -> tuple[list[str], dict[str, str]]:
    """Extra `colab` global options and environment for a profile (nothing for the default account)."""
    profile = normalize(profile)
    if profile is None:
        return [], {}
    adc = adc_path(profile)
    if not adc.is_file():
        from .colab_client import ColabError

        raise ColabError(f"Profile '{profile}' has no Colab login yet: run `zgpu auth --profile {profile} --colab`")
    return (["--auth", "adc", "--config", str(profile_dir(profile) / "colab-sessions.json")],
            {"GOOGLE_APPLICATION_CREDENTIALS": str(adc)})


def setup_colab_profile(name: str, echo=print, adc_file: str | None = None) -> bool:
    """Log a second Google account in for Colab, kept only in this profile's folder.

    Default: `gcloud auth application-default login` with CLOUDSDK_CONFIG set to the profile folder,
    so your normal gcloud login is not touched. Or --adc-file: an existing ADC user-credentials file."""
    from .auth import _write_private, colab_cli_path

    name = normalize(name)
    if name is None:
        raise ProfileError("Use plain `zgpu auth` for the default account")
    d = profile_dir(name, create=True)
    target = adc_path(name)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if adc_file:
        src = Path(adc_file).expanduser()
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            echo(f"Not a readable credentials file ({exc}).")
            return False
        if data.get("type") != "authorized_user":
            echo("Colab needs a Google user login (type authorized_user), not a service account key.")
            return False
        _write_private(target, json.dumps(data))
    else:
        gcloud = shutil.which(os.environ.get("ZGPU_GCLOUD_BIN", "gcloud"))
        if not gcloud:
            echo("A second Google account for Colab needs the gcloud CLI (https://cloud.google.com/sdk/docs/install),\n"
                 f"or an existing login file: zgpu auth --profile {name} --colab --adc-file FILE")
            return False
        echo(f"Sign in with the Google account for profile '{name}' (only this profile keeps the login).")
        env = {**os.environ, "CLOUDSDK_CONFIG": str(d / "gcloud")}
        r = subprocess.run([gcloud, "auth", "application-default", "login", f"--scopes={COLAB_ADC_SCOPES}"], env=env)
        if r.returncode != 0 or not target.is_file():
            echo("The Google login did not finish.")
            return False
        os.chmod(target, 0o600)
    cli = colab_cli_path()
    ok = False
    if cli:
        args, extra = colab_cli_options(name)
        try:
            r = subprocess.run([cli, *args, "sessions"], env={**os.environ, **extra}, text=True,
                               capture_output=True, stdin=subprocess.DEVNULL, timeout=120)
            ok, why = r.returncode == 0, (r.stderr or r.stdout or "").strip()[-300:]
        except subprocess.TimeoutExpired:
            why = "timed out"
        if not ok:
            echo(f"Saved the login, but the Colab CLI did not accept it yet: {why}")
    else:
        echo("Saved the login. Install the Colab CLI to check it: pip install google-colab-cli")
    update_profile(name, colab={"verified_at": _now() if ok else None, "auth_mode": "adc"})
    if ok:
        echo(f"Colab login saved for profile '{name}'. Use it with: zgpu up -t colab@{name}")
    return bool(ok)
