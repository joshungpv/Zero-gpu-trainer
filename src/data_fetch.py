"""`zgpu data fetch`: download a dataset from a link straight into Google Drive via Colab.

A short CPU runtime with Drive mounted does the download (Google's network, not
yours), extracts archives, copies into the target Drive folder, and is always
stopped in a `finally` block. Supported links:

  https://...                                   any direct file link (zip/tar/csv/...)
  https://drive.google.com/file/d/<id>/...      Google Drive file (also ...?id=<id>)
  https://drive.google.com/drive/folders/<id>   Google Drive folder
  https://huggingface.co/datasets/<org>/<name>  or  hf:<org>/<name>
  https://www.kaggle.com/datasets/<owner>/<name> or kaggle:<owner>/<name>   (needs your Kaggle token)
  https://www.kaggle.com/competitions/<name>    or kaggle-comp:<name>      (accept the rules on Kaggle first)
"""
from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path

from .colab_client import ColabClient, ColabError
from .config import PACKAGE_DIR

FETCH_MARKER = "ZGPU_FETCH_JSON="
REMOTE_TMP = os.environ.get("ZGPU_REMOTE_TMP", "/content")  # scratch space on the VM
REMOTE_SCRIPT = f"{REMOTE_TMP}/zgpu_fetch.py"
REMOTE_KAGGLE = "/root/.kaggle/kaggle.json"


def classify_url(url: str) -> tuple[str, str]:
    """Return (kind, ref) for fetch_remote.py."""
    u = url.strip()
    for prefix, kind in (("hf:", "hf"), ("kaggle:", "kaggle"), ("kaggle-comp:", "kaggle-comp")):
        if u.startswith(prefix):
            return kind, u[len(prefix):].strip("/")
    m = re.search(r"huggingface\.co/datasets/([^/?#]+/[^/?#]+)", u)
    if m:
        return "hf", m.group(1)
    m = re.search(r"kaggle\.com/datasets/([^/?#]+/[^/?#]+)", u)
    if m:
        return "kaggle", m.group(1)
    m = re.search(r"kaggle\.com/(?:c|competitions)/([^/?#]+)", u)
    if m:
        return "kaggle-comp", m.group(1)
    m = re.search(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]{10,})", u)
    if m:
        return "gdrive", "folder:" + m.group(1)
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:.*&)?id=)([A-Za-z0-9_-]{10,})", u)
    if m:
        return "gdrive", m.group(1)
    if re.match(r"^(https?|file)://", u):
        return "http", u
    raise ValueError(f"Unsupported link: {url}")


def default_target(url: str) -> str:
    kind, ref = classify_url(url)
    base = ref.split(":")[-1].rstrip("/").split("/")[-1].split("?")[0]
    base = re.sub(r"\.(zip|tar|tgz|gz|bz2|xz|csv|parquet)$", "", base, flags=re.I)
    base = re.sub(r"[-_](train|val|valid|test|test-dev|test-challenge|dev)$", "", base, flags=re.I)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", base).strip("-") or "dataset"
    return f"MyDrive/zgpu-datasets/{slug}"


def fetch_to_drive(client: ColabClient, url: str, drive_path: str, extract: bool = True,
                   keep_archive: bool = False, kaggle_token: str | None = None, echo=print) -> dict:
    """Run the download on the (CPU) runtime. The caller creates and stops the runtime."""
    kind, ref = classify_url(url)
    if kind.startswith("kaggle") and not kaggle_token:
        raise ColabError("Kaggle needs your token: zgpu auth --kaggle-json ~/Downloads/kaggle.json")
    dest = client.data_path(drive_path)
    q = shlex.quote
    tmp = REMOTE_TMP if "ZGPU_REMOTE_TMP" in os.environ else client.tmp_dir
    script, kaggle = f"{tmp}/zgpu_fetch.py", client.kaggle_path
    if kaggle_token:  # a new-style KGAT_ token goes in ~/.kaggle/access_token, not kaggle.json
        try:
            key = str(json.loads(kaggle_token).get("key") or "")
        except (ValueError, AttributeError):
            key = ""
        if key.startswith("KGAT_"):
            kaggle, kaggle_token = str(Path(kaggle).parent / "access_token"), key
    client.mount_drive()
    client.upload(PACKAGE_DIR / "fetch_remote.py", script)
    token_file = None
    try:
        if kaggle_token:
            import tempfile

            fd, token_file = tempfile.mkstemp(prefix="zgpu_kaggle_", suffix=".json")
            with os.fdopen(fd, "w") as fh:
                fh.write(kaggle_token)
            client.run_shell(f"mkdir -p {q(str(Path(kaggle).parent))}")
            client.upload(Path(token_file), kaggle)
            client.run_shell(f"chmod 600 {q(kaggle)}")
        found: list[str] = []

        def on_line(line: str) -> None:
            if line.startswith(FETCH_MARKER):
                found.append(line[len(FETCH_MARKER):])
            else:
                echo(line.rstrip("\n"))

        cmd = (f"python {q(script)} --kind {q(kind)} --ref {q(ref)} --dest {q(dest)}"
               f" --work {q(tmp + '/zgpu_fetch')}"
               + ("" if extract else " --no-extract") + (" --keep-archive" if keep_archive else ""))
        rc = client.run_shell(cmd, timeout_s=6 * 3600, on_line=on_line)
        if rc != 0 or not found:
            raise ColabError(f"Download failed (exit {rc}) for {url}")
        result = json.loads(found[-1])
        result.update(kind=kind, drive_path=drive_path)
        return result
    finally:
        if token_file:
            Path(token_file).unlink(missing_ok=True)
        if kaggle_token:  # never leave the token on the VM, even if the runtime is kept
            client.run_shell(f"rm -f {q(kaggle)}")
