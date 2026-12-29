"""Download a dataset on the Colab VM straight into Google Drive (self-contained script).

`zgpu data fetch` uploads this file to a short CPU runtime with Drive mounted and
runs it there, so the data never passes through your machine:

    python fetch_remote.py --kind http|gdrive|hf|kaggle|kaggle-comp --ref REF --dest /content/drive/MyDrive/...

It downloads to the VM's local disk first (fast), extracts archives safely, then
copies the result into the Drive folder. Only the standard library is needed for
http; gdown / huggingface_hub / kaggle are pip-installed on the VM when used.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
MARKER = "ZGPU_FETCH_JSON="


def log(msg: str) -> None:
    print(f"[fetch] {msg}", flush=True)


def pip_install(*pkgs: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def is_archive(p: Path) -> bool:
    return p.name.lower().endswith(ARCHIVE_SUFFIXES)


def safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for m in zf.namelist():
                if not (dest / m).resolve().is_relative_to(dest):
                    raise RuntimeError(f"unsafe path in {archive.name}: {m}")
            zf.extractall(dest)
    else:
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                if m.issym() or m.islnk() or not (dest / m.name).resolve().is_relative_to(dest):
                    raise RuntimeError(f"unsafe entry in {archive.name}: {m.name}")
            tf.extractall(dest)


def http_download(url: str, out_dir: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "zgpu-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        name = None
        cd = resp.headers.get("Content-Disposition") or ""
        if "filename=" in cd:
            name = cd.split("filename=")[-1].strip('"; ')
        if not name:
            name = Path(urllib.parse.urlparse(resp.geturl()).path).name or "download"
        name = Path(name).name  # never let the server pick a path
        target = out_dir / name
        total = int(resp.headers.get("Content-Length") or 0)
        done, last = 0, time.time()
        with open(target, "wb") as fh:
            while True:
                chunk = resp.read(8 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if time.time() - last > 10:
                    pct = f" ({100 * done / total:.0f}%)" if total else ""
                    log(f"{done / 1e6:.0f} MB{pct}")
                    last = time.time()
    log(f"downloaded {name} ({done / 1e6:.1f} MB)")
    return target


def fetch(kind: str, ref: str, work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    if kind == "http":
        http_download(ref, work)
    elif kind == "gdrive":
        pip_install("gdown")
        import gdown

        if ref.startswith("folder:"):
            gdown.download_folder(id=ref[len("folder:"):], output=str(work), quiet=False)
        else:
            gdown.download(id=ref, output=str(work) + os.sep, quiet=False)
    elif kind == "hf":
        pip_install("huggingface_hub")
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=ref, repo_type="dataset", local_dir=str(work))
        shutil.rmtree(work / ".cache", ignore_errors=True)
    elif kind in {"kaggle", "kaggle-comp"}:
        if not any(Path("~/.kaggle", f).expanduser().exists() for f in ("kaggle.json", "access_token")):
            raise RuntimeError("Kaggle token missing on the VM (run `zgpu auth --kaggle-json <file>`)")
        pip_install("kaggle")
        args = (["datasets", "download", "-d", ref] if kind == "kaggle"
                else ["competitions", "download", "-c", ref])
        subprocess.run(["kaggle", *args, "-p", str(work)], check=True)
    else:
        raise ValueError(f"unknown source kind {kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--keep-archive", action="store_true")
    ap.add_argument("--work", default="/content/zgpu_fetch")
    args = ap.parse_args()

    work, dest = Path(args.work), Path(args.dest)
    shutil.rmtree(work, ignore_errors=True)
    fetch(args.kind, args.ref, work)

    if not args.no_extract:
        for arc in [p for p in work.rglob("*") if p.is_file() and is_archive(p)]:
            log(f"extracting {arc.name}")
            safe_extract(arc, arc.parent)
            if not args.keep_archive:
                arc.unlink()

    files = [p for p in work.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    log(f"copying {len(files)} file(s), {total / 1e6:.1f} MB -> {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work, dest, dirs_exist_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    print(MARKER + json.dumps({"dest": str(dest), "n_files": len(files), "bytes": total}), flush=True)


if __name__ == "__main__":
    main()
