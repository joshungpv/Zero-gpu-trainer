#!/usr/bin/env python3
"""Copy data between the mounted Google Drive and the Colab VM's local disk.

  python -m zgpu.sync_drive to_local   # Drive dataset -> /content/data (archives extracted)
  python -m zgpu.sync_drive to_drive   # local logs/spec/config -> paths.drive_root
  (scripts/sync_drive.py in the repo is a thin wrapper around this module)

Reading many small files straight from the Drive FUSE mount is slow, so the
dataset is copied once to local disk before training. Tuning state is already
written to Drive after every trial by src/tune.py; `to_drive` adds the run's
flat state files (spec.md, config, logs) next to it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def _is_archive(p: Path) -> bool:
    return p.name.lower().endswith(ARCHIVE_SUFFIXES)


def _safe_extract(archive: Path, dest: Path) -> None:
    """Extract without letting entries escape `dest` (zip-slip / tar-slip)."""
    dest = dest.resolve()
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if not (dest / member).resolve().is_relative_to(dest):
                    raise RuntimeError(f"Unsafe path in {archive.name}: {member}")
            zf.extractall(dest)
    else:
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or not (dest / member.name).resolve().is_relative_to(dest):
                    raise RuntimeError(f"Unsafe entry in {archive.name}: {member.name}")
            tf.extractall(dest)


def _same(src: Path, dst: Path) -> bool:
    return dst.exists() and src.stat().st_size == dst.stat().st_size and \
        int(src.stat().st_mtime) <= int(dst.stat().st_mtime)


def copy_tree(src: Path, dst: Path, extract: bool = False) -> int:
    n = 0
    files = [src] if src.is_file() else [p for p in src.rglob("*") if p.is_file()]
    for f in files:
        rel = f.name if src.is_file() else f.relative_to(src)
        target = dst / rel
        if extract and _is_archive(f):
            marker = dst / f".extracted_{f.name}"
            if not marker.exists():
                print(f"[sync] extracting {rel}")
                _safe_extract(f, target.parent)
                marker.touch()
            continue
        if _same(f, target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        n += 1
    return n


def resolve_drive_data(cfg: dict) -> Path:
    raw_path = os.path.expanduser(str(cfg["data"]["drive_path"]))
    if Path(raw_path).is_absolute() and Path(raw_path).exists():
        return Path(raw_path)
    if Path(str(cfg["data"]["drive_path"])).is_absolute() and Path(cfg["data"]["drive_path"]).exists():
        return Path(cfg["data"]["drive_path"])  # already a filesystem path (mounted or local)
    raw = str(cfg["data"]["drive_path"]).strip().strip("/")
    p = Path("/" + raw) if raw.startswith("content/") else None
    if p is None:
        mount = Path("/content/drive")
        p = mount / raw if raw.split("/")[0] in {"MyDrive", "Shareddrives", ".shortcut-targets-by-id"} \
            else mount / "MyDrive" / raw
    return p


def to_local(cfg: dict) -> None:
    src = resolve_drive_data(cfg)
    dst = Path(os.path.expanduser(str(cfg["paths"]["local_data"])))
    if not src.exists():
        sys.exit(f"[sync] dataset not found: {src} (Drive mounted? on the ssh backend: is the path on the machine?)")
    if src.resolve() == dst.resolve():  # ssh backend: the data already sits on the machine's disk
        print(f"[sync] dataset used in place: {src} (archives are extracted next to themselves)")
    dst.mkdir(parents=True, exist_ok=True)
    n = copy_tree(src, dst, extract=True)
    print(f"[sync] {n} file(s) copied {src} -> {dst}")


def to_drive(cfg: dict, config_path: str | None = None) -> None:
    root = Path(cfg["paths"]["drive_root"])
    root.mkdir(parents=True, exist_ok=True)
    n = 0
    from .config import STATE_DIR, WORKSPACE

    state_dir = STATE_DIR
    for base, rel in ((state_dir, "spec.md"), (WORKSPACE, "config/experiment.yaml"),
                      (state_dir, "logs/run_state.json"), (state_dir, "logs/profile.json")):
        f = Path(config_path) if (rel == "config/experiment.yaml" and config_path) else base / rel
        if f.exists():
            n += copy_tree(f, (root / rel).parent)
    print(f"[sync] {n} state file(s) copied -> {root}")


def main(argv: list[str] | None = None) -> None:
    from .config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("direction", choices=["to_local", "to_drive"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.direction == "to_local":
        to_local(cfg)
    else:
        to_drive(cfg, args.config)


if __name__ == "__main__":
    main()
