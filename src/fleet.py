"""`zgpu fan`: one command over several targets at once (Colab, Kaggle, your SSH machines).

  zgpu fan up -t colab,kaggle,gpu0         bring every target up (colab@work / kaggle@team use profiles)
  zgpu fan push                            send the code to all of them
  zgpu fan exec "python tune.py" --trials 60 [--detach]
                                           one job per target; each job gets
                                             ZGPU_SHARD_INDEX  0..N-1   which part is mine
                                             ZGPU_SHARD_COUNT  N        how many parts
                                             ZGPU_WORKER       colab@work, gpu0...
                                             ZGPU_FLEET_RUN    the shared run id
                                             ZGPU_TRIALS       this worker's share of --trials
                                             ZGPU_SCRATCH_DIR  fast local disk on that machine
  zgpu fan status [--json]                 every target and every shard in one view
  zgpu fan logs / kill / retry / down
  zgpu fan gather [RUN] --concat predictions.csv
                                           copy every shard's outputs to ./runs/<project>/fan/<run>/,
                                           merge the Optuna studies into ONE local SQLite file and
                                           join sharded prediction files in shard order

Training: each worker runs its own Optuna study in its own SQLite file (on its local disk, copied to
$ZGPU_RUN_DIR after each trial). zgpu never lets two machines write one SQLite file: SQLite locking
does not work over Google Drive or between machines. `gather` merges the finished trials afterwards.
Inference: each worker takes its part of the data (shard i of N) and writes the same file name;
`gather --concat` joins them in shard order.

Fleet state lives in ~/.zgpu/fleets/<project>.json; each target keeps its own session file, cap,
watchdog and reminders exactly as with the single-target commands.
"""
from __future__ import annotations

import csv
import fnmatch
import json
import os
import shutil
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .bridge import make_bridge, project_name, slug, split_target, up_defaults
from .colab_client import ColabError

MAX_WORKERS = 16
MERGE_TEXT = {".csv": "csv", ".tsv": "csv", ".jsonl": "lines", ".ndjson": "lines", ".txt": "lines"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def parse_targets(specs: list[str] | str | None) -> list[str]:
    """'colab,kaggle@team' or ['colab', 'gpu0'] -> ['colab', 'kaggle@team', 'gpu0'] (order kept)."""
    if isinstance(specs, str):
        specs = [specs]
    out: list[str] = []
    for item in specs or []:
        out += [x.strip() for x in str(item).split(",") if x.strip()]
    return out


class Fleet:
    def __init__(self, cfg: dict, workspace: Path, project: str | None = None, name: str | None = None,
                 echo: Callable[[str], None] = print):
        from .auth import zgpu_home

        self.cfg, self.workspace, self._echo = cfg, workspace, echo
        self._lock = threading.Lock()
        self.project = project_name(cfg, workspace, project)
        self.name = slug(name or self.project)
        d = zgpu_home() / "fleets"
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = d / f"{self.name}.json"
        self.st = self._load()

    # ---------------------------------------------------------- state
    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"name": self.name, "project": self.project, "workers": [], "runs": []}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def workers(self) -> list[str]:
        return list(self.st.get("workers") or [])

    def echo(self, msg: str) -> None:
        with self._lock:
            self._echo(msg)

    def prefixed(self, wid: str) -> Callable[[str], None]:
        def say(line: str) -> None:
            for part in str(line).rstrip("\n").split("\n"):
                self.echo(f"[{wid}] {part}")
        return say

    def bridge(self, wid: str):
        return make_bridge(self.cfg, self.workspace, project=self.project, echo=self.prefixed(wid), target=wid)

    def _parallel(self, items: list, fn: Callable, lanes: Callable | None = None) -> list:
        """Run fn(item) for every item at once; items in the same lane run one after another.
        Returns results in item order; an exception is returned in place of its result."""
        if not items:
            return []
        groups: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            groups.setdefault(lanes(it) if lanes else str(i), []).append(i)
        results: list = [None] * len(items)

        def run_lane(idx: list[int]) -> None:
            for i in idx:
                try:
                    results[i] = fn(items[i])
                except BaseException as exc:  # noqa: BLE001 - reported per worker, never lost
                    results[i] = exc
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(groups))) as pool:
            list(pool.map(run_lane, groups.values()))
        return results

    # ---------------------------------------------------------- targets
    def set_targets(self, specs: list[str]) -> list[str]:
        """Check the target list: known targets, each at most once, one Kaggle account at most once."""
        from .profiles import kaggle_username

        specs = parse_targets(specs)
        if not specs:
            raise ColabError("Give the targets, e.g. `zgpu fan up -t colab,kaggle,gpu0`")
        canon, seen = [], set()
        for spec in specs:
            base, prof = split_target(spec)
            wid = f"{base}@{prof}" if prof else str(base)
            if wid in seen:
                raise ColabError(f"Target '{wid}' is listed twice. Each target runs once per fan-out; "
                                 "add more machines or accounts you are allowed to use instead.")
            seen.add(wid)
            self.bridge(wid)  # unknown target / missing profile -> ColabError now, not halfway through
            canon.append(wid)
        kaggle_users: dict[str, str] = {}
        for wid in canon:
            base, prof = split_target(wid)
            if base == "kaggle":
                user = (kaggle_username(prof) or ((self.cfg.get("kaggle") or {}).get("username") if not prof
                                                  else None) or f"?{wid}").lower()
                if user in kaggle_users:
                    raise ColabError(f"{kaggle_users[user]} and {wid} are the same Kaggle account ({user}). "
                                     "Kaggle allows one account per person; use each account once.")
                kaggle_users[user] = wid
        self.st["workers"] = canon
        self.save()
        return canon

    def _need_workers(self) -> list[str]:
        if not self.workers:
            raise ColabError("No fan-out yet. Start one: zgpu fan up -t colab,kaggle,gpu0")
        return self.workers

    # ---------------------------------------------------------- up / push / down
    def up(self, targets: list[str] | None, gpu: str | None, max_hours: float | None, mount: bool = True) -> list[dict]:
        workers = self.set_targets(targets) if targets else self._need_workers()

        def one(wid: str) -> dict:
            b = self.bridge(wid)
            choice, hours, explicit = up_defaults(self.cfg, b, gpu, max_hours)
            was_up = b.runtime_up()
            st = b.up(choice, hours, mount=mount, gpu_explicit=explicit)
            return {"worker": wid, "kind": b.t.kind, "ok": True, "already_up": was_up,
                    "gpu": st.get("gpu"), "max_hours": hours, "reminder": b.reminder()}
        # Colab may print a Drive consent link and wait for Enter: one Colab account at a time.
        res = self._parallel(workers, one, lanes=lambda w: "colab" if split_target(w)[0] == "colab" else w)
        return [r if isinstance(r, dict) else {"worker": w, "ok": False, "error": str(r)}
                for w, r in zip(workers, res)]

    def push(self, delete: bool = False, max_mb: float = 50.0) -> list[dict]:
        workers = self._need_workers()
        res = self._parallel(workers, lambda w: self.bridge(w).push(delete=delete, max_mb=max_mb))
        return [{"worker": w, "ok": True, **r} if isinstance(r, dict) else {"worker": w, "ok": False, "error": str(r)}
                for w, r in zip(workers, res)]

    def down(self) -> list[dict]:
        workers = self._need_workers()

        def one(wid: str) -> dict:
            b = self.bridge(wid)
            active = b.down()
            return {"worker": wid, "kind": b.t.kind, "ok": True,
                    "still_running": [{"job": j["id"], "url": j.get("url"), "limit_hours": j.get("limit_hours")}
                                      for j in (active or [])] if b.t.kind == "kaggle" else []}
        res = self._parallel(workers, one)
        return [r if isinstance(r, dict) else {"worker": w, "ok": False, "error": str(r)}
                for w, r in zip(workers, res)]

    # ---------------------------------------------------------- runs
    def shard_env(self, run: str, shard: int, count: int, wid: str, trials: int | None,
                  extra: dict | None = None) -> dict:
        env = {**(extra or {}), "ZGPU_FLEET_RUN": run, "ZGPU_SHARD_INDEX": str(shard),
               "ZGPU_SHARD_COUNT": str(count), "ZGPU_WORKER": wid}
        if trials:
            base, rest = divmod(int(trials), count)
            env["ZGPU_TRIALS"] = str(base + (1 if shard < rest else 0))
        return env

    def _start(self, wid: str, command: str, name: str, env: dict, cwd: str | None, data: list[str] | None) -> dict:
        b = self.bridge(wid)
        if b.t.kind == "kaggle":
            return b.exec(command, detach=True, cwd=cwd, name=name, data=data, env=env)
        return b.exec(command, detach=True, cwd=cwd, name=name, env=env)

    def exec(self, command: str, name: str | None = None, trials: int | None = None, env: dict | None = None,
             cwd: str | None = None, data: list[str] | None = None, push: bool = False) -> dict:
        workers = self._need_workers()
        n = len(workers)
        if trials is not None and int(trials) < n:
            raise ColabError(f"--trials {trials} is less than the {n} targets: every target needs at least one trial")
        label = slug(name)[:20] if name else "fan"
        run = f"{_now().strftime('%Y%m%d-%H%M%S')}-{label}-{uuid.uuid4().hex[:3]}"
        if push:
            for r in self.push():
                if not r["ok"]:
                    self.echo(f"[{r['worker']}] push failed: {r['error']}")

        def one(i: int) -> dict:
            wid = workers[i]
            rec = self._start(wid, command, f"{label}-s{i}", self.shard_env(run, i, n, wid, trials, env), cwd, data)
            return {"shard": i, "worker": wid, "job": rec["id"], "run_dir": rec.get("run_dir"), "url": rec.get("url")}
        res = self._parallel(list(range(n)), one)
        shards = [r if isinstance(r, dict) else {"shard": i, "worker": workers[i], "job": None, "error": str(r)}
                  for i, r in enumerate(res)]
        rec = {"id": run, "label": label, "command": command, "started_at": _iso(_now()), "count": n, "trials": trials,
               "env": env or {}, "cwd": cwd, "data": data or [], "shards": shards}
        self.st.setdefault("runs", []).append(rec)
        self.st["runs"] = self.st["runs"][-30:]
        self.save()
        return rec

    def resolve_run(self, run: str | None) -> dict:
        runs = self.st.get("runs") or []
        if not runs:
            raise ColabError("No fan-out runs yet. Start one: zgpu fan exec \"python tune.py\"")
        if not run:
            return runs[-1]
        hits = [r for r in runs if r["id"] == run or r["id"].endswith(run) or r["id"].startswith(run)]
        if not hits:
            raise ColabError(f"Unknown fan-out run '{run}'. `zgpu fan status` lists them.")
        return hits[-1]

    def retry(self, run: str | None, shard: int, target: str | None = None) -> dict:
        """Start one shard again (same command, same shard env), on its target or another one."""
        rec = self.resolve_run(run)
        if not 0 <= shard < rec["count"]:
            raise ColabError(f"Run {rec['id']} has shards 0..{rec['count'] - 1}")
        old = rec["shards"][shard]
        wid = target or old["worker"]
        if target:
            base, prof = split_target(target)
            wid = f"{base}@{prof}" if prof else str(base)
        env = self.shard_env(rec["id"], shard, rec["count"], wid, rec.get("trials"), rec.get("env"))
        label = rec.get("label") or "fan"
        r = self._start(wid, rec["command"], f"{label}-s{shard}r", env, rec.get("cwd"), rec.get("data"))
        new = {"shard": shard, "worker": wid, "job": r["id"], "run_dir": r.get("run_dir"), "url": r.get("url"),
               "retry_of": old.get("job")}
        rec["shards"][shard] = new
        rec.setdefault("history", []).append(old)
        self.save()
        return new

    def _states(self, probe: bool = True) -> dict[str, dict]:
        """worker -> its bridge status (or {'error': ...})."""
        workers = self.workers
        res = self._parallel(workers, lambda w: self.bridge(w).status(probe=probe))
        return {w: (r if isinstance(r, dict) else {"error": str(r)}) for w, r in zip(workers, res)}

    @staticmethod
    def _run_state(shards: list[dict]) -> str:
        states = [s.get("state") for s in shards]
        if any(s in {"running", "queued", "unknown", None} for s in states):
            return "running" if any(s in {"running", "queued"} for s in states) else "unknown"
        return "done" if all(s == "done" for s in states) else "failed"

    def status(self, probe: bool = True) -> dict:
        st = self._states(probe) if self.workers else {}
        workers = []
        for w in self.workers:
            info = st.get(w, {})
            if "error" in info:
                workers.append({"worker": w, "state": "error", "error": info["error"]})
                continue
            rt = info["runtime"]
            workers.append({"worker": w, "kind": info["target"]["kind"], "profile": info["target"].get("profile"),
                            "state": rt["state"], "gpu": rt.get("gpu_usage") or rt.get("gpu"),
                            "minutes_left": rt.get("minutes_left"), "stops_machine": info["target"]["stops_machine"],
                            "gpu_quota": rt.get("gpu_quota")})
        runs = []
        for rec in (self.st.get("runs") or [])[-5:]:
            shards = []
            for s in rec["shards"]:
                row = dict(s)
                jobs = {j["id"]: j for j in (st.get(s["worker"], {}).get("jobs") or [])}
                j = jobs.get(s.get("job") or "")
                if s.get("error"):
                    row["state"] = "not_started"
                elif j:
                    row["state"] = j.get("state", "unknown")
                    if "exit_code" in j:
                        row["exit_code"] = j["exit_code"]
                else:
                    row["state"] = "unknown"
                shards.append(row)
            runs.append({"id": rec["id"], "command": rec["command"], "started_at": rec["started_at"],
                         "trials": rec.get("trials"), "state": self._run_state(shards), "shards": shards})
        return {"fleet": self.name, "project": self.project, "workers": workers,
                "up": sum(1 for w in workers if w["state"] == "up"), "runs": runs}

    def _pick(self, run: str | None, worker: str | None) -> tuple[dict, list[dict]]:
        rec = self.resolve_run(run)
        shards = [s for s in rec["shards"] if s.get("job") and (worker is None or s["worker"] == worker
                                                                or str(s["shard"]) == str(worker))]
        if not shards:
            raise ColabError(f"No started shard{' on ' + worker if worker else ''} in run {rec['id']}")
        return rec, shards

    def logs(self, run: str | None = None, worker: str | None = None, lines: int = 40) -> None:
        rec, shards = self._pick(run, worker)
        for s in shards:
            self.echo(f"== shard {s['shard']} on {s['worker']} · job {s['job']} ==")
            try:
                self.bridge(s["worker"]).logs(s["job"], lines, on_line=self.prefixed(s["worker"]))
            except ColabError as exc:
                self.echo(f"[{s['worker']}] {exc}")

    def follow(self, run: str | None = None, worker: str | None = None) -> dict[int, int | str]:
        """Stream every shard's log at once, each line prefixed with its target. Returns shard -> exit code."""
        rec, shards = self._pick(run, worker)
        res = self._parallel(shards, lambda s: self.bridge(s["worker"]).follow(s["job"],
                                                                              on_line=self.prefixed(s["worker"])))
        return {s["shard"]: (r if isinstance(r, int) else f"error: {r}") for s, r in zip(shards, res)}

    def kill(self, run: str | None = None, worker: str | None = None) -> list[dict]:
        rec, shards = self._pick(run, worker)

        def one(s: dict) -> dict:
            self.bridge(s["worker"]).kill(s["job"])
            return {"shard": s["shard"], "worker": s["worker"], "ok": True}
        res = self._parallel(shards, one)
        return [r if isinstance(r, dict) else {"shard": s["shard"], "worker": s["worker"], "ok": False, "error": str(r)}
                for s, r in zip(shards, res)]

    # ---------------------------------------------------------- gather + merge
    def gather(self, run: str | None = None, dest: Path | None = None, concat: list[str] | None = None,
               optuna_merge: bool = True) -> dict:
        rec = self.resolve_run(run)
        out = dest or (self.workspace / "runs" / self.project / "fan" / rec["id"])
        workers_dir = out / "workers"

        def one(s: dict) -> dict:
            row = {"shard": s["shard"], "worker": s["worker"], "job": s.get("job")}
            if not s.get("job"):
                return {**row, "fetched": False, "error": s.get("error") or "never started"}
            d = workers_dir / f"s{s['shard']}-{slug(s['worker'])}"
            if d.exists():
                shutil.rmtree(d)
            self.bridge(s["worker"]).fetch_job(s["job"], d)
            rc = (d / "job.rc").read_text().strip() if (d / "job.rc").is_file() else None
            return {**row, "fetched": True, "dir": str(d.relative_to(out)), "exit_code": int(rc) if rc and
                    rc.lstrip("-").isdigit() else None}
        res = self._parallel(rec["shards"], one)
        shards = [r if isinstance(r, dict) else {"shard": s["shard"], "worker": s["worker"], "job": s.get("job"),
                                                 "fetched": False, "error": str(r)}
                  for s, r in zip(rec["shards"], res)]
        merged = out / "merged"
        merged.mkdir(parents=True, exist_ok=True)
        got = [(s["shard"], s["worker"], out / s["dir"]) for s in shards if s.get("fetched")]
        summary = {"run": rec["id"], "command": rec["command"], "dest": str(out), "shards": shards,
                   "optuna": merge_optuna(got, merged / "optuna.db") if optuna_merge else {},
                   "merged_files": concat_shards(got, concat or [], merged, rec["count"])}
        summary["complete"] = (all(s.get("fetched") and s.get("exit_code") == 0 for s in shards)
                               and all(not m.get("missing_shards") for m in summary["merged_files"]))
        (out / "fan_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


# ------------------------------------------------------------------ merging helpers (no network)
def _is_optuna_db(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            if fh.read(16) != b"SQLite format 3\x00":
                return False
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            con.close()
        return {"studies", "trials"} <= names
    except (OSError, sqlite3.Error):
        return False


def merge_optuna(parts: list[tuple[int, str, Path]], out_db: Path) -> dict:
    """Copy the finished trials of every worker's Optuna studies into ONE SQLite file (this computer only).
    Each copied trial keeps user attrs zgpu_worker / zgpu_shard / zgpu_trial_number."""
    import optuna
    from optuna.trial import TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for f in (out_db, out_db.with_name(out_db.name + "-journal")):
        if f.exists():
            f.unlink()
    dbs = []
    for shard, wid, d in parts:
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in {".db", ".sqlite", ".sqlite3"} and f.is_file() and _is_optuna_db(f):
                dbs.append((shard, wid, f))
    if not dbs:
        return {}
    storage = f"sqlite:///{out_db}"
    report: dict[str, dict] = {}
    finished = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)
    for shard, wid, f in dbs:
        url = f"sqlite:///{f}"
        try:
            names = optuna.get_all_study_names(storage=url)
        except Exception as exc:  # noqa: BLE001 - a broken copy must not hide the others
            report.setdefault("_errors", {})[str(f)] = str(exc)
            continue
        for name in names:
            src = optuna.load_study(study_name=name, storage=url)
            try:
                dst = optuna.create_study(study_name=name, storage=storage, directions=src.directions,
                                          load_if_exists=True)
                if [d.name for d in dst.directions] != [d.name for d in src.directions]:
                    raise ValueError("different optimization direction")
            except Exception as exc:  # noqa: BLE001
                report.setdefault("_errors", {})[f"{wid}:{name}"] = f"not merged: {exc}"
                continue
            trials = []
            for t in src.get_trials(deepcopy=True, states=finished):
                t.set_user_attr("zgpu_worker", wid)
                t.set_user_attr("zgpu_shard", shard)
                t.set_user_attr("zgpu_trial_number", t.number)
                trials.append(t)
            dst.add_trials(trials)
            r = report.setdefault(name, {"workers": {}, "trials": 0})
            r["workers"][wid] = len(trials)
    for name in [n for n in report if not n.startswith("_")]:
        study = optuna.load_study(study_name=name, storage=storage)
        r = report[name]
        r["trials"] = len(study.trials)
        r["complete"] = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
        r["directions"] = [d.name.lower() for d in study.directions]
        if len(study.directions) == 1 and r["complete"]:
            b = study.best_trial
            r["best"] = {"value": b.value, "params": b.params, "worker": b.user_attrs.get("zgpu_worker"),
                         "shard": b.user_attrs.get("zgpu_shard"), "trial": b.user_attrs.get("zgpu_trial_number")}
        elif r["complete"]:
            r["pareto_front"] = len(study.best_trials)
    report["_file"] = str(out_db)
    return report


def _match(rel: str, pattern: str) -> bool:
    return fnmatch.fnmatch(rel, pattern) or ("/" not in pattern and fnmatch.fnmatch(rel.rsplit("/", 1)[-1], pattern))


def concat_shards(parts: list[tuple[int, str, Path]], patterns: list[str], out: Path, count: int) -> list[dict]:
    """Join files written by every shard (same relative path) in shard order.
    csv/tsv: one header (all shards must share it); jsonl/ndjson/txt: lines joined; parquet: with pandas."""
    if not patterns:
        return []
    by_rel: dict[str, dict[int, Path]] = {}
    for shard, _wid, d in sorted(parts):
        for f in d.rglob("*"):
            rel = f.relative_to(d).as_posix()
            if f.is_file() and any(_match(rel, p) for p in patterns):
                by_rel.setdefault(rel, {})[shard] = f
    results = []
    for rel, files in sorted(by_rel.items()):
        missing = [i for i in range(count) if i not in files]
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        kind = MERGE_TEXT.get(Path(rel).suffix.lower(), "parquet" if rel.lower().endswith(".parquet") else None)
        row = {"file": rel, "shards": sorted(files), "missing_shards": missing}
        try:
            if kind == "csv":
                row["rows"] = _concat_csv([files[i] for i in sorted(files)], target,
                                          "\t" if rel.lower().endswith(".tsv") else ",")
            elif kind == "lines":
                row["rows"] = _concat_lines([files[i] for i in sorted(files)], target)
            elif kind == "parquet":
                import pandas as pd

                df = pd.concat([pd.read_parquet(files[i]) for i in sorted(files)], ignore_index=True)
                df.to_parquet(target, index=False)
                row["rows"] = len(df)
            else:
                row["skipped"] = "unknown format: copy it from workers/ yourself"
                results.append(row)
                continue
            row["merged"] = str(target.relative_to(out.parent))
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
            if target.exists():
                target.unlink()
        results.append(row)
    return results


def _concat_csv(files: list[Path], target: Path, delim: str) -> int:
    header = None
    rows = 0
    with open(target, "w", encoding="utf-8", newline="") as outfh:
        w = csv.writer(outfh, delimiter=delim, lineterminator="\n")
        for f in files:
            with open(f, encoding="utf-8", newline="") as fh:
                r = csv.reader(fh, delimiter=delim)
                head = next(r, None)
                if head is None:
                    continue
                if header is None:
                    header = head
                    w.writerow(header)
                elif head != header:
                    raise ValueError(f"{f.parent.name}: header {head[:5]} differs from {header[:5]}")
                for line in r:
                    w.writerow(line)
                    rows += 1
    return rows


def _concat_lines(files: list[Path], target: Path) -> int:
    rows = 0
    with open(target, "w", encoding="utf-8") as outfh:
        for f in files:
            text = f.read_text(encoding="utf-8")
            if text and not text.endswith("\n"):
                text += "\n"
            rows += text.count("\n")
            outfh.write(text)
    return rows


def shard_range(n_items: int, index: int | None = None, count: int | None = None) -> range:
    """Contiguous block of items for this shard (keeps order when shards are joined back).
    Reads ZGPU_SHARD_INDEX / ZGPU_SHARD_COUNT when not given; the whole range when not in a fan-out."""
    index = int(os.environ.get("ZGPU_SHARD_INDEX", 0) if index is None else index)
    count = int(os.environ.get("ZGPU_SHARD_COUNT", 1) if count is None else count)
    start = n_items * index // count
    return range(start, n_items * (index + 1) // count)

