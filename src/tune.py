"""Optuna tuning that survives Colab disconnects.

State lives under `paths.drive_root`:
  optuna/<study>.db   Optuna SQLite study (copied to Drive after EVERY trial)
  best/               best model so far + best_trial.json (updated after every trial)
  checkpoints/        per-trial checkpoints for epoch-based models

SQLite does not lock reliably on the Google Drive FUSE mount, so the study is
opened from a local working copy and that copy is written back to Drive
atomically after each trial. On restart the Drive copy is pulled first and the
study continues with `load_if_exists=True`; trials that were RUNNING when the
VM died are marked FAIL and re-queued with the same params.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import optuna
from optuna.trial import TrialState

from .config import study_name
from .data_loader import load_splits
from .train import fit, save_model, search_space, suggest_params


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _requeue_interrupted(study: optuna.Study) -> int:
    n = 0
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study._storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
        study.enqueue_trial(t.params, skip_if_exists=False)
        n += 1
    return n


def run_tuning(cfg: dict, data_dir: str | None = None, n_trials: int | None = None) -> dict:
    data_dir = data_dir or cfg["paths"]["local_data"]
    drive_root = Path(cfg["paths"]["drive_root"])
    work = Path(cfg["paths"]["local_work"])
    name = study_name(cfg)
    drive_db = drive_root / "optuna" / f"{name}.db"
    local_db = work / "optuna" / f"{name}.db"
    local_db.parent.mkdir(parents=True, exist_ok=True)
    best_dir = drive_root / "best"

    if drive_db.exists() and (not local_db.exists() or drive_db.stat().st_mtime > local_db.stat().st_mtime):
        shutil.copy2(drive_db, local_db)
        print(f"[tune] resuming study from {drive_db}")

    storage = f"sqlite:///{local_db}"
    try:  # offset the sampler seed by finished trials so a resumed study does not repeat params
        prior = len(optuna.load_study(study_name=name, storage=storage).trials)
    except KeyError:
        prior = 0
    sampler = optuna.samplers.TPESampler(seed=int(cfg["project"]["seed"]) + prior)
    study = optuna.create_study(
        study_name=name, storage=storage, load_if_exists=True,
        direction=cfg["task"]["direction"], sampler=sampler,
    )
    requeued = _requeue_interrupted(study)
    if requeued:
        print(f"[tune] re-queued {requeued} trial(s) interrupted by a disconnect")

    target = int(n_trials or cfg["tuning"]["n_trials"])
    done = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)))
    remaining = max(0, target - done)
    print(f"[tune] study '{name}': {done} done, {remaining} to go (target {target})")

    space = search_space(cfg)
    work_models = work / "trial_models"
    if cfg["task"]["modality"] == "detection":
        from .detection import detection_trial, prepare_detection
        from .train import params_key

        prep = prepare_detection(cfg, data_dir)
        fingerprint = prep.fingerprint

        def train_trial(params: dict):
            # keyed by params, so a trial re-queued after a disconnect resumes its own weights
            return detection_trial(cfg, params, prep, f"t_{params_key(params)}")
    else:
        splits = load_splits(cfg, data_dir)
        fingerprint = splits.fingerprint

        def train_trial(params: dict):
            return fit(splits, cfg, params)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, space)
        model, val = train_trial(params)
        save_model(model, work_models / f"trial_{trial.number}")
        trial.set_user_attr("split_fingerprint", fingerprint)
        return val

    def after_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        # 1) persist the study to Drive after every trial
        _copy_atomic(local_db, drive_db)
        # 2) persist the best model so far
        try:
            best = study.best_trial
        except ValueError:
            return
        if best.number == trial.number and trial.state == TrialState.COMPLETE:
            src = work_models / f"trial_{trial.number}"
            if src.exists():
                tmp = best_dir.with_name("best.tmp")
                if tmp.exists():
                    shutil.rmtree(tmp)
                shutil.copytree(src, tmp / "model")
                info = {"number": best.number, "value": best.value, "params": best.params,
                        "split_fingerprint": fingerprint,
                        "n_trials": len(study.trials), "updated_at": time.time()}
                (tmp / "best_trial.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
                if best_dir.exists():
                    shutil.rmtree(best_dir)
                shutil.move(str(tmp), str(best_dir))
        # free local space: keep only the best trial's model
        for p in work_models.glob("trial_*"):
            if p.name != f"trial_{best.number}":
                shutil.rmtree(p, ignore_errors=True)

    target_score = cfg["tuning"].get("target_score")
    sign = 1 if cfg["task"]["direction"] == "maximize" else -1

    def stop_at_target(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        try:
            best = study.best_value
        except ValueError:
            return
        if target_score is not None and sign * best >= sign * float(target_score):
            print(f"[tune] target_score {target_score} reached (best {best:.4f}); stopping")
            study.stop()

    if remaining:
        timeout = cfg["tuning"].get("timeout_minutes")
        study.optimize(objective, n_trials=remaining, callbacks=[after_trial, stop_at_target],
                       timeout=float(timeout) * 60 if timeout else None, catch=(ValueError,),
                       gc_after_trial=True)
    _copy_atomic(local_db, drive_db)

    best = study.best_trial
    summary = {"study": name, "best_value": best.value, "best_params": best.params,
               "best_trial": best.number, "n_trials": len(study.trials),
               "storage": str(drive_db), "best_model": str(best_dir / "model")}
    (drive_root / "tune_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
