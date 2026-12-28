"""Built-in smoke test for installs without the repo's tests/ folder (e.g. `pip install git+...`).

Fake tabular data, CPU only: split -> 2 Optuna trials -> resume -> LOCKED evaluation.
`zgpu check` runs tests/test_smoke.py when the workspace has it, otherwise this.
"""
from __future__ import annotations

import tempfile
from pathlib import Path


def run_selftest(echo=print) -> bool:
    import logging
    import warnings

    import numpy as np
    import optuna
    import pandas as pd

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logging.getLogger("zgpu").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")

    from .config import deep_merge, load_config
    from .data_loader import load_splits

    with tempfile.TemporaryDirectory(prefix="zgpu_selftest_") as d:
        tmp = Path(d)
        from .evaluate import run_final_evaluation
        from .tune import run_tuning

        rng = np.random.default_rng(0)
        n = 600
        df = pd.DataFrame({"age": rng.integers(18, 70, n), "tenure": rng.integers(0, 120, n),
                           "city": rng.choice(["HN", "HCM", "DN"], n)})
        df["churn"] = ((df["tenure"] < 30) ^ (rng.random(n) < 0.1)).astype(int)
        (tmp / "data").mkdir()
        df.to_csv(tmp / "data" / "train.csv", index=False)
        cfg = deep_merge(load_config(), {
            "task": {"type": "classification", "modality": "tabular", "target": "churn",
                     "primary_metric": "f1_macro", "direction": "maximize"},
            "model": {"template": "tabular", "family": "lightgbm"},
            "data": {"files": [], "drop_columns": []},
            "paths": {"drive_root": str(tmp / "drive"), "local_data": str(tmp / "data"),
                      "local_work": str(tmp / "work")},
            "tuning": {"n_trials": 2, "timeout_minutes": 5, "target_score": None, "search_space": {}},
            "training": {"early_stopping_rounds": 10},
        })
        try:
            a, b = load_splits(cfg, tmp / "data"), load_splits(cfg, tmp / "data")
            assert a.fingerprint == b.fingerprint, "split is not deterministic"
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                run_tuning(cfg)
                resumed = run_tuning(cfg, n_trials=3)
            assert resumed["n_trials"] == 3, "resume did not continue the study"
            res = run_final_evaluation(cfg, run_id="selftest", local_history=False)
            assert res["test_metrics"]["f1_macro"] > 0.6, f"model did not learn: {res['test_metrics']}"
        except Exception as exc:  # noqa: BLE001
            echo(f"selftest FAILED: {exc!r}")
            return False
    echo("selftest passed (split, tune, resume, evaluate)")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if run_selftest() else 1)
