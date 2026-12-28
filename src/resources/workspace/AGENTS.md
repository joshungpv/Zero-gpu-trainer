# AGENTS.md — rules for every coding agent (agy, claude, others)

This is the single source of rules. `CLAUDE.md` and `GEMINI.md` only import this file.

## What this repo is
`zgpu` turns a plain-language prompt + a Google Drive dataset folder into a tuned
classic ML model, trained on Google Colab, or on any machine reachable by SSH
(`compute.backend: ssh`, e.g. a rented GPU VM). The local machine never trains.

## Invariant rules
1. **Zero local GPU.** Locally you may only read metadata / small samples, write
   config and spec, and run `zgpu check` (smoke test on fake data). All real
   training runs remotely: Colab through `src/colab_client.py`, or the SSH machine
   through `src/ssh_client.py`.
2. **No data leakage.** Do not change the split logic in `src/data_loader.py`
   (`make_splits`, `split_fingerprint`) or `src/detection.py` (`assign_splits`),
   the format converters in `src/detection.py`, or the final evaluation in
   `src/evaluate.py` (`compute_metrics`, `run_final_evaluation`), and do not
   edit the `split:` or `evaluation:` sections of `config/experiment.yaml`,
   unless the user explicitly asks. Never tune, select features or pick a model
   using the test split. The test split is touched once, in `zgpu eval`.
3. **Plan, don't rewrite.** When `zgpu run` calls you, return only the JSON plan
   (`config` overrides + `spec_markdown`). Training code is fixed per template
   (packaged `src/resources/templates/*.yaml`, optional workspace `templates/*.yaml`,
   + `src/train.py`). Pick a template; do not write new model code. For object
   detection set only `data.format` (visdrone, coco, voc, yolo); the fixed converters
   do the rest. Never change `task.modality` away from what the profile found.
4. **Credentials never enter the repo.** Tokens live in `~/.zgpu/` (0600) or the OS
   keyring. Never print, log, copy or commit tokens, `credentials.json`,
   `token.json` or client secrets. SSH keys stay in `~/.ssh`; config holds only
   their path, never a key or a password.
5. **Fault tolerance.** Optuna state and the best model are written under
   `paths.drive_root` after every trial. Keep it that way; never store the only
   copy of state on the Colab VM. On the SSH backend the state sits on the
   machine's disk and is copied back to `runs/<project>/` after every trial.
6. **Budget.** Respect `tuning.n_trials`, `tuning.timeout_minutes`,
   `tuning.target_score`, `colab.max_runtime_hours` and `ssh.max_runtime_hours`.
   `zgpu run` always stops the runtime (Colab) or the job (SSH) in a `finally`
   block; keep that guarantee. Never change `compute:` or `ssh:`: where a job runs
   and what it costs is the user's choice.

## Flat experiment state (read this first when you join mid-way)
| File | What it tells you |
|---|---|
| `spec.md` | the request, data summary, hypothesis, metric, budget, assumptions |
| `config/experiment.yaml` | the exact config of the current experiment |
| `logs/run_state.json` | the stage the current run reached and whether it failed |
| `logs/run.log` | the run's output (what `zgpu watch` shows) |
| `logs/profile.json` | the dataset profile (metadata + small sample) |
| `logs/experiment_history.csv` | every finished run with its test score |
| `<drive_root>/` on Drive | Optuna DB, best model, metrics.json per run |

To continue a run: read these, fix the config if needed (never the LOCKED parts),
then `zgpu run --prompt ... --drive ...` again; tuning resumes from the Drive study.

## Useful commands
`zgpu init` · `zgpu check` · `zgpu run --dry-run ...` · `zgpu status` · `zgpu watch` ·
`zgpu colab status|run|stop` · `zgpu remote status|run|stop|sync|follow` ·
`zgpu profile --drive ...` · `zgpu data fetch --url ... --drive ...`

Downloading data: use `zgpu data fetch` (runs on Colab, straight into Drive). Never
download datasets to this machine, and never print or copy the Kaggle token.
