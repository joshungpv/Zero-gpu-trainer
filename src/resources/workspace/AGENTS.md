# AGENTS.md — rules for every coding agent (Claude Code, agy, others)

This is the single source of rules. `CLAUDE.md` and `GEMINI.md` only import this file.

## What zgpu is for you
There is no GPU on this machine. `zgpu` gives you one command set to run **your own code**
on a remote GPU, wherever it is:

| Target (`-t`) | What it is | Code lives in | Outputs live in |
|---|---|---|---|
| `colab` (default) | a Google Colab runtime | `MyDrive/zgpu/<project>/code` | `MyDrive/zgpu/<project>/runs/<job>/` |
| `gpu0`, `gpu1`, ... | a Host from the user's `~/.ssh/config` (or `targets:` in config) | `~/zgpu/projects/<project>/code` on that machine | `~/zgpu/projects/<project>/runs/<job>/` there; `zgpu sync` copies them to `./runs/<project>/` |
| `kaggle` | Kaggle's free GPU, **one batch run per `exec`** (see below) | sent with every `exec` | `/kaggle/working` during the run; downloaded to `./runs/<project>/<job>/` when it ends |
| `colab@NAME`, `kaggle@NAME` | the same, with the account the user saved as profile NAME (`zgpu accounts`) | as above | as above |

`<project>` is the folder name (or `project.name` in `config/experiment.yaml`). The default
target comes from `bridge.target` in config or `$ZGPU_TARGET`. Only pass `-t` when the user
asks for a machine.

## The loop
```bash
zgpu up [-t TARGET] [--gpu T4|L4|A100|cpu] [--max-hours 3]   # once per session; mounts Drive once
zgpu exec [-t TARGET] --push --detach "python train.py --epochs 20"
zgpu status [-t TARGET] --json        # runtime, minutes left, jobs; exit 0 = up, 3 = no runtime
zgpu logs [-t TARGET] -f [JOB]        # follow until the job ends; exit code = the job's
zgpu kill [-t TARGET] [JOB]           # stop a job, keep the runtime
zgpu sync -t gpu0                     # ssh targets: copy runs/ back here
zgpu down [-t TARGET]                 # ALWAYS when you are done
```
- `zgpu exec "..."` without `--detach` streams the output and returns the job's exit code.
  Use `--detach` for anything longer than a few minutes, then poll `zgpu status --json`
  or `zgpu logs -f`. A dropped connection never kills a job.
- `zgpu push` (or `exec --push`) copies the project: git-tracked + untracked files, `.gitignore`
  respected, files over 50 MB skipped, `.env`, keys and tokens never sent. `--delete` mirrors
  deletions too.
- Jobs get these environment variables: `ZGPU_RUN_DIR` (write ALL outputs here),
  `ZGPU_JOB_ID`, `ZGPU_CODE_DIR`, `ZGPU_PROJECT_DIR`, `ZGPU_DATA_DIR` (`<project>/data`),
  `ZGPU_SCRATCH_DIR` (fast local disk on the machine, not kept: e.g. a working SQLite file).

### `-t kaggle` works differently
Kaggle keeps no runtime between commands. Each `zgpu exec -t kaggle "..."` starts a fresh machine
that unpacks your code, runs that one command top to bottom and stops. So:
- Put setup and training in ONE command: `zgpu exec -t kaggle --detach "pip install -q -r requirements.txt && python train.py"`.
  Files from an earlier exec are not there; read them from a Kaggle Dataset or your own outputs.
- `zgpu up -t kaggle` only checks the token and sets the GPU and the time limit per run (max 12 h);
  `exec` does it by itself if needed. `push` only shows what will be sent.
- Data: Kaggle Datasets / competitions under `kaggle:` in config or `exec -t kaggle --data owner/slug`,
  read-only under `$ZGPU_DATA_DIR` (`/kaggle/input`). Print `ls -R $ZGPU_DATA_DIR | head` first: the
  folder names are Kaggle's. The code goes inline (max 1 MB compressed): never put data or weights in it.
- `logs -f` streams the live log; `status --json` gives `queued`/`running`/`done`/`failed` and the
  weekly GPU quota left. Finished outputs land in `./runs/<project>/<job>/` (`zgpu sync -t kaggle`).
- `kill` and `down` **cannot stop a running Kaggle run** (the Kaggle API has no cancel). Do not start
  a run you are unsure about; it stops by itself at its time limit or the user cancels it on its page.
- Use Kaggle only when the user asks for it (for example when Colab refuses a GPU). GPU time comes out
  of the user's weekly Kaggle quota (about 30 h).

## Several targets at once: `zgpu fan`
Only when the user asks to spread work over several machines or accounts. One command, one job
per target, each job told which part is its own:
```bash
zgpu fan up -t colab,kaggle,gpu0 [--gpu T4] [--max-hours 3]   # colab@work / kaggle@team = account profiles
zgpu fan push
zgpu fan exec --detach --trials 60 "python tune.py"            # 60 trials split over the targets
zgpu fan status --json      # every target + every shard; exit 0 = at least one target up, 3 = none
zgpu fan logs -f            # all shards, each line prefixed with its target; exit 0 = all shards 0
zgpu fan gather [RUN] --concat predictions.csv                 # outputs -> ./runs/<project>/fan/<run>/
zgpu fan retry RUN --shard 2 -t gpu0                           # start one shard again, maybe elsewhere
zgpu fan down               # ALWAYS when you are done
```
Every job gets, on top of the usual variables: `ZGPU_SHARD_INDEX` (0..N-1), `ZGPU_SHARD_COUNT` (N),
`ZGPU_WORKER` (its target), `ZGPU_FLEET_RUN` (shared run id), `ZGPU_TRIALS` (its share of `--trials`)
and `ZGPU_SCRATCH_DIR` (fast local disk on that machine, not kept). `--env KEY=VALUE` adds your own.
- **Tuning:** each job runs its own Optuna study, same study name and direction, in a SQLite file
  under `$ZGPU_SCRATCH_DIR`, copied to `$ZGPU_RUN_DIR` after every trial. Use
  `n_trials=int(os.environ["ZGPU_TRIALS"])` and a sampler seed that includes `ZGPU_SHARD_INDEX`.
  **Never point several jobs at one SQLite file or one Drive path**: SQLite locking does not work
  across machines or on Drive. `zgpu fan gather` merges every study into one local
  `merged/optuna.db` (trials tagged with `zgpu_worker`) and reports the best trial.
- **Inference / batch work:** take your part with contiguous blocks, so joined files keep their order:
  `start, end = n * i // k, n * (i + 1) // k` (i = `ZGPU_SHARD_INDEX`, k = `ZGPU_SHARD_COUNT`). Every
  shard writes the SAME file name (`$ZGPU_RUN_DIR/predictions.csv`), with an id column;
  `gather --concat predictions.csv` joins csv/tsv (one header), jsonl/ndjson/txt and parquet in shard order.
- Every target needs the data where it reads it (Drive for colab, Kaggle Datasets for kaggle, the
  machine's disk for ssh). A Kaggle job starts fresh each time, as above.
- `gather` copies from live targets: run it before `fan down` (Kaggle runs only after they end).
  It exits 1 and says which shard is missing or failed; fix it with `fan retry`, not by hand.
- Profiles are the user's business: never create accounts, never add a profile, and never suggest
  extra accounts or other people's accounts to get more GPU, free or paid (Colab forbids using
  multiple accounts to work around resource limits, on every plan; Kaggle allows one account per
  person). For more compute: compute units or Pro+ on the user's own Colab account, or more machines.
  zgpu refuses the same target or the same Kaggle account twice.

## Rules
1. **Train remotely, never here.** Locally: edit code and run quick CPU checks on a small sample.
   Real training goes through `zgpu exec`.
2. **Outputs go to `$ZGPU_RUN_DIR`.** Models, checkpoints, metrics, plots. Nothing important
   only on the VM's local disk: a Colab runtime can disappear at any time.
3. **Checkpoint and resume.** Save a checkpoint to `$ZGPU_RUN_DIR` at least every epoch and make
   the script resume from a given checkpoint path, so a lost runtime costs one epoch.
4. **Budget.** Do not raise `--max-hours` beyond what the user asked for. A Colab runtime from
   `zgpu up` keeps using the user's quota until `zgpu down` or the cap; run `zgpu down` as soon as
   the work is finished. On ssh targets `down` stops jobs only; never try to shut a machine down.
5. **Dependencies.** Colab already has torch, numpy, pandas, scikit-learn. Install the rest once per
   runtime: `zgpu exec "pip install -r requirements.txt"`.
6. **Data.** Do not push datasets. Ask the user where the data is, or put it on Drive with
   `zgpu data fetch --url <link> --drive MyDrive/zgpu/<project>/data` (downloads on Colab, not here),
   and read it from `$ZGPU_DATA_DIR`.
7. **Credentials never enter the repo or the logs.** Tokens live in `~/.zgpu/` (0600) or the OS
   keyring, SSH keys in `~/.ssh`. Never print, copy or commit tokens, `credentials.json`,
   `token.json`, client secrets or keys.
8. **Honest evaluation.** Keep a held-out test split that you never tune on, and say which split a
   reported score comes from. For important results the user can re-score with the locked `zgpu eval`.
9. **Do not change `bridge:`, `targets:`, `kaggle:`, `compute:` or `ssh:` in config.** Where a job runs and what it
   costs is the user's choice. The same goes for `--profile` / `colab@NAME`: use only the targets and
   profiles the user names.

## Optional: the prompt-driven pipeline (`zgpu run --prompt ...`)
When the user asks for `zgpu run`, zgpu itself profiles the data, plans with an agent, tunes and
evaluates with fixed templates. Then these rules apply as well:
1. **No data leakage.** Do not change the split logic in `src/data_loader.py`
   (`make_splits`, `split_fingerprint`) or `src/detection.py` (`assign_splits`),
   the format converters in `src/detection.py`, or the final evaluation in
   `src/evaluate.py` (`compute_metrics`, `run_final_evaluation`), and do not
   edit the `split:` or `evaluation:` sections of `config/experiment.yaml`,
   unless the user explicitly asks. The test split is touched once, in `zgpu eval`.
2. **Plan, don't rewrite.** When `zgpu run` calls you, return only the JSON plan
   (`config` overrides + `spec_markdown`). Training code is fixed per template
   (packaged `src/resources/templates/*.yaml`, optional workspace `templates/*.yaml`,
   + `src/train.py`). Pick a template; do not write new model code. For object
   detection set only `data.format` (visdrone, coco, voc, yolo). Never change
   `task.modality` away from what the profile found.
3. **Fault tolerance and budget.** Optuna state and the best model are written under
   `paths.drive_root` after every trial (on the SSH backend: the machine's disk, copied back to
   `runs/<project>/`). Respect `tuning.n_trials`, `tuning.timeout_minutes`, `tuning.target_score`,
   `colab.max_runtime_hours` and `ssh.max_runtime_hours`. `zgpu run` stops its runtime (or job) in a
   `finally` block, except a runtime the user opened with `zgpu up`, which it reuses and leaves up.

Flat state of that pipeline (read it first when you join mid-way):
| File | What it tells you |
|---|---|
| `spec.md` | the request, data summary, hypothesis, metric, budget, assumptions |
| `config/experiment.yaml` | the exact config of the current experiment |
| `logs/run_state.json` | the stage the current run reached and whether it failed |
| `logs/run.log` | the run's output (what `zgpu watch` shows) |
| `logs/profile.json` | the dataset profile (metadata + small sample) |
| `logs/experiment_history.csv` | every finished run with its test score |
| `<drive_root>/` on Drive | Optuna DB, best model, metrics.json per run |

## Other commands
`zgpu init` · `zgpu check` · `zgpu run --dry-run ...` · `zgpu watch` · `zgpu profile --drive ...` ·
`zgpu data fetch --url ... --drive ...` · `zgpu remote status|run|stop|sync|follow` (for `zgpu run`
with `compute.backend: ssh`) · `zgpu colab status|run|stop` (same as `zgpu status|exec|down`).

## Updating zgpu
`zgpu update --check` tells you whether a newer zgpu exists (exit 0 = up to date, 3 = newer
available, 1 = could not check; `--json` for details). If it is newer, tell the user. Run
`zgpu update` only when the user asks: it changes the installed tool, never `~/.zgpu/` or config.
