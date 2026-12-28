# Data conventions on Google Drive

`zgpu run --drive <folder>` reads only metadata and a small sample of this folder,
then checks it against these conventions. Problems are listed in `spec.md`.

## Tabular (template `tabular`)
- One table per sample row: `.csv`, `.tsv`, `.parquet` or `.jsonl`.
- One column is the target (name it in your prompt, or call it `target` / `label`).
- Several files are read as one table only if they share the same columns;
  otherwise list the ones to use in `data.files`. A file with `train` in its
  name is preferred for profiling.
- ID-like columns (unique per row, e.g. `customer_id`) are dropped automatically.
- Optional `split.group_column` keeps rows of the same group (e.g. a user) on one
  side of the split, which prevents leakage.
- At least 50 rows; for classification at least 3 rows per class (stratified split).

## Text (template `text`)
- Same table formats, with one text column (average length ≥ 40 characters is
  detected as text) and one label column, e.g. `text,label`.

## Images (template `image`)
- One sub-folder per class: `<folder>/<class_name>/<image>` (jpg, png, bmp, gif, webp, tif).
- At least 2 classes and 5 images per class.
- A `.zip` / `.tar(.gz)` of that layout is fine: it is extracted on the Colab VM
  (safely, no paths outside the target folder).
- Object detection is not a template yet. If one is added with Ultralytics YOLO,
  note that Ultralytics is AGPL-3.0.

## Where results go
Everything is written under `paths.drive_root` (default `MyDrive/zgpu/<project>`):
`optuna/<study>.db`, `best/model`, `best/best_trial.json`, `runs/<run_id>/metrics.json`,
`logs/experiment_history.csv`, plus copies of `spec.md` and the config.

## Drive path forms accepted by `--drive`
- `MyDrive/datasets/churn` or `datasets/churn` (both mean the same folder)
- `Shareddrives/<drive>/<folder>`
- a folder ID or `https://drive.google.com/drive/folders/<id>` link (Drive backend `api` only)
- an absolute local path (useful with Google Drive for desktop or for testing)
