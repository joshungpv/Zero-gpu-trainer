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

## Object detection (template `detection`, Ultralytics YOLO)
Ultralytics is licensed **AGPL-3.0**: check its terms (or Ultralytics' commercial
license) before shipping a product or service built on it.

| `data.format` | Layout zgpu recognises |
|---|---|
| `visdrone` | `VisDrone2019-DET-<split>/images/*.jpg` + `annotations/*.txt` (`x,y,w,h,score,class,trunc,occl`; score 0 and class 0/11 are skipped; classes 1–10 → pedestrian … motor) |
| `coco` | COCO json (`instances_*.json` or any json with `images`/`annotations`/`categories`) + the image files anywhere in the folder |
| `voc` | `Annotations/*.xml` + `JPEGImages/`, optional `ImageSets/Main/{train,val,test}.txt`; `difficult` objects skipped |
| `yolo` | `images/<split>/` + `labels/<split>/*.txt`, optional `data.yaml` with class names |

- Splits: a split the dataset ships is used as is (folder or file names containing
  `train`, `val`, `test`, e.g. VisDrone `test-dev` becomes the hold-out test set).
  Missing splits are carved from train with the seed (LOCKED, fingerprinted).
- Several downloads in one folder are fine (e.g. the three VisDrone zips, extracted or not);
  images with the same file name are kept once.
- Conversion runs on Colab (`/content/zgpu_work/yolo_data`, images symlinked, labels in YOLO txt).
- Metrics: `map50_95` (primary), `map50`, precision, recall.

## Where results go
Everything is written under `paths.drive_root` (default `MyDrive/zgpu/<project>`):
`optuna/<study>.db`, `best/model`, `best/best_trial.json`, `runs/<run_id>/metrics.json`,
`logs/experiment_history.csv`, plus copies of `spec.md` and the config.

## Drive path forms accepted by `--drive`
- `MyDrive/datasets/churn` or `datasets/churn` (both mean the same folder)
- `Shareddrives/<drive>/<folder>`
- a folder ID or `https://drive.google.com/drive/folders/<id>` link (Drive backend `api` only)
- an absolute local path (useful with Google Drive for desktop or for testing)
