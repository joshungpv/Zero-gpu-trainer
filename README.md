# zero-gpu-trainer (`zgpu`)

Huấn luyện và tinh chỉnh mô hình AI truyền thống trên **Google Colab** chỉ bằng một câu mô tả và một thư mục Google Drive. Máy của bạn **không cần GPU**: nó chỉ đọc metadata, sinh kế hoạch và chạy smoke test.

```
prompt + thư mục Drive
  → zgpu đọc metadata/mẫu nhỏ   → spec.md + config/experiment.yaml (agent agy/claude hoặc heuristic)
  → zgpu check (local, CPU)     → Colab: tải code → copy dữ liệu → Optuna (resume trên Drive)
  → đánh giá hold-out test      → tắt runtime (luôn luôn, kể cả khi lỗi) → bảng best_model
```

## Quick Start

```bash
pip install -e .
zgpu auth
zgpu run --prompt "Dự đoán khách hàng rời bỏ (cột churn), ưu tiên F1" --drive "MyDrive/datasets/churn"
```

Yêu cầu: Python ≥ 3.10; Google Colab CLI chạy trên **Linux/macOS** với Python ≥ 3.12 (`zgpu auth` sẽ nhắc cài `pip install google-colab-cli` nếu chưa có).

## Ví dụ đầy đủ: YOLO phát hiện vật thể trên ảnh drone (VisDrone)

Từ máy chưa có gì đến model tốt nhất trên Drive. Máy bạn không cần GPU.

```bash
# 1. Cài (Linux, macOS hoặc WSL): zgpu + Google Colab CLI
curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash

# 2. Tạo thư mục làm việc
mkdir visdrone-yolo && cd visdrone-yolo
zgpu init

# 3. Đăng nhập một lần: mở link Colab in ra, dán mã; rồi chọn cách đọc Drive (mặc định: colab)
zgpu auth

# 4. Tải VisDrone thẳng vào Drive (train ~1.5 GB, val ~82 MB, test-dev ~311 MB), qua Colab
zgpu data fetch --drive MyDrive/zgpu/visdrone \
  --url https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip \
  --url https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip \
  --url https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip

# 5. Xem kế hoạch trước (không tốn GPU): sinh spec.md + config/experiment.yaml
zgpu run --dry-run --drive MyDrive/zgpu/visdrone \
  --prompt "Huấn luyện YOLO phát hiện vật thể trên ảnh drone VisDrone, tối ưu mAP50-95, dùng test-dev làm tập test"

# 6. Chạy thật (cùng lệnh, bỏ --dry-run). Tuỳ chọn: thêm "yolo11s", "50 epochs", "3 trials", "tối đa 6 giờ" vào prompt
zgpu run --drive MyDrive/zgpu/visdrone \
  --prompt "Huấn luyện YOLO phát hiện vật thể trên ảnh drone VisDrone, tối ưu mAP50-95, dùng test-dev làm tập test"

# 7. Theo dõi ở terminal khác: bước đang chạy, runtime Colab, log, trial tốt nhất
zgpu watch

# 8. Xem kết quả
zgpu status
```

Kết quả nằm trên Drive ở `MyDrive/zgpu/visdrone/`:
- `best/model/best.pt`: trọng số YOLO tốt nhất (theo mAP50-95 trên val), `best/best_trial.json`: tham số của nó
- `runs/<run_id>/metrics.json`: mAP50-95, mAP50, precision, recall trên test-dev (đo một lần)
- `yolo_trials/`: từng trial (weights mỗi epoch, nên mất kết nối thì chạy lại lệnh ở bước 6 để chạy tiếp), `optuna/`: study
- `spec.md`, `config/experiment.yaml`, `logs/`: bản sao trạng thái của lần chạy

Lưu ý:
- zgpu tự nhận định dạng VisDrone, ghi `data.format: visdrone` vào config, và chuyển sang định dạng YOLO trên Colab trước khi huấn luyện. Mặc định dùng `yolo11n.pt`, 30 epoch mỗi trial, 3 trial, GPU T4, trần 6 giờ. Mỗi trial là một lần huấn luyện đầy đủ, nên một lần chạy có thể mất vài giờ.
- Nếu Colab báo "Allocation refused" (hết lượt GPU miễn phí, hoặc còn runtime cũ): xem `zgpu colab status`, tắt runtime thừa, chờ một lúc, hoặc thử `--gpu L4` (Colab Pro). Có thể đặt `colab.gpu_fallbacks: [L4]` trong config để tự thử GPU khác.
- YOLO dùng thư viện Ultralytics, giấy phép **AGPL-3.0**: kiểm tra điều khoản trước khi đưa vào sản phẩm.

## Ví dụ nhanh trên CPU (không cần GPU, không bị "Allocation refused")

Dự đoán khách hàng rời bỏ trên bộ Telco Customer Churn (file CSV công khai của IBM, khoảng 7.000 dòng, cột target `Churn`). LightGBM chạy trên runtime **CPU** của Colab nên không chờ lượt GPU:

```bash
mkdir churn && cd churn && zgpu init
zgpu run --gpu cpu \
  --url https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv \
  --drive MyDrive/zgpu/churn \
  --prompt "Dự đoán cột Churn (khách hàng rời bỏ), tối ưu F1, 30 trials"
zgpu status
```

- zgpu tự bỏ cột `customerID` (mã định danh), đọc `TotalCharges` thành số (vài ô trống thành giá trị thiếu), chọn metric F1 theo prompt.
- Thử trên máy dựng với 8 trial: F1 macro trên tập test khoảng 0,72, ROC AUC khoảng 0,84.
- Model tốt nhất ở `MyDrive/zgpu/churn/best/model`, kết quả ở `MyDrive/zgpu/churn/runs/<run_id>/metrics.json`.

## Cài thẳng từ GitHub (không cần clone)

Một dòng, cài cả `zgpu` và Google Colab CLI (Linux, macOS, WSL; dùng uv hoặc pipx nếu có, không thì tạo venv riêng trong `~/.local/share/zgpu`):

```bash
curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash
```

Hoặc tự cài bằng pip / uv / pipx:

```bash
pip install "git+https://github.com/joshungpv/Zero-gpu-trainer"          # hoặc
uv tool install "git+https://github.com/joshungpv/Zero-gpu-trainer"      # hoặc pipx install ...
pip install google-colab-cli                                              # Colab CLI (Python >= 3.12)
```

Sau đó làm việc trong một thư mục bất kỳ:

```bash
mkdir thi-nghiem-churn && cd thi-nghiem-churn
zgpu init        # tạo config/experiment.yaml, AGENTS.md, CLAUDE.md, GEMINI.md, logs/, .gitignore
zgpu auth
zgpu run --prompt "..." --drive "MyDrive/datasets/churn"
```

- Template, cấu hình mặc định và bộ quy tắc agent nằm sẵn trong gói, nên không cần repo. `zgpu run` ở thư mục chưa `init` sẽ tự tạo các file này.
- Thư mục làm việc là thư mục hiện tại (hoặc thư mục cha gần nhất có `config/experiment.yaml`, hoặc biến `ZGPU_WORKSPACE`). Template riêng đặt trong `templates/` của thư mục đó sẽ được ưu tiên.
- `zgpu check` ở bản cài này chạy selftest có sẵn trong gói (dữ liệu giả, CPU) thay cho `tests/`.
- Chọn nhánh hoặc tag: `curl ... | ZGPU_REF=v0.1.0 bash`, bỏ Colab CLI: `... | bash -s -- --no-colab`. Cập nhật: chạy lại đúng lệnh cài.
- Windows: `irm https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.ps1 | iex` cài `zgpu`, nhưng Colab CLI chỉ chạy trên Linux/macOS, nên để chạy trọn luồng hãy dùng WSL với `install.sh`.
- Gỡ: `uv tool uninstall zero-gpu-trainer` / `pipx uninstall zero-gpu-trainer` / xoá `~/.local/share/zgpu`; xoá thông tin đăng nhập bằng `zgpu auth --logout`.

## Tải dữ liệu thẳng vào Drive (`zgpu data fetch`)

```bash
zgpu data fetch --url "https://example.com/churn.zip" --drive "MyDrive/datasets/churn"
zgpu run --prompt "Dự đoán churn" --url "https://huggingface.co/datasets/<org>/<name>"   # tải rồi chạy luôn
```

Một runtime Colab **CPU** ngắn có mount Drive tải thẳng từ link (đường truyền của Google, không qua máy bạn), giải nén an toàn, chép vào thư mục Drive, rồi luôn được tắt kể cả khi lỗi. Khi đọc Drive qua Colab, cùng runtime đó đọc luôn metadata để `zgpu run --url` không phải mở runtime thứ hai.

| Link | Ghi chú |
|---|---|
| `https://...` file trực tiếp (zip, tar, csv, parquet...) | |
| Google Drive `.../file/d/<id>` hoặc `.../drive/folders/<id>` | file/thư mục chia sẻ công khai, tải bằng `gdown` trên VM |
| `https://huggingface.co/datasets/<org>/<name>` hoặc `hf:<org>/<name>` | dataset công khai |
| `https://www.kaggle.com/datasets/<owner>/<name>` hoặc `kaggle:<owner>/<name>` | cần token: `zgpu auth --kaggle-json ~/Downloads/kaggle.json` |
| `https://www.kaggle.com/competitions/<name>` hoặc `kaggle-comp:<name>` | cần token và đã bấm chấp nhận luật cuộc thi trên Kaggle |

- Không có `--drive` thì lưu vào `MyDrive/zgpu-datasets/<tên>`. `--no-extract` giữ nguyên file nén, `--keep-archive` giữ cả file nén lẫn bản giải nén.
- Token Kaggle lưu trong keyring hoặc `~/.zgpu/kaggle.json` (0600); chỉ được chép lên VM trong lúc tải và bị xoá ngay sau đó.
- Giới hạn: dung lượng trống trên Drive của bạn và đĩa của runtime Colab (khoảng vài chục GB).

## Các lệnh

| Lệnh | Việc |
|---|---|
| `zgpu init [thư mục]` | Tạo thư mục làm việc (config, AGENTS.md, logs/) khi cài không qua clone |
| `zgpu auth` | Xác thực một lần: đăng nhập Colab CLI + chọn cách đọc Drive. `--check` để kiểm tra nhanh, `--logout` để xoá, `--kaggle-json` để lưu token Kaggle |
| `zgpu data fetch --url ... [--drive ...]` | Tải dataset từ link thẳng vào Drive qua Colab |
| `zgpu run --prompt ... --drive ... \| --url ... [--dry-run] [--agent agy\|claude\|none] [--gpu T4]` | Luồng end-to-end. `--dry-run` chỉ sinh `spec.md` + config để bạn duyệt |
| `zgpu check [--strict]` | py_compile, kiểm config, kiểm auth + Colab CLI, smoke test dữ liệu giả |
| `zgpu status` | Bảng các lần chạy tốt nhất từ `logs/experiment_history.csv` |
| `zgpu watch` | Màn hình terminal trực tiếp: bước đang chạy, trạng thái runtime Colab, log, trial tốt nhất |
| `zgpu colab status \| run "<cmd>" \| stop` | Điều khiển runtime Colab bằng tay |
| `zgpu profile --drive ...` | Chỉ in hồ sơ dữ liệu (metadata + mẫu nhỏ) |
| `zgpu tune` / `zgpu eval` / `zgpu train` | Các bước chạy trên Colab (job tự gọi; cũng chạy tay được) |

## Xác thực (`zgpu auth`)

- **Colab:** dùng [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) chính thức (lệnh `colab`). Nó **không tự mở trình duyệt**: `zgpu auth` in ra một link đăng nhập Google, bạn mở link bằng trình duyệt bất kỳ (máy khác cũng được), cho phép truy cập, rồi chép mã Google hiện ra và dán vào terminal. Token do Colab CLI giữ trong keyring của hệ điều hành; zgpu không sao chép. Có thể dùng `zgpu auth --adc` nếu bạn dùng gcloud ADC.
- **Drive**, chọn một trong ba:
  - `colab` (mặc định): mount Drive trên một runtime **CPU** ngắn để đọc metadata, xong là tắt. Không cần cài thêm gì. Lần mount đầu trên VM mới có thể in một link xác nhận: mở link rồi nhấn Enter.
  - `local`: đọc từ thư mục Google Drive for desktop trên máy bạn (nhanh nhất).
  - `api`: Drive API với OAuth client riêng của bạn (`pip install -e '.[drive]'`, `--client-secret file.json`), nhận cả folder ID/URL.
- Mọi thứ nằm trong `~/.zgpu/` (thư mục 0700, file 0600) hoặc keyring, không bao giờ trong repo. `.gitignore` chặn `.zgpu/`, `*.token`, `credentials.json`, `token.json`.

## Agent (agy mặc định, claude dự phòng)

`config/experiment.yaml` → `agent: {default: agy, fallback: claude, timeout_seconds: 300}`; ghi đè bằng `zgpu run --agent claude`.
Agent **chỉ lập kế hoạch**: nhận prompt + hồ sơ dữ liệu, trả về JSON (`config` + `spec_markdown`, có `--json-schema`). zgpu tự ghi file sau khi kiểm tra; mục `split`/`evaluation` bị bỏ qua nếu agent cố sửa. Nếu cả hai agent lỗi, planner heuristic vẫn chạy.

- claude: `claude -p ... --output-format json --permission-mode plan --tools "" --json-schema ...` (đã kiểm tra với Claude Code 2.1.358)
- agy: `agy -p ... --output-format json --json-schema ... --print-timeout Ns` (theo tài liệu headless của Antigravity CLI; stdin luôn là /dev/null vì lỗi stdout rỗng đã biết)

Quy tắc chung cho mọi agent nằm trong `AGENTS.md`; `CLAUDE.md` và `GEMINI.md` chỉ import file đó.

## Template, ngân sách, quy ước dữ liệu

- Template có sẵn trong gói (`src/resources/templates/`): `tabular` (LightGBM, CPU), `text` (TF-IDF + Logistic Regression), `image` (ResNet-18 fine-tune, cần torch, GPU T4), `detection` (Ultralytics YOLO, AGPL-3.0, bộ chuyển cố định cho VisDrone/COCO/VOC/YOLO, GPU T4). Code huấn luyện cố định trong `src/train.py`. Thêm template riêng bằng file `templates/<tên>.yaml` trong thư mục làm việc.
- Điểm dừng: `tuning.n_trials`, `tuning.timeout_minutes`, `tuning.target_score` (dừng sớm khi đạt), `colab.max_runtime_hours` (trần cứng cho cả job). Prompt như "20 trials, tối đa 2 giờ, A100" cũng được hiểu.
- Bố cục dữ liệu trên Drive: xem [docs/DATA_CONVENTIONS.md](docs/DATA_CONVENTIONS.md). Lỗi bố cục được liệt kê trong `spec.md`.

## Chịu lỗi và chống rò rỉ

- Optuna dùng SQLite trên đĩa local của VM (SQLite trên Drive mount khoá không ổn định) và **chép lên `paths.drive_root` sau mỗi trial**, cùng với model tốt nhất. Chạy lại cùng lệnh là resume; trial đang chạy dở khi mất kết nối được chạy lại với cùng tham số; model ảnh lưu checkpoint mỗi epoch.
- Split train/val/test cố định theo seed (`src/data_loader.py`, LOCKED). Tập test chỉ dùng trong `zgpu eval`; dấu vân tay split được kiểm lại, lệch là từ chối đánh giá.

## Trạng thái phẳng trên đĩa

`spec.md`, `config/experiment.yaml`, `logs/run_state.json`, `logs/run.log`, `logs/profile.json`, `logs/experiment_history.csv`. Agent nào vào giữa chừng đọc các file này là chạy tiếp được.

## Xem kết quả

- `zgpu watch` trong một terminal khác khi `zgpu run` đang chạy.
- Biểu đồ trial bằng [optuna-dashboard](https://github.com/optuna/optuna-dashboard): tải file study về từ Drive (`MyDrive/zgpu/<project>/optuna/<project>.db`), rồi
  ```bash
  pip install optuna-dashboard
  optuna-dashboard sqlite:///path/to/<project>.db
  ```

## Phát triển

```bash
pip install -e ".[dev]"
pytest -q tests/test_smoke.py     # hoặc: zgpu check
```

Smoke test chạy trên CPU với dữ liệu giả, gồm một lần `zgpu run` đầy đủ với `colab.backend: local` (chạy các bước Colab ngay trên máy). Test huấn luyện ảnh tự bỏ qua nếu chưa có torch.

## Giấy phép

MIT
