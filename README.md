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

## Các lệnh

| Lệnh | Việc |
|---|---|
| `zgpu auth` | Xác thực một lần: đăng nhập Colab CLI + chọn cách đọc Drive. `--check` để kiểm tra nhanh, `--logout` để xoá |
| `zgpu run --prompt ... --drive ... [--dry-run] [--agent agy\|claude\|none] [--gpu T4]` | Luồng end-to-end. `--dry-run` chỉ sinh `spec.md` + config để bạn duyệt |
| `zgpu check [--strict]` | py_compile, kiểm config, kiểm auth + Colab CLI, smoke test dữ liệu giả |
| `zgpu status` | Bảng các lần chạy tốt nhất từ `logs/experiment_history.csv` |
| `zgpu watch` | Màn hình terminal trực tiếp: bước đang chạy, trạng thái runtime Colab, log, trial tốt nhất |
| `zgpu colab status \| run "<cmd>" \| stop` | Điều khiển runtime Colab bằng tay |
| `zgpu profile --drive ...` | Chỉ in hồ sơ dữ liệu (metadata + mẫu nhỏ) |
| `zgpu tune` / `zgpu eval` / `zgpu train` | Các bước chạy trên Colab (job tự gọi; cũng chạy tay được) |

## Xác thực (`zgpu auth`)

- **Colab:** dùng [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) chính thức (lệnh `colab`). Lần đầu nó mở trình duyệt để đăng nhập Google và tự giữ token trong keyring của hệ điều hành; zgpu chỉ kiểm tra token có tồn tại, không sao chép. Có thể dùng `zgpu auth --adc` nếu bạn dùng gcloud ADC.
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

- `templates/tabular.yaml` (LightGBM, CPU), `templates/text.yaml` (TF-IDF + Logistic Regression), `templates/image.yaml` (ResNet-18 fine-tune, cần torch, GPU T4). Code huấn luyện cố định trong `src/train.py`.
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
