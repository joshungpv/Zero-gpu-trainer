<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/zgpu-banner-dark.png">
    <img alt="zero-gpu-trainer (zgpu)" src="assets/logo/zgpu-banner-light.png" width="640">
  </picture>
</p>

<p align="center">
  <b>Mô tả bài toán bằng một câu, chỉ thư mục dữ liệu trên Google Drive, nhận lại model tốt nhất.</b><br>
  Huấn luyện và tinh chỉnh chạy trên Google Colab hoặc một máy GPU thuê qua SSH. Máy của bạn không cần GPU.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg">
  <img alt="Colab CLI: Linux, macOS, WSL" src="https://img.shields.io/badge/Colab%20CLI-Linux%20%7C%20macOS%20%7C%20WSL-555.svg">
</p>

---

## Vì sao có zgpu

Huấn luyện một mô hình truyền thống (bảng, văn bản, phân loại ảnh, phát hiện vật thể) thường tốn công ở những việc lặp lại: xem dữ liệu, viết config, chia tập, chạy tuning, canh Colab bị ngắt, nhớ tắt runtime. `zgpu` gói những việc đó thành một lệnh:

- **Một prompt, một thư mục Drive.** zgpu đọc metadata và một mẫu nhỏ, sinh `spec.md` và `config/experiment.yaml`, rồi chạy.
- **Không cần GPU ở máy.** Máy bạn chỉ lập kế hoạch và chạy smoke test trên CPU. Mọi việc nặng chạy trên Colab và runtime luôn được tắt khi xong, kể cả khi lỗi.
- **Chạy tiếp được khi mất kết nối.** Study Optuna và model tốt nhất được lưu lên Drive sau mỗi trial; chạy lại cùng lệnh là tiếp tục.
- **Không rò rỉ dữ liệu.** Tập test cố định theo seed, chỉ dùng một lần ở bước đánh giá cuối, có kiểm tra dấu vân tay.
- **Agent chỉ lập kế hoạch.** agy (mặc định) hoặc claude đề xuất config; code huấn luyện cố định theo template.

## Quick Start

```bash
# 1. Cài zgpu và Google Colab CLI (Linux, macOS, WSL). Trong bản clone: pip install -e .
curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash

# 2. Đăng nhập một lần: mở link được in ra, cho phép truy cập, dán mã vào terminal
zgpu auth

# 3. Chạy
zgpu run --prompt "Dự đoán khách hàng rời bỏ (cột Churn), tối ưu F1" --drive "MyDrive/datasets/churn"
```

Chạy ở một thư mục bất kỳ: lần đầu zgpu tự tạo `config/`, `AGENTS.md`, `logs/` (hoặc gọi `zgpu init`). Thêm `--dry-run` để chỉ xem kế hoạch, không dùng Colab.

## Ví dụ 1: dữ liệu bảng trên CPU (vài phút, không cần lượt GPU)

Dự đoán khách hàng rời bỏ trên bộ Telco Customer Churn (CSV công khai của IBM, khoảng 7.000 dòng):

```bash
mkdir churn && cd churn
zgpu run --gpu cpu \
  --url https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv \
  --drive MyDrive/zgpu/churn \
  --prompt "Dự đoán cột Churn (khách hàng rời bỏ), tối ưu F1, 30 trials"
zgpu status
```

- `--url` tải file thẳng vào Drive qua một runtime Colab CPU ngắn, không qua máy bạn.
- zgpu tự bỏ cột mã `customerID`, đọc `TotalCharges` thành số, chọn metric F1 theo prompt, dùng LightGBM.
- Lần chạy thử với 8 trial cho F1 macro khoảng 0,72 và ROC AUC khoảng 0,84 trên tập test.

## Ví dụ 2: YOLO phát hiện vật thể trên ảnh drone (VisDrone)

```bash
mkdir visdrone-yolo && cd visdrone-yolo && zgpu init

# Tải VisDrone vào Drive (train ~1.5 GB, val ~82 MB, test-dev ~311 MB)
zgpu data fetch --drive MyDrive/zgpu/visdrone \
  --url https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip \
  --url https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip \
  --url https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip

# Xem kế hoạch (không tốn GPU), rồi chạy thật bằng cùng lệnh không có --dry-run
zgpu run --dry-run --drive MyDrive/zgpu/visdrone \
  --prompt "Huấn luyện YOLO phát hiện vật thể trên ảnh drone VisDrone, tối ưu mAP50-95, dùng test-dev làm tập test"
zgpu run --drive MyDrive/zgpu/visdrone \
  --prompt "Huấn luyện YOLO phát hiện vật thể trên ảnh drone VisDrone, tối ưu mAP50-95, dùng test-dev làm tập test"

zgpu watch     # ở terminal khác: bước đang chạy, runtime, log, trial tốt nhất
zgpu status
```

zgpu nhận ra định dạng VisDrone, ghi `data.format: visdrone`, chuyển sang định dạng YOLO trên Colab và dùng `test-dev` làm tập test. Mặc định: `yolo11n.pt`, 30 epoch mỗi trial, 3 trial, GPU T4, trần 6 giờ. Có thể ghi vào prompt các tuỳ chọn như "yolo11s", "50 epochs", "5 trials", "tối đa 4 giờ", "L4".

Kết quả trên Drive, ở `MyDrive/zgpu/visdrone/`:

| Đường dẫn | Nội dung |
|---|---|
| `best/model/best.pt`, `best/best_trial.json` | trọng số tốt nhất theo mAP50-95 trên val, và tham số của nó |
| `runs/<run_id>/metrics.json` | mAP50-95, mAP50, precision, recall trên test-dev (đo một lần) |
| `yolo_trials/`, `optuna/` | từng trial (weights mỗi epoch) và study, dùng để chạy tiếp |
| `spec.md`, `config/`, `logs/` | bản sao trạng thái của lần chạy |

## Ví dụ 3: chạy trên máy GPU thuê qua SSH

Khi Colab không cấp GPU, bạn có thể thuê một máy GPU (RunPod, Vast.ai, Lambda, máy ảo đám mây) hoặc dùng máy chủ của mình. zgpu chỉ cần địa chỉ SSH và khoá SSH, không cần đăng nhập Google.

```bash
mkdir churn-ssh && cd churn-ssh && zgpu init

# Kiểm tra máy đã vào được bằng khoá (zgpu không dùng mật khẩu)
ssh -p 22022 -i ~/.ssh/id_ed25519 root@203.0.113.10 nvidia-smi

# Tải dữ liệu thẳng lên máy thuê, chạy tuning và đánh giá, trần cứng 2 giờ
zgpu run --host root@203.0.113.10:22022 --key ~/.ssh/id_ed25519 --max-hours 2 \
  --url https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv \
  --prompt "Dự đoán khách hàng rời mạng (Churn), tối ưu F1, 30 trials"
```

Dữ liệu đã có sẵn trên máy thì dùng `--drive /workspace/data/visdrone` (đường dẫn trên máy thuê) thay cho `--url`. Muốn khỏi gõ lại, ghi vào `config/experiment.yaml`:

```yaml
compute:
  backend: ssh
ssh:
  host: 203.0.113.10
  user: root
  port: 22022
  key_path: ~/.ssh/id_ed25519
  max_runtime_hours: 2        # bắt buộc, tối đa 72
```

Khác với Colab:

- **Lưu trữ:** máy thuê không mount Drive. Study Optuna, model tốt nhất và metrics nằm ở `~/zgpu/state/<project>/` trên máy đó, và được chép về `runs/<project>/` trên máy bạn sau mỗi trial (rsync, không có thì scp). Có `rclone` trên máy thuê thì đặt `ssh.rclone_remote: gdrive:zgpu/<project>` để chép thêm lên Drive.
- **Chạy tiếp:** job chạy tách khỏi kết nối SSH. Rớt mạng thì zgpu tự nối lại và đọc tiếp log; tắt máy bạn thì `zgpu remote follow` để xem tiếp. Thuê máy mới thì chạy lại cùng lệnh: zgpu gửi bản study ở `runs/<project>/` lên và tuning chạy tiếp.
- **Tắt máy:** zgpu luôn dừng job khi xong hoặc khi lỗi, và trên máy thuê job bị cắt ở `ssh.max_runtime_hours` kể cả khi mất kết nối. **Nhưng máy thuê vẫn tính tiền cho tới khi bạn tắt nó trên trang nhà cung cấp.** zgpu nhắc điều này ở cuối mỗi lần chạy.
- **GPU:** job dùng GPU có sẵn trên máy, `--gpu` không có tác dụng. Lần đầu zgpu tạo venv ở `~/zgpu/venv` (dùng lại torch có sẵn trong image) và cài thư viện cần thiết.

## Cách hoạt động

```mermaid
flowchart LR
  A["prompt + thư mục Drive<br/>(hoặc --url)"] --> B["Đọc metadata<br/>+ mẫu nhỏ"]
  B --> C["Lập kế hoạch<br/>agy / claude / heuristic"]
  C --> D["spec.md<br/>config/experiment.yaml"]
  D --> E["zgpu check<br/>(CPU, máy bạn)"]
  subgraph COLAB["Google Colab hoặc máy SSH"]
    F1["tải code + copy dữ liệu"] --> F2["Optuna tuning<br/>lưu lên Drive mỗi trial"]
    F2 --> F3["đánh giá tập test<br/>(một lần)"]
  end
  E --> F1
  F3 --> G["tắt runtime / dừng job (luôn luôn)<br/>bảng best_model"]
```

| Template | Dữ liệu | Model | Metric mặc định |
|---|---|---|---|
| `tabular` | CSV, TSV, Parquet, JSONL | LightGBM (hoặc random forest, logistic, ridge) | ROC AUC / F1 / RMSE |
| `text` | bảng có cột văn bản + nhãn | TF-IDF + Logistic Regression | F1 macro |
| `image` | thư mục ảnh theo lớp | ResNet-18 fine-tune (torch) | accuracy |
| `detection` | VisDrone, COCO, Pascal VOC, YOLO | Ultralytics YOLO | mAP50-95 |

Bố cục dữ liệu chi tiết: [docs/DATA_CONVENTIONS.md](docs/DATA_CONVENTIONS.md).

## Các lệnh

| Lệnh | Việc |
|---|---|
| `zgpu init [thư mục]` | Tạo thư mục làm việc: config, `AGENTS.md`, `logs/`, `.gitignore` |
| `zgpu auth` | Đăng nhập một lần (Colab CLI + cách đọc Drive). `--check`, `--logout`, `--kaggle-json` |
| `zgpu run --prompt ... --drive ... \| --url ...` | Luồng đầy đủ. `--dry-run`, `--agent agy\|claude\|none`, `--gpu T4\|L4\|A100\|cpu`, `--host user@máy:cổng --key ... --max-hours ...` (SSH) |
| `zgpu data fetch --url ... [--url ...] --drive ...` | Tải dữ liệu thẳng vào Drive qua Colab: http(s), Google Drive, Hugging Face, Kaggle |
| `zgpu check [--strict]` | Kiểm cú pháp, config, đăng nhập, smoke test trên dữ liệu giả |
| `zgpu watch` | Theo dõi trực tiếp trong terminal |
| `zgpu status` | Bảng các lần chạy tốt nhất |
| `zgpu profile --drive ...` | Chỉ in hồ sơ dữ liệu |
| `zgpu colab status \| run "<lệnh>" \| stop` | Điều khiển runtime Colab bằng tay |
| `zgpu remote status \| run "<lệnh>" \| stop \| sync \| follow` | Như trên, cho backend đang chọn (Colab hoặc SSH). `sync` chép state về, `follow` xem tiếp log job SSH |
| `zgpu tune` / `zgpu eval` / `zgpu train` | Các bước chạy trên Colab (job tự gọi) |

## Cấu hình chính

Tất cả nằm trong `config/experiment.yaml`, là file YAML phẳng để người hoặc agent đọc và sửa giữa chừng:

- **Ngân sách và điểm dừng:** `tuning.n_trials`, `tuning.timeout_minutes`, `tuning.target_score` (dừng sớm khi đạt), `colab.max_runtime_hours` (trần cứng cho cả job).
- **GPU:** `colab.gpu`, `colab.gpu_fallbacks` (ví dụ `[L4]`), `colab.alloc_retries`.
- **Nơi chạy:** `compute.backend: colab` (mặc định) hoặc `ssh`, cùng mục `ssh:` (host, user, port, key_path, workdir, max_runtime_hours, sync_back, rclone_remote).
- **Agent:** `agent.default: agy`, `agent.fallback: claude`, `agent.timeout_seconds`.
- **LOCKED:** `split:` và `evaluation:`. Agent không được sửa, trừ khi bạn yêu cầu rõ.

## Bảo đảm an toàn

- **Thông tin đăng nhập** nằm trong `~/.zgpu/` (thư mục 0700, file 0600) hoặc keyring của hệ điều hành, không bao giờ trong repo. zgpu không in token ra log.
- **Không rò rỉ dữ liệu:** split cố định theo seed, tập test chỉ dùng trong `zgpu eval`, dấu vân tay lệch thì từ chối đánh giá.
- **Không đốt quota:** runtime Colab luôn được tắt trong khối `finally`. Với SSH, job luôn bị dừng và có trần giờ chạy ngay trên máy thuê; việc tắt máy thuê là của bạn.
- **SSH chỉ dùng khoá:** không nhận mật khẩu trong config, khoá phải nằm ngoài thư mục làm việc (thường là `~/.ssh`), và `runs/`, `*.pem`, `id_*` nằm trong `.gitignore`.
- **Agent bị giới hạn:** chỉ trả về JSON kế hoạch theo schema. zgpu tự ghi file, bỏ mọi thay đổi ở mục LOCKED và ở `compute`/`ssh`, và bỏ kế hoạch nếu agent đổi loại dữ liệu khác với hồ sơ. Quy tắc chung cho mọi agent ở [AGENTS.md](AGENTS.md).

## Câu hỏi thường gặp

<details>
<summary><b>Colab báo "Allocation refused (precondition failed)"</b></summary>

Colab không cấp runtime GPU lúc đó. Thường là hết lượt GPU miễn phí, hoặc còn runtime cũ chưa tắt.

1. Xem `zgpu colab status` và tắt runtime thừa bằng `colab stop -s <tên>`.
2. Chờ vài tiếng rồi chạy lại cùng lệnh.
3. Với dữ liệu bảng hoặc văn bản, chạy trên CPU: thêm `--gpu cpu`.
4. Có Colab Pro thì thử `--gpu L4`, hoặc đặt `colab.gpu_fallbacks: [L4]`.
</details>

<details>
<summary><b><code>zgpu auth</code> không mở trình duyệt</b></summary>

Đúng là như vậy: Google Colab CLI in ra một link thay vì mở trình duyệt. Bạn mở link bằng trình duyệt bất kỳ (máy khác cũng được), cho phép truy cập, rồi chép mã Google hiện ra và dán vào terminal. Lần mount Drive đầu tiên trên Colab có thể in thêm một link xác nhận, sau đó nhấn Enter.
</details>

<details>
<summary><b>Mất kết nối giữa chừng thì sao?</b></summary>

Chạy lại đúng lệnh cũ. Study Optuna và model tốt nhất đã ở trên Drive; trial đang dở được chạy lại với cùng tham số, và YOLO tiếp tục từ `last.pt`. Với SSH, job vẫn chạy trên máy thuê khi bạn mất mạng: `zgpu remote follow` để xem tiếp, `zgpu remote sync` để chép state về.
</details>

<details>
<summary><b>Dùng trên Windows được không?</b></summary>

Google Colab CLI chỉ chạy trên Linux và macOS, nên hãy dùng WSL với `install.sh`. `install.ps1` chỉ cài `zgpu` (để dùng các lệnh như `init`, `check`, `profile`, `status`).
</details>

<details>
<summary><b>Muốn xem biểu đồ các trial?</b></summary>

Tải file study từ Drive (`MyDrive/zgpu/<project>/optuna/<project>.db`), rồi:

```bash
pip install optuna-dashboard
optuna-dashboard sqlite:///path/to/<project>.db
```
</details>

## Cài đặt khác

```bash
pip install "git+https://github.com/joshungpv/Zero-gpu-trainer"        # hoặc: uv tool install / pipx install
pip install google-colab-cli                                            # Colab CLI, Python >= 3.12
```

- Chọn nhánh hoặc tag: `curl ... | ZGPU_REF=<tag> bash`. Bỏ Colab CLI: `curl ... | bash -s -- --no-colab`. Cập nhật: chạy lại lệnh cài.
- Windows: `irm https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.ps1 | iex`.
- Gỡ: chạy `zgpu auth --logout` để xoá thông tin đăng nhập, rồi `uv tool uninstall zero-gpu-trainer` hoặc `pipx uninstall zero-gpu-trainer`.

## Phát triển

```bash
git clone https://github.com/joshungpv/Zero-gpu-trainer && cd Zero-gpu-trainer
pip install -e ".[dev]"
pytest -q tests/test_smoke.py      # hoặc: zgpu check
```

Smoke test chạy trên CPU với dữ liệu giả, gồm các lần `zgpu run` đầy đủ với `colab.backend: local` (chạy các bước Colab ngay trên máy) và với backend SSH, bộ chuyển định dạng phát hiện vật thể, và Colab CLI, ssh/scp/rsync, agent, Ultralytics giả lập.

## Giấy phép

- zero-gpu-trainer: [MIT](LICENSE).
- Template `detection` dùng [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), giấy phép **AGPL-3.0**. Hãy kiểm tra điều khoản (hoặc giấy phép thương mại của Ultralytics) trước khi đưa vào sản phẩm hay dịch vụ.
- Dữ liệu trong các ví dụ thuộc chủ sở hữu tương ứng (VisDrone, IBM Telco Customer Churn); kiểm tra giấy phép của từng bộ trước khi dùng.
- Logo trong `assets/logo/` là thiết kế riêng của dự án, phát hành cùng giấy phép MIT.
