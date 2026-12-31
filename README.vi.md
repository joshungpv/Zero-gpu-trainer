<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/zgpu-banner-agent-dark.png">
    <img alt="zero-gpu-trainer (zgpu)" src="assets/logo/zgpu-banner-agent-light.png" width="640">
  </picture>
</p>

<p align="center">
  <b>Một bộ lệnh để agent lập trình huấn luyện model trên GPU mà máy bạn không có.</b><br>
  Agent tự viết code; <code>zgpu</code> chạy code đó trên Google Colab hoặc trên máy SSH của bạn, code và model được lưu trên Google Drive.
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Tiếng Việt</b>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg">
  <img alt="Colab CLI: Linux, macOS, WSL" src="https://img.shields.io/badge/Colab%20CLI-Linux%20%7C%20macOS%20%7C%20WSL-555.svg">
</p>

---

## Vì sao có zgpu

Claude Code, agy và các agent lập trình khác viết code huấn luyện rất tốt, nhưng trên laptop không có GPU thì chúng không có chỗ để chạy. Tự nối agent với Colab nghĩa là phải dùng notebook, xác nhận quyền Drive lại cho mỗi runtime, chép code qua lại và nhớ tắt runtime. `zgpu` gói những việc đó thành vài lệnh shell mà agent tự dùng được:

- **Một runtime cho cả phiên.** `zgpu up` bật một runtime Colab và mount Drive một lần. Các lệnh sau dùng lại runtime đó, nên Google chỉ hỏi quyền Drive một lần, không phải ở mỗi bước.
- **Code và model nằm trên Drive.** `zgpu push` chép dự án lên `MyDrive/zgpu/<dự án>/code`. Job chạy ở đó và ghi kết quả vào `MyDrive/zgpu/<dự án>/runs/<job>/`.
- **Làm cho agent dùng.** Job chạy nền, `zgpu logs -f`, `zgpu status --json` với mã thoát rõ ràng, và `AGENTS.md` hướng dẫn agent dùng tất cả những lệnh này.
- **Một bộ lệnh, nhiều nơi chạy.** `-t colab` (mặc định), `-t kaggle` cho GPU miễn phí của Kaggle, `-t gpu0` cho một Host trong `~/.ssh/config` của bạn, hoặc một máy GPU thuê. Nền tảng mới được thêm bằng một adapter, còn lệnh giữ nguyên.
- **Nhiều nơi cùng lúc.** `zgpu fan` chia một lần tinh chỉnh hoặc inference ra Colab, Kaggle và máy của bạn, rồi gộp trial Optuna và kết quả dự đoán về một chỗ.
- **Không quên tắt runtime.** Mỗi runtime có trần giờ chạy (`--max-hours`) và tự tắt khi tới trần.

Ngoài ra còn có luồng chạy bằng prompt (`zgpu run --prompt ...`): đọc hồ sơ dữ liệu, lập kế hoạch, tinh chỉnh bằng Optuna và đánh giá bằng template cố định, khi bạn muốn có một model truyền thống đã tinh chỉnh mà không phải viết code. Xem [luồng chạy bằng prompt](#tuỳ-chọn-luồng-chạy-bằng-prompt).

## Quick Start

```bash
# 1. Cài zgpu và Google Colab CLI (Linux, macOS, WSL). Trong bản clone: pip install -e .
curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash

# 2. Đăng nhập một lần: mở link được in ra, cho phép truy cập, dán mã vào terminal
zgpu auth

# 3. Trong thư mục dự án: một runtime, chạy code của bạn, rồi tắt
zgpu up --gpu T4 --max-hours 3
zgpu exec --push "python train.py"
zgpu down
```

Chỉ vậy thôi. Hoặc bạn chỉ cần bảo agent: *"Huấn luyện bằng zgpu trên T4, lưu model tốt nhất, rồi tắt runtime."*

## Dùng zgpu với Claude Code

1. Chạy `zgpu init` một lần trong dự án. Lệnh này thêm `AGENTS.md` (cùng `CLAUDE.md` và `GEMINI.md` để nhập nó), để agent biết các lệnh và quy tắc: kết quả ghi vào `$ZGPU_RUN_DIR`, lưu checkpoint mỗi epoch, chạy `zgpu down` khi xong.
2. Để Claude Code không hỏi trước mỗi lệnh `zgpu`, cho phép nó trong `.claude/settings.json` của dự án:

   ```json
   {
     "permissions": {
       "allow": ["Bash(zgpu:*)"]
     }
   }
   ```
3. Giao kết quả bạn muốn, ví dụ: *"Fine-tune ResNet-50 trên ảnh ở MyDrive/zgpu/plants/data bằng zgpu, giữ checkpoint trên Drive, rồi báo độ chính xác trên tập validation."*

Vòng làm việc của agent:

```bash
zgpu up --gpu T4 --max-hours 3                       # một lần mỗi phiên
zgpu exec --push --detach "python train.py --epochs 20"
zgpu status --json                                   # mã thoát 0 = runtime đang chạy, 3 = không có runtime
zgpu logs -f                                         # theo dõi; mã thoát = mã của job
zgpu kill                                            # dừng job, giữ runtime
zgpu down                                            # tắt runtime
```

Trong job có sẵn các biến môi trường: `ZGPU_RUN_DIR` (ghi kết quả vào đây), `ZGPU_JOB_ID`, `ZGPU_CODE_DIR`, `ZGPU_PROJECT_DIR`, `ZGPU_DATA_DIR` (`<dự án>/data`).

## Nơi chạy: Colab, Kaggle hoặc máy của bạn

Mọi lệnh cho agent đều nhận `-t/--target`. Không ghi thì nơi chạy là `colab`, hoặc `bridge.target` trong `config/experiment.yaml`, hoặc biến `$ZGPU_TARGET`.

```bash
zgpu up -t gpu0
zgpu exec -t gpu0 --push --detach "python train.py"
zgpu logs -t gpu0 -f
zgpu sync -t gpu0          # chép runs/ về ./runs/<dự án>/
zgpu down -t gpu0          # chỉ dừng job, máy vẫn bật
```

`gpu0` được đọc từ mục `Host gpu0` trong `~/.ssh/config` của bạn (HostName, User, Port và IdentityFile đều lấy từ đó). Bạn cũng có thể ghi `user@host:cổng`, hoặc đặt tên máy trong mục `targets:` của config.

| | `colab` | máy SSH (`gpu0`, máy thuê) |
|---|---|---|
| Code | `MyDrive/zgpu/<dự án>/code` | `~/zgpu/projects/<dự án>/code` trên máy đó |
| Kết quả | `MyDrive/zgpu/<dự án>/runs/<job>/` | `~/zgpu/projects/<dự án>/runs/<job>/` trên máy đó; `zgpu sync` chép về máy bạn. Đặt `rclone_remote` để chép thêm lên Drive |
| `zgpu up` | bật runtime, mount Drive một lần | kiểm tra kết nối và chuẩn bị venv (dùng lại torch có sẵn) |
| `zgpu down` | tắt runtime và trả hạn mức | dừng các job của zgpu; máy vẫn bật. **Máy thuê vẫn tính tiền cho tới khi bạn tắt nó trên trang nhà cung cấp.** |
| Trần giờ | `--max-hours` (mặc định 3, tối đa 24): runtime tự tắt | `--max-hours` (mặc định `ssh.max_runtime_hours`, tối đa 72): job bị dừng ngay trên máy |

### Kaggle (`-t kaggle`)

Kaggle cho dùng GPU miễn phí (khoảng 30 giờ mỗi tuần; T4 x2, P100 hoặc L4) và có API để chạy code mà không cần mở trình duyệt. Kaggle hợp làm chỗ dự phòng khi Colab từ chối GPU, và cho những lần huấn luyện dài chạy một mạch. Cách chạy khác Colab: **mỗi lần `zgpu exec -t kaggle` là một lượt chạy riêng.** zgpu đẩy một phiên bản mới của một script Kaggle riêng tư (`<bạn>/zgpu-<dự án>`), script này giải nén code của bạn, chạy lệnh từ đầu đến cuối rồi dừng. Giữa hai lần exec không còn gì được giữ lại.

```bash
uv tool install kaggle                                   # Kaggle CLI chính thức (bản 2.2 trở lên)
zgpu auth --kaggle-json ~/Downloads/kaggle.json          # kaggle.com > Settings > API
zgpu up -t kaggle --gpu T4 --max-hours 3                 # kiểm tra token; chưa chạy gì
zgpu exec -t kaggle --detach --data owner/my-dataset \
  "pip install -q -r requirements.txt && python train.py"
zgpu logs -t kaggle -f                                   # log trực tiếp; chạy xong thì tự tải kết quả về
zgpu status -t kaggle --json                             # queued / running / done / failed, lượt GPU còn lại
zgpu sync -t kaggle                                      # tải các lượt đã xong về ./runs/<dự án>/
```

| | `kaggle` |
|---|---|
| Code | gửi kèm mỗi lần exec (đã nén, tối đa `kaggle.max_code_mb`, mặc định 1 MB); `zgpu push` chỉ cho xem những gì sẽ được gửi |
| Dữ liệu | Kaggle Dataset, cuộc thi hoặc model ghi trong mục `kaggle:` của config hoặc `exec --data`, chỉ đọc, nằm dưới `/kaggle/input` (`$ZGPU_DATA_DIR`) |
| Kết quả | những gì lệnh ghi vào `$ZGPU_RUN_DIR` (`/kaggle/working`, tối đa 20 GB), tải về `./runs/<dự án>/<job>/` |
| `zgpu up` | kiểm tra CLI và token, đặt GPU và giới hạn giờ cho mỗi lượt; không bật gì cả |
| `zgpu down` / `kill` | **không dừng được lượt đang chạy**: API của Kaggle không có lệnh huỷ. zgpu đưa bạn đường dẫn tới trang để huỷ |
| Trần giờ | `--max-hours` (mặc định 3, tối đa 12) là giới hạn giờ của mỗi lượt; Kaggle dừng lượt chạy ở mốc đó |

Cần biết: GPU và mạng internet trên Kaggle có thể đòi tài khoản đã xác minh số điện thoại (kaggle.com > Settings). Nếu code không cần `pip install`, đặt `kaggle.internet: false`. Token kiểu mới `KGAT_` cũng dùng được: lưu bằng `zgpu auth --kaggle-json <file>` và đặt `kaggle.username` trong config.

## Nhiều GPU cùng lúc: `zgpu fan`

`zgpu fan` chạy một lệnh trên nhiều nơi cùng lúc: Colab, Kaggle, máy SSH của bạn, máy GPU thuê. Mỗi job biết phần việc nào là của mình, và `gather` gom mọi kết quả về một chỗ trên máy bạn.

```bash
zgpu fan up -t colab,kaggle,gpu0 --gpu T4 --max-hours 3   # bật mọi nơi (mỗi nơi giữ trần giờ riêng)
zgpu fan push                                             # gửi code tới tất cả
zgpu fan exec --detach --trials 60 "python tune.py"       # mỗi nơi một job, 60 trial chia 20/20/20
zgpu fan status                                           # mọi nơi và mọi phần trong một bảng
zgpu fan logs -f                                          # mọi log, mỗi dòng ghi tên nơi chạy ở đầu
zgpu fan gather                                           # kết quả + MỘT study Optuna đã gộp -> ./runs/<dự án>/fan/<run>/
zgpu fan down
```

Mỗi job nhận `ZGPU_SHARD_INDEX` (0..N-1), `ZGPU_SHARD_COUNT` (N), `ZGPU_WORKER`, `ZGPU_FLEET_RUN`, `ZGPU_TRIALS` (phần trial của nó trong `--trials`) và `ZGPU_SCRATCH_DIR` (ổ đĩa cục bộ nhanh). `--env KEY=VALUE` thêm biến của bạn.

- **Tìm siêu tham số:** mỗi nơi chạy một study Optuna riêng trong file SQLite riêng (trên ổ cục bộ, chép vào `$ZGPU_RUN_DIR` sau mỗi trial). zgpu không bao giờ cho hai máy cùng ghi một file SQLite, vì khoá của SQLite không hoạt động qua Google Drive hay giữa các máy. `zgpu fan gather` chép mọi study về và gộp các trial đã xong vào một file `merged/optuna.db`, mỗi trial ghi rõ nó đến từ nơi nào, rồi in trial tốt nhất (`optuna-dashboard sqlite:///.../merged/optuna.db` cho xem tất cả).
- **Inference hoặc job theo lô:** mỗi job xử lý khối dữ liệu của mình (`start, end = n*i//k, n*(i+1)//k`) và ghi ra cùng một tên file. `zgpu fan gather --concat predictions.csv` nối các file csv, tsv, jsonl, ndjson, txt và parquet theo thứ tự phần. Nếu một phần lỗi hoặc một nơi hết hạn mức, `zgpu fan retry RUN --shard 2 -t gpu0` chạy lại phần đó, ở nơi cũ hoặc nơi khác.
- `fan status --json` và `fan gather --json` cho agent thấy toàn cảnh trong một lệnh. `gather` thoát với mã 1 và chỉ ra phần còn thiếu khi kết quả chưa đủ.

### Profile tài khoản

Profile giúp tách riêng những tài khoản dùng cho mục đích khác nhau, ví dụ tài khoản Google của công ty có gói Colab do công ty trả tiền, dùng cho việc của công ty, bên cạnh tài khoản cá nhân của bạn. Lưu nó một lần thành profile rồi gọi bằng `colab@TÊN` hoặc `kaggle@TÊN`:

```bash
zgpu auth --profile work --colab                 # đăng nhập tài khoản Google thứ hai (qua gcloud), chỉ lưu trong profile đó
zgpu auth --profile team --kaggle-json ~/Downloads/team-kaggle.json
zgpu accounts                                    # liệt kê profile (không hiện bí mật)
zgpu fan up -t colab,colab@work,kaggle@team,gpu0
zgpu up -t colab@work                            # lệnh một nơi cũng nhận profile (hoặc --profile work)
```

Profile nằm trong `~/.zgpu/profiles/<tên>/` (quyền 0700; token 0600 hoặc trong keyring của hệ điều hành). Với Colab, tài khoản thứ hai đi qua chế độ `--auth adc` của Colab CLI, có file đăng nhập riêng và danh sách phiên riêng, nên không đụng tới đăng nhập mặc định của bạn; `--adc-file FILE` dùng một file đăng nhập Google sẵn có thay cho gcloud. Khi Colab xin quyền mount Drive, hãy mở link trong trình duyệt đang đăng nhập đúng tài khoản Google của profile đó.

**Profile không phải cách để có thêm GPU, dù miễn phí hay trả phí.** FAQ của Colab cấm dùng nhiều tài khoản để vượt giới hạn truy cập hoặc tài nguyên, trên mọi runtime kể cả gói trả phí, còn Kaggle chỉ cho mỗi người một tài khoản. Vi phạm có thể khiến mọi tài khoản liên quan bị khoá. Cũng đừng chạy tài khoản của người khác từ máy bạn: trong một nhóm, mỗi người chạy zgpu bằng tài khoản của mình, với phần việc của mình. zgpu từ chối một nơi chạy xuất hiện hai lần trong một lần chia việc, và từ chối lưu cùng một tài khoản Kaggle dưới hai profile. Muốn thêm sức tính, hãy mua thêm compute unit hoặc lên Pro+ trên chính tài khoản Colab của bạn, hoặc thêm máy bạn thuê hoặc sở hữu (`gpu1`, `user@host`).

## Các lệnh

| Lệnh | Việc |
|---|---|
| `zgpu up [-t] [--gpu T4\|L4\|A100\|cpu] [--max-hours N]` | Bật (hoặc dùng lại) runtime, mount Drive một lần (Kaggle: kiểm tra token, đặt GPU và giới hạn giờ) |
| `zgpu push [-t] [--delete]` | Chép dự án (file trong git và file chưa track, theo `.gitignore`; bỏ qua file trên 50 MB, `.env`, khoá và token) |
| `zgpu exec [-t] "<lệnh>" [--detach] [--push] [--cwd thư_mục_con] [--name nhãn] [--data owner/slug]` | Chạy trong thư mục code; chạy thường thì trả về mã thoát của job (`--data`: chỉ cho Kaggle) |
| `zgpu logs [-t] [JOB] [-f] [-n 100]` | Xem hoặc theo dõi log của job (cũng lưu ở `runs/<job>/job.log`) |
| `zgpu status [-t] [--json] [--offline]` | Runtime, số phút còn lại, các job, rồi tới lịch sử của luồng prompt |
| `zgpu kill [-t] [JOB]` | Dừng một job |
| `zgpu sync [-t]` | Máy SSH và Kaggle: chép `runs/` về `./runs/<dự án>/` |
| `zgpu down [-t]` | Tắt runtime (Colab) hoặc dừng job (SSH); lượt chạy Kaggle chỉ huỷ được trên kaggle.com |
| `zgpu auth` | Đăng nhập một lần (Colab CLI + quyền Drive). `--check`, `--logout`, `--kaggle-json`; `--profile TÊN --colab / --kaggle-json` cho tài khoản khác |
| `zgpu accounts [remove TÊN]` | Liệt kê hoặc xoá profile tài khoản (`colab@TÊN`, `kaggle@TÊN`) |
| `zgpu fan up\|push\|exec\|status\|logs\|kill\|retry\|gather\|down` | Nhiều nơi chạy cùng lúc (xem [ở trên](#nhiều-gpu-cùng-lúc-zgpu-fan)) |
| `zgpu data fetch --url ... --drive ...` | Tải dữ liệu thẳng vào Drive qua Colab: http(s), Google Drive, Hugging Face, Kaggle |
| `zgpu init` / `zgpu check` | Tạo thư mục làm việc (config, `AGENTS.md`, `.gitignore`) / kiểm cú pháp, config, đăng nhập và smoke test |
| `zgpu run`, `zgpu watch`, `zgpu profile`, `zgpu remote ...` | Luồng chạy bằng prompt (bên dưới) |
| `zgpu colab status \| run "<lệnh>" \| stop` | Giống `zgpu status`, `zgpu exec`, `zgpu down` |
| `zgpu update [--check] [--json] [--ref TAG] [--notify on\|off]` | Cập nhật zgpu theo đúng cách bạn đã cài (xem [Cập nhật zgpu](#cập-nhật-zgpu)) |

## Tuỳ chọn: luồng chạy bằng prompt

`zgpu run` đi từ một câu mô tả và một thư mục dữ liệu tới model đã tinh chỉnh mà bạn không phải viết code: đọc metadata và một mẫu nhỏ, lập kế hoạch bằng agy hoặc claude (hoặc heuristic), ghi `spec.md` và `config/experiment.yaml`, chạy `zgpu check` trên máy bạn, rồi tinh chỉnh bằng Optuna và đánh giá một lần trên tập test đã khoá. Nếu đang có runtime từ `zgpu up`, `zgpu run` dùng lại runtime đó và để nó tiếp tục chạy.

```mermaid
flowchart LR
  A["prompt + thư mục dữ liệu<br/>(hoặc --url)"] --> B["đọc metadata<br/>+ mẫu nhỏ"]
  B --> C["lập kế hoạch<br/>agy / claude / heuristic"]
  C --> D["spec.md<br/>config/experiment.yaml"]
  D --> E["zgpu check<br/>(CPU, máy bạn)"]
  subgraph REMOTE["Google Colab hoặc máy SSH"]
    F1["code + dữ liệu"] --> F2["Optuna tuning<br/>lưu state mỗi trial"]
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

### Ví dụ 1: dữ liệu bảng trên runtime CPU (vài phút, không cần lượt GPU)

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

### Ví dụ 2: YOLO phát hiện vật thể trên ảnh drone (VisDrone)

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
```

zgpu nhận ra định dạng VisDrone, ghi `data.format: visdrone`, chuyển sang định dạng YOLO trên Colab và dùng `test-dev` làm tập test. Mặc định: `yolo11n.pt`, 30 epoch mỗi trial, 3 trial, GPU T4, trần 6 giờ. Có thể ghi vào prompt các tuỳ chọn như "yolo11s", "50 epochs", "5 trials", "tối đa 4 giờ", "L4".

Kết quả trên Drive, ở `MyDrive/zgpu/visdrone/`:

| Đường dẫn | Nội dung |
|---|---|
| `best/model/best.pt`, `best/best_trial.json` | trọng số tốt nhất theo mAP50-95 trên val, và tham số của nó |
| `runs/<run_id>/metrics.json` | mAP50-95, mAP50, precision, recall trên test-dev (đo một lần) |
| `yolo_trials/`, `optuna/` | từng trial (weights mỗi epoch) và study, dùng để chạy tiếp |
| `spec.md`, `config/`, `logs/` | bản sao trạng thái của lần chạy |

### Ví dụ 3: luồng prompt trên máy GPU thuê

```bash
mkdir churn-ssh && cd churn-ssh && zgpu init
ssh -p 22022 -i ~/.ssh/id_ed25519 root@203.0.113.10 nvidia-smi    # đăng nhập bằng khoá được chưa?
zgpu run --host root@203.0.113.10:22022 --key ~/.ssh/id_ed25519 --max-hours 2 \
  --url https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv \
  --prompt "Dự đoán khách hàng rời mạng (Churn), tối ưu F1, 30 trials"
```

Study Optuna, model tốt nhất và metrics nằm ở `~/zgpu/state/<dự án>/` trên máy đó, và được chép về `runs/<dự án>/` trên máy bạn sau mỗi trial. Job chạy tách khỏi kết nối: rớt mạng thì zgpu tự nối lại, và `zgpu remote follow` để xem tiếp sau đó. Thuê máy mới thì chạy lại cùng lệnh: zgpu gửi study lên và tuning chạy tiếp. Muốn khỏi gõ lại, ghi `compute.backend: ssh` và mục `ssh:` vào `config/experiment.yaml`.

## Cấu hình chính

Tất cả nằm trong `config/experiment.yaml`, là file YAML phẳng để người hoặc agent đọc và sửa:

- **Lệnh cho agent:** `bridge.target` (nơi chạy mặc định), `bridge.max_hours` (trần giờ mặc định trên Colab), `targets:` (máy SSH đặt tên).
- **Kaggle:** `kaggle.gpu`, `kaggle.max_hours` (mỗi lượt, tối đa 12), `kaggle.internet`, `kaggle.datasets`, `kaggle.competitions`, `kaggle.models`, `kaggle.username`.
- **Colab:** `colab.gpu`, `colab.gpu_fallbacks` (ví dụ `[L4]`), `colab.alloc_retries`, `colab.session`.
- **Ngân sách của luồng prompt:** `tuning.n_trials`, `tuning.timeout_minutes`, `tuning.target_score` (dừng sớm khi đạt), `colab.max_runtime_hours`.
- **Nơi chạy của luồng prompt:** `compute.backend: colab` hoặc `ssh`, cùng mục `ssh:` (host, user, port, key_path, workdir, max_runtime_hours, sync_back, rclone_remote).
- **Agent lập kế hoạch:** `agent.default: agy`, `agent.fallback: claude`, `agent.timeout_seconds`.
- **LOCKED:** `split:` và `evaluation:`. Agent không được sửa, trừ khi bạn yêu cầu rõ.

## zgpu bảo đảm những gì

- **Thông tin đăng nhập** nằm trong `~/.zgpu/` (thư mục 0700, file 0600) hoặc keyring của hệ điều hành, không bao giờ trong repo, và không bao giờ bị in ra. `zgpu push` không gửi `.env`, khoá hay file token.
- **Runtime không bị bỏ quên:** mỗi runtime từ `zgpu up` có trần giờ, được áp bằng một tiến trình canh giờ trên máy bạn, một lần kiểm tra ở mỗi lệnh zgpu, và một bộ hẹn giờ trên VM. Luồng prompt luôn tắt runtime của chính nó trong khối `finally`.
- **SSH chỉ dùng khoá:** không nhận mật khẩu trong config, khoá phải nằm ngoài thư mục làm việc (thường là `~/.ssh`), và `runs/`, `*.pem`, `id_*` nằm trong `.gitignore`.
- **Luồng prompt không rò rỉ dữ liệu:** split cố định theo seed, tập test chỉ dùng trong `zgpu eval`, dấu vân tay split lệch thì từ chối đánh giá. Agent lập kế hoạch chỉ trả về JSON; zgpu bỏ mọi thay đổi ở mục LOCKED và ở `compute`/`ssh`. Quy tắc chung cho mọi agent ở [AGENTS.md](AGENTS.md).

## Lưu ý an toàn

Những điều sau zgpu để bạn tự quyết:

- **Runtime Colab đã mount thấy toàn bộ Google Drive của bạn,** nên code do agent viết có thể đọc hoặc xoá bất cứ file nào trong đó. Cách an toàn nhất là dùng một tài khoản Google riêng chỉ chứa dữ liệu huấn luyện.
- **Trên máy SSH, agent có toàn quyền của user SSH đó.** Hãy dùng một user riêng không có quyền sudo.
- **zgpu không dừng được một lượt chạy Kaggle.** Đã chạy thì lượt đó trừ vào giờ GPU hằng tuần của bạn cho tới khi xong hoặc bạn huỷ trên kaggle.com. Nên để `kaggle.max_hours` ngắn. Script Kaggle do zgpu tạo mặc định ở chế độ riêng tư (`kaggle.private`).
- **Code đánh giá do agent tự viết có thể rò rỉ dữ liệu** (ví dụ chấm trên dữ liệu đã dùng để huấn luyện). Với kết quả quan trọng, hãy chấm lại bằng `zgpu eval`, phần đánh giá đã khoá.

## Câu hỏi thường gặp

<details>
<summary><b>Google cứ hỏi quyền Drive nhiều lần</b></summary>

Mỗi runtime mới cần mount Drive riêng. Bật một runtime bằng `zgpu up` và giữ nó: `push`, `exec`, `zgpu run`, `zgpu profile` và `zgpu data fetch` đều dùng lại runtime đó, nên mỗi phiên bạn chỉ xác nhận một lần.
</details>

<details>
<summary><b>Colab báo "Allocation refused (precondition failed)"</b></summary>

Colab không cấp loại runtime đó cho bạn lúc này. Thường là hết lượt GPU miễn phí, hoặc còn runtime cũ chưa tắt.

1. Xem `zgpu status` (hoặc `colab sessions`) và tắt runtime thừa bằng `zgpu down` hoặc `colab stop -s <tên>`.
2. Chờ vài tiếng rồi chạy lại cùng lệnh.
3. Với dữ liệu bảng hoặc văn bản, dùng runtime CPU: `--gpu cpu`.
4. Có Colab Pro thì thử `--gpu L4`, hoặc đặt `colab.gpu_fallbacks: [L4]`.
5. Hoặc chạy trên GPU miễn phí của Kaggle: `-t kaggle` (xem [Kaggle](#kaggle--t-kaggle)).
6. Hoặc chạy trên máy của bạn: `-t gpu0`.
</details>

<details>
<summary><b><code>zgpu auth</code> không mở trình duyệt</b></summary>

Đúng là như vậy: Google Colab CLI in ra một link thay vì mở trình duyệt. Bạn mở link bằng trình duyệt bất kỳ (máy khác cũng được), cho phép truy cập, rồi chép mã hiện ra và dán vào terminal. Lần mount Drive đầu tiên trên một runtime có thể in thêm một link xác nhận, sau đó nhấn Enter.
</details>

<details>
<summary><b>Mất kết nối giữa chừng thì sao?</b></summary>

Job chạy nền trên runtime hoặc máy, nên vẫn chạy tiếp. Chạy `zgpu logs -f` để theo dõi lại. Với luồng prompt, chạy lại đúng lệnh cũ: study Optuna và model tốt nhất đã được lưu, trial đang dở được chạy lại với cùng tham số, và YOLO tiếp tục từ `last.pt`.
</details>

<details>
<summary><b>Dùng trên Windows được không?</b></summary>

Google Colab CLI chỉ chạy trên Linux và macOS, nên hãy dùng WSL với `install.sh`. `install.ps1` chỉ cài `zgpu` (dùng được cho `init`, `check`, `status` và máy SSH).
</details>

<details>
<summary><b>Muốn xem biểu đồ các trial của luồng prompt?</b></summary>

Tải file study từ Drive (`MyDrive/zgpu/<dự án>/optuna/<dự án>.db`), rồi:

```bash
pip install optuna-dashboard
optuna-dashboard sqlite:///path/to/<dự án>.db
```
</details>

## Cập nhật zgpu

```bash
zgpu update --check     # có bản mới không? (mã thoát 0 = đang mới nhất, 3 = có bản mới)
zgpu update             # cập nhật, rồi in bản cũ -> bản mới kèm commit
```

- **Cài bằng `install.sh`, `install.ps1`, `uv tool`, `pipx` hoặc `pip install git+...`:** cài lại đúng nhánh hoặc tag bạn đã cài (thường là `main`), bằng đúng công cụ đó và giữ các extras. `--ref <tag>` để chuyển sang nhánh hoặc tag khác.
- **Bản clone git với `pip install -e .`:** chạy `git pull --ff-only`, chỉ cài lại khi `pyproject.toml` đổi. Nếu bạn đã sửa file đang được git theo dõi (ví dụ `config/experiment.yaml`), zgpu không kéo gì về: commit các thay đổi đó, hoặc chạy `git stash && zgpu update && git stash pop`.
- Thông tin đăng nhập trong `~/.zgpu/`, config và kết quả chạy của bạn không bao giờ bị đụng tới. Runtime hay job đang chạy vẫn chạy tiếp.
- Mỗi ngày một lần, zgpu kiểm tra GitHub ở chế độ nền; khi có bản mới, các lệnh khác in thêm một dòng nhắc. Dòng này chỉ hiện trong terminal (không hiện trong output của agent hay CI), không làm chậm lệnh và vẫn chạy được khi không có mạng. Tắt bằng `zgpu update --notify off` hoặc `ZGPU_NO_UPDATE_CHECK=1`.
- Windows: Windows không cho thay `zgpu.exe` khi nó đang chạy, nên `zgpu update` in ra lệnh để bạn chạy sau khi zgpu thoát.

## Cài đặt khác

```bash
pip install "git+https://github.com/joshungpv/Zero-gpu-trainer"        # hoặc: uv tool install / pipx install
pip install google-colab-cli                                            # Colab CLI, Python >= 3.12
```

- Chọn nhánh hoặc tag: `curl ... | ZGPU_REF=<tag> bash`. Bỏ Colab CLI: `curl ... | bash -s -- --no-colab`. Cập nhật: chạy `zgpu update` (hoặc chạy lại lệnh cài).
- Windows: `irm https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.ps1 | iex`.
- Gỡ: chạy `zgpu auth --logout` để xoá thông tin đăng nhập, rồi `uv tool uninstall zero-gpu-trainer` hoặc `pipx uninstall zero-gpu-trainer`.

## Phát triển

```bash
git clone https://github.com/joshungpv/Zero-gpu-trainer && cd Zero-gpu-trainer
pip install -e ".[dev]"
pytest -q tests                    # hoặc: zgpu check
```

Smoke test chạy trên CPU với dữ liệu giả. Test bao gồm các lệnh cho agent với Colab CLI giả, Kaggle CLI giả và ssh giả, các lần `zgpu run` đầy đủ trên backend local và SSH, bộ chuyển định dạng phát hiện vật thể, cùng agent và Ultralytics giả lập.

## Giấy phép

- zero-gpu-trainer: [MIT](LICENSE).
- Template `detection` dùng [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), giấy phép **AGPL-3.0**. Hãy kiểm tra điều khoản (hoặc giấy phép thương mại của Ultralytics) trước khi đưa vào sản phẩm hay dịch vụ.
- Dữ liệu trong các ví dụ thuộc chủ sở hữu tương ứng (VisDrone, IBM Telco Customer Churn); kiểm tra giấy phép của từng bộ trước khi dùng.
- Logo trong `assets/logo/` là thiết kế riêng của dự án, phát hành cùng giấy phép MIT.
