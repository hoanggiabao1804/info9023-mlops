# Lab 6 — Pipeline huấn luyện bằng Docker local

Hướng dẫn này thay phần hạ tầng GCP trong [Lab 6](README.md) bằng Docker Compose, giữ bốn bước **ingestion → preprocessing → training → evaluation**, mô hình PyTorch và báo cáo MSE/R²/HTML.

**Phạm vi:** mã nguồn hoàn chỉnh nằm trong `assignment/`, gồm bốn bước, Dockerfile và script chạy. Phần bên dưới hướng dẫn Compose tuần tự. Với yêu cầu biên dịch KFP v2 và chạy bằng DockerRunner, xem [assignment/README.md](../../assignment/README.md) và `assignment/kfp_pipeline.py`. Cả hai quy trình đều chạy local, không dùng Vertex AI.

## Chạy nhanh với mã nguồn có sẵn

Từ thư mục gốc repository, nếu đã có `assignment/data/Housing.csv`:

```bash
bash assignment/run_pipeline.sh
```

Nếu chưa có dataset Kaggle, dùng dữ liệu có sẵn trong repo:

```bash
mkdir -p assignment/data
cp directed_work/08_streamlit/data/housing.csv assignment/data/california_housing.csv
CSV_FILE=california_housing.csv TARGET_COLUMN=median_house_value bash assignment/run_pipeline.sh
```

Script build image bằng lockfile có sẵn rồi chạy đủ bốn bước. Mở đường dẫn `html.html` được in cuối lần chạy bằng trình duyệt trên host. Không cần cài dependencies Python trên host hay tự viết component.

Các mục bên dưới giải thích thiết lập và mã nguồn; **không cần init project hoặc chép lại các file đã có**.

## 1. Hạ tầng thay thế

| Lab gốc | Phiên bản local |
|---|---|
| BigQuery chứa bảng housing | File CSV trên host, ingestion xuất Parquet |
| GCS lưu intermediate data/model/report | Bind mount `assignment/artifacts/` |
| Artifact Registry | Image trong Docker Engine của máy |
| Vertex AI Pipelines/KFP | Bốn container chạy tuần tự bằng script Bash |
| Vertex console, Metrics/HTML artifacts | Log từng bước, `metrics.json`, `html.html` |
| Cloud GPU | PyTorch CPU |

Bỏ qua tạo project/billing, bật API, IAM, service account, `gcloud`, `gsutil`, push image và submit `PipelineJob`. Local không có lineage, cache component, DAG UI hay scheduler của Vertex. Không cần cài Kubernetes hoặc các SDK GCP.

### Điều kiện

- Docker Engine/Desktop đang chạy, có `docker compose`.
- Chỉ cần `uv` trên host nếu tạo lại project hoặc cập nhật dependencies; chạy bản có sẵn bằng Docker không cần uv trên host.
- Dùng terminal Bash ở **thư mục gốc repository** cho các lệnh bên dưới, không chạy trong Jupyter.
- Cần mạng lần đầu để tải image và dependencies. Sau khi build và có dataset, các container chạy không cần mạng (`network_mode: none`).

```bash
docker version
docker compose version
# Chỉ cần nếu bạn muốn cập nhật dependencies:
uv --version
```

## 2. Project uv có sẵn

Project đã được tạo trong `assignment/`, với Python 3.12, `pyproject.toml` và `uv.lock`. **Không cần chạy `uv init` khi làm theo hướng dẫn này.** Nếu muốn tạo lại project trên một branch khác, dùng:

```bash
uv init --no-package --no-workspace --vcs none --python 3.12 assignment
mkdir -p assignment/src assignment/data assignment/artifacts
touch assignment/src/__init__.py
```

Project hiện tại đã đặt `requires-python = ">=3.12,<3.13"` và cấu hình PyTorch CPU trong `assignment/pyproject.toml`:

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]
```

Cách cấu hình index tham khảo [tài liệu uv về PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/). Nếu đã có các bảng cấu hình này, gộp nội dung, không khai báo trùng bảng TOML.

```bash
uv add --project assignment --no-sync pandas pyarrow scikit-learn matplotlib torch numpy
uv lock --project assignment --check
```

`uv add` tạo/cập nhật `uv.lock`. Commit cả `pyproject.toml` và `uv.lock`: lockfile giữ phiên bản cụ thể của cả dependencies trực tiếp và gián tiếp. Docker sẽ dùng `uv sync --locked`, không tự cập nhật phiên bản. Không cần `requirements.txt` cho quy trình này.

## 3. Chuẩn bị dataset trên host

### Cách A — Dataset đúng theo lab gốc

Tải [Housing Prices Dataset trên Kaggle](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset), giải nén và đặt file tại:

```text
assignment/data/Housing.csv
```

Cột mục tiêu là `price`. Chú ý chữ hoa/thường trong tên file trên Linux.

```bash
export CSV_FILE=Housing.csv
export TARGET_COLUMN=price
```

### Cách B — Dùng dataset có sẵn trong repo, không cần tài khoản Kaggle

```bash
cp directed_work/08_streamlit/data/housing.csv assignment/data/california_housing.csv
export CSV_FILE=california_housing.csv
export TARGET_COLUMN=median_house_value
```

Đây là **California housing**, khác dataset của lab 6, có schema và giá trị mục tiêu khác. Mô hình vẫn thực hiện hồi quy giá nhà nhưng không so sánh trực tiếp chỉ số với dataset Kaggle. Cần xử lý giá trị thiếu và ghi rõ dataset đã sử dụng trong báo cáo.

Chọn một cách và giữ các biến môi trường đó trong terminal chạy pipeline.

## 4. Mã nguồn bốn component

Các file dưới đây đã được triển khai trong `assignment/src/`. Code component là Python thông thường, bỏ decorator `@component`, `Input[...]`, `Output[...]` và các thao tác GCP của lab gốc. Mỗi file có `main()` và gọi từ `if __name__ == "__main__":`.

```text
assignment/
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── .dockerignore
├── run_pipeline.sh
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── training.py
│   └── evaluation.py
├── data/
│   └── Housing.csv                 # hoặc california_housing.csv
└── artifacts/                     # mỗi lần chạy có thư mục riêng
```

### 4.1. Quy ước đầu vào/đầu ra

Compose đã truyền biến môi trường và mount thư mục. Các component cần tuân theo giao diện sau:

| Component | Đọc | Ghi vào `ARTIFACT_DIR` |
|---|---|---|
| `src.data_ingestion` | `DATA_FILE`, `TARGET_COLUMN` | `raw.parquet` |
| `src.preprocessing` | `raw.parquet`, `TARGET_COLUMN`, `RANDOM_SEED` | `train.parquet`, `validation.parquet`, `preprocessor.pkl` |
| `src.training` | `train.parquet`, `validation.parquet`, các hyperparameter | `model.pt`, `training_metrics.json` |
| `src.evaluation` | `validation.parquet`, `model.pt` | `metrics.json`, `html.html` |

Đọc đường dẫn trong Python bằng `Path(os.environ["ARTIFACT_DIR"])`. Trong container, CSV nằm ở `/data/`, output ở `/artifacts/<RUN_ID>/`; không dùng đường dẫn tuyệt đối của máy host trong code.

### 4.2. Ingestion — mã nguồn có sẵn

Mã nguồn hiện có trong `assignment/src/data_ingestion.py`. Đoạn dưới minh họa cách đọc CSV, kiểm tra target và ghi Parquet:

```python
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    source = Path(os.environ["DATA_FILE"])
    target = os.environ["TARGET_COLUMN"]
    destination = Path(os.environ["ARTIFACT_DIR"])
    destination.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(source)
    if frame.empty or target not in frame.columns:
        raise ValueError(f"Dataset rỗng hoặc thiếu cột mục tiêu: {target}")
    frame[target] = pd.to_numeric(frame[target], errors="raise")
    if not np.isfinite(frame[target].to_numpy(dtype=float)).all():
        raise ValueError("Cột mục tiêu có giá trị thiếu hoặc vô hạn")
    frame.to_parquet(destination / "raw.parquet", index=False)
    print(f"Ingested {len(frame)} rows from {source}", flush=True)


if __name__ == "__main__":
    main()
```

Đây là đọc CSV rồi ghi Parquet bằng pandas; không còn yêu cầu export BigQuery trực tiếp sang GCS của bản cloud.

### 4.3. Preprocessing — đã triển khai

1. Đọc `raw.parquet`, tách target khỏi features.
2. Chia train/validation với `test_size=0.2`, seed lấy từ `RANDOM_SEED` (Compose đặt `42`). **Chia dữ liệu trước khi fit bộ tiền xử lý** để tránh rò rỉ dữ liệu validation.
3. Dùng `ColumnTransformer` với hai nhánh:
   - Numerical: `SimpleImputer(strategy="median")` → `StandardScaler`.
   - Categorical: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
4. Chỉ `fit_transform` train, gọi `transform` validation. Xuất features dạng `float32` với tên cột `feature_0`, `feature_1`, …; thêm cột `target` chứa giá gốc. Hai file Parquet phải có cùng thứ tự cột.
5. Lưu transformer đã fit bằng `pickle` vào `preprocessor.pkl` để có thể tái sử dụng cho inference; chỉ nạp lại artifact do chính bạn tạo.

### 4.4. Training — đã triển khai

- Viết MLP trong `src/model.py`, dùng chung ở cả train và evaluate: `Linear(input_size, hidden_size)` → `ReLU` → `Linear(hidden_size, 1)`.
- Đọc train/validation đã lưu, bỏ cột `target` khỏi input, tạo Dataset/DataLoader, dùng CPU và tensor `float32`.
- Đặt seed cho Python/NumPy/PyTorch. Không chia lại tập validation.
- Giá nhà có độ lớn cao: tính `target_mean` và `target_std` **chỉ trên train**, dùng std bằng 1 nếu std tính được bằng 0. Huấn luyện trên target chuẩn hóa `(y - mean) / std`.
- Đọc `EPOCHS=50`, `BATCH_SIZE=32`, `HIDDEN_SIZE=64`, `LEARNING_RATE=0.001` từ môi trường; dùng Adam và MSELoss. Log loss mỗi epoch.
- Tính MSE và R² trên validation sau khi đổi dự đoán về đơn vị gốc: `prediction * target_std + target_mean`. Lưu `training_metrics.json`.
- Lưu `model.pt` bằng `torch.save` với các khóa: `state_dict`, `input_size`, `hidden_size`, `target_mean`, `target_std`. Các metadata dùng kiểu Python `int`/`float` để nạp được với `weights_only=True`.

Mục tiêu là pipeline chạy đúng; không đảm bảo một ngưỡng R² cụ thể sau 50 epoch. Ghi rõ hyperparameter và dataset khi phân tích kết quả.

### 4.5. Evaluation — đã triển khai

1. Nạp checkpoint bằng `torch.load(..., map_location="cpu", weights_only=True)`; khởi tạo đúng lớp MLP trong `src/model.py` và load `state_dict`.
2. Gọi `model.eval()`, dự đoán trong `torch.no_grad()` trên `validation.parquet`, đưa prediction về đơn vị giá gốc.
3. Ghi `metrics.json` gồm `mse`, `r2`, `n_validation`; in các giá trị ra terminal. MSE có đơn vị giá bình phương, R² có thể âm.
4. Tạo `html.html` chứa tên dataset, cấu hình, chỉ số, biểu đồ actual/predicted và histogram residual. Nhúng ảnh PNG bằng base64 để báo cáo là một file có thể mở độc lập.
5. Đối chiếu MSE/R² ở train và evaluate: phải khớp trong sai số số học nếu cùng checkpoint và validation. Không chỉ in metric mà bỏ qua lỗi đọc artifact; để chương trình trả exit code khác 0 khi thất bại.

## 5. Đóng gói image

Dockerfile đã có trong `assignment/Dockerfile`:

```dockerfile
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv
FROM python:3.12.12-slim-bookworm

COPY --from=uv /uv /uvx /bin/
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/ ./src/
CMD ["python", "-m", "src.training"]
```

Image nền có tag phiên bản cụ thể, không dùng `latest`. `lab6-pipeline:local` trong Compose là tên image **do bạn build**, không phải image bên ngoài cần tải. Sau khi sửa code phải build lại vì source được copy vào image.

File `assignment/.dockerignore` đã loại dataset và artifacts khỏi build context:

```dockerignore
.venv/
__pycache__/
**/__pycache__/
*.pyc
.git/
data/
artifacts/
.env
```

Dataset và outputs chỉ được bind mount lúc chạy, không đưa vào image.

## 6. Build và chạy pipeline trên host

Script đã có trong `assignment/run_pipeline.sh`. Nó chạy từng bước theo đúng thứ tự, dừng ngay khi một bước lỗi và giữ log của bước đó:

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export LOCAL_UID="$(id -u)"
export LOCAL_GID="$(id -g)"
export RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
export CSV_FILE="${CSV_FILE:-Housing.csv}"
export TARGET_COLUMN="${TARGET_COLUMN:-price}"

test -f "assignment/data/$CSV_FILE"
mkdir -p "assignment/artifacts/$RUN_ID"
compose_file=directed_work/06_vertex/compose.local.yaml

docker compose -f "$compose_file" config --quiet
docker compose -f "$compose_file" build ingest

for stage in ingest preprocess train evaluate; do
    echo "=== $stage ($RUN_ID) ==="
    docker compose -f "$compose_file" run --rm --no-deps "$stage" \
        2>&1 | tee "assignment/artifacts/$RUN_ID/$stage.log"
done

echo "Report: assignment/artifacts/$RUN_ID/html.html"
cat "assignment/artifacts/$RUN_ID/metrics.json"
```

Với mã nguồn đã có sẵn, chạy từ terminal ở gốc repo:

```bash
# Dataset Kaggle:
CSV_FILE=Housing.csv TARGET_COLUMN=price bash assignment/run_pipeline.sh

# HOẶC dataset California có sẵn trong repo:
CSV_FILE=california_housing.csv TARGET_COLUMN=median_house_value bash assignment/run_pipeline.sh
```

Chỉ chạy một trong hai lệnh ứng với file đã chuẩn bị. Bốn service dùng chung một image; lệnh `build ingest` build image đó cho tất cả. Script dùng `pipefail` để `tee` không che mất lỗi container. Mỗi lần chạy tạo một thư mục mới, tránh nhầm artifact cũ với kết quả hiện tại.

Không dùng `docker compose up` cho cấu hình này: các service không khai báo phụ thuộc và sẽ chạy song song. Thứ tự được điều phối bởi script.

Trên Linux, UID/GID được truyền từ host để outputs thuộc user của bạn. Chạy Docker bằng user đã có quyền truy cập Docker Engine. Nếu công cụ chạy trong sandbox không truy cập được Docker socket, chạy các lệnh trong terminal host.

## 7. Kiểm tra kết quả và nộp bài

Thay `<RUN_ID>` bằng tên thư mục script vừa in ra:

```bash
ls -lh assignment/artifacts/<RUN_ID>/
cat assignment/artifacts/<RUN_ID>/metrics.json
```

Mở `assignment/artifacts/<RUN_ID>/html.html` bằng trình duyệt trên host; không cần Jupyter, HTTP server hoặc port mapping.

Checklist:

- Cả bốn container kết thúc với exit code 0.
- Có `raw.parquet`, train/validation Parquet, transformer, checkpoint, hai file metrics và HTML.
- MSE/R² trong evaluation khớp kết quả validation của training.
- HTML mở được độc lập, có hai biểu đồ và chỉ số.
- Log ghi được quá trình huấn luyện, không có NaN/Inf trong loss hay metrics.

Gợi ý bằng chứng nộp bản local: ảnh terminal chạy thành công bốn bước, ảnh metrics/báo cáo, `html.html`, code `src/`, Dockerfile, Compose, script và hai file dependency của uv. Ghi rõ dataset, seed và hyperparameter.

**Lab gốc yêu cầu ảnh Vertex console.** Kết quả local không tạo được ảnh đó; cần trao đổi với giảng viên về việc chấp nhận bằng chứng thay thế. Bản này thực hành luồng dữ liệu và container hóa, không thay thế phần đánh giá kỹ năng sử dụng Vertex.

## 8. Lỗi thường gặp và dọn dẹp

| Triệu chứng | Cách xử lý |
|---|---|
| Compose báo thiếu `RUN_ID` | Chạy qua `run_pipeline.sh`, hoặc export `RUN_ID` khi debug thủ công |
| Build không tìm thấy Dockerfile/lockfile | Kiểm tra đủ các file trong `assignment/` như mục 2 và 5 |
| `No module named src.training` | Kiểm tra đủ module mục 4 rồi build lại image |
| Thiếu CSV hoặc sai target | Kiểm tra tên file, chữ hoa/thường, `CSV_FILE` và `TARGET_COLUMN` |
| Không tìm thấy `train.parquet`/`model.pt` | Xem log bước trước trong cùng RUN_ID, kiểm tra đúng tên output |
| Permission denied khi ghi outputs | Kiểm tra quyền `assignment/artifacts/` và UID/GID, không chạy script bằng sudo |
| Loss NaN hoặc MSE quá lớn | Kiểm tra missing values, dtype và chuẩn hóa target chỉ trên train |

`run --rm` tự xóa container sau từng bước; outputs vẫn nằm trên host. Muốn xóa image sau khi hoàn tất:

```bash
docker image rm lab6-pipeline:local
```

Chỉ xóa thư mục artifacts của lần chạy không còn cần. `assignment/.gitignore` đã bỏ qua `data/`, `artifacts/` và `.venv/`; không commit dữ liệu lớn hay model sinh ra. Giữ code, Dockerfile, Compose, `pyproject.toml` và `uv.lock` trong Git.
