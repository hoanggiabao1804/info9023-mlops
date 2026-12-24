# Lab 6 — KFP v2 và Docker local

Mã nguồn hoàn chỉnh cho ingestion → preprocessing → training → evaluation bằng PyTorch CPU. `kfp_pipeline.py` định nghĩa bốn container component và biên dịch KFP v2 spec. DockerRunner chạy từng component trong image `lab6-pipeline:local`; `src/kfp_bridge.py` ánh xạ đầu vào/đầu ra KFP với mã xử lý hiện có.

## Chạy bằng KFP v2 DockerRunner

Từ thư mục gốc repo, đặt dataset Kaggle ở `assignment/data/Housing.csv`, rồi chạy:

```bash
docker build -t lab6-pipeline:local assignment
uv run --project assignment --only-group dev python assignment/kfp_pipeline.py
```

Lệnh trên biên dịch `assignment/houseprice_pipeline.json` và tạo artifact trong `assignment/kfp_runs/`. `uv.lock` khóa cả dependency chạy component và nhóm dev chứa KFP SDK cùng Docker Python client; image chỉ cài dependency chạy component. Dataset được sao chép vào `kfp_runs/input/` để DockerRunner mount vào từng container. Có thể chỉ biên dịch bằng `--compile-only`.

`assignment/kfp_runs/` và `.venv/` là output local, không nộp nguyên thư mục vì chứa checkpoint model. Pipeline dùng đường dẫn local; không cần BigQuery, GCS hay Vertex AI.

## Cách chạy Compose tuần tự (tham khảo)

Với dataset Kaggle đã đặt ở `assignment/data/Housing.csv`:

```bash
bash assignment/run_pipeline.sh
```

Hoặc dùng dataset California có sẵn trong repo:

```bash
mkdir -p assignment/data
cp directed_work/08_streamlit/data/housing.csv assignment/data/california_housing.csv
CSV_FILE=california_housing.csv TARGET_COLUMN=median_house_value bash assignment/run_pipeline.sh
```

Cần Docker Engine và Docker Compose; lần build đầu cần mạng. Không cần uv/Python trên host để chạy bản đã có lockfile. Script tự build, chạy bốn bước tuần tự và dừng nếu bước nào lỗi.

Kết quả nằm trong `assignment/artifacts/<RUN_ID>/`: log, Parquet, transformer, model, metrics, predictions và báo cáo `html.html`. Mở HTML bằng trình duyệt. Dataset và artifacts được bỏ qua khi commit.

Chi tiết: [hướng dẫn Docker local](../directed_work/06_vertex/README_DOCKER.md).
