# Lab 6 — Docker local pipeline

Mã nguồn hoàn chỉnh cho ingestion → preprocessing → training → evaluation bằng PyTorch CPU.

## Chạy từ thư mục gốc repository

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
