# Lab 2 local: lưu trữ dữ liệu bằng Docker

Hướng dẫn này thay phần thực hành dịch vụ trong [Lab 2 gốc](README.md) khi bạn chưa có tài khoản GCP. Ba dịch vụ chạy trên máy bằng emulator: [fake-gcs-server](https://github.com/fsouza/fake-gcs-server) cho GCS, [bigquery-emulator](https://github.com/goccy/bigquery-emulator) cho BigQuery và [Firestore Emulator](https://docs.cloud.google.com/firestore/native/docs/emulator) của Google. Mã Python vẫn dùng các thư viện `google-cloud-*`.

Đây là môi trường **luyện tập local**. Nó không tạo tài nguyên GCP thật và không thay thế yêu cầu dùng cloud của đồ án hoặc mặc nhiên đáp ứng yêu cầu nộp Lab 2. Nếu định nộp notebook chạy trên emulator, hãy hỏi giảng viên trước. Không dùng emulator để kiểm chứng IAM, billing, phân quyền, hạn mức hoặc hành vi production.

## 0. Đối chiếu với Lab 2 gốc

| Phần trong README gốc | Làm tại local |
| --- | --- |
| Part 1: Project, billing, IAM, `gcloud init`, đăng nhập ADC | Bỏ qua; dùng project ID giả `lab2-local` |
| 2.2 GCS | Tạo bucket, upload, liệt kê, download bằng fake-gcs-server |
| 2.3 BigQuery | Tạo dataset, nạp bảng, chạy SQL bằng bigquery-emulator |
| 2.4 Firestore | Tạo collection qua document đầu tiên; thêm, đọc, sửa, xóa, truy vấn document |
| 3. Your turn | Làm cùng các thao tác trên notebook local; xem lưu ý về bài nộp ở cuối |

## 1. Chuẩn bị

Chạy lệnh từ **thư mục gốc của repository**. Cần có Docker Engine, Docker Compose và Python. Lần đầu chạy cần mạng để tải container image và gói Python; sau khi đã tải đủ, các thao tác trong hướng dẫn chạy local. File Compose cố định image ở các phiên bản: fake-gcs-server `1.56.1`, bigquery-emulator `0.8.1` và Google Cloud CLI emulators `596.0.1`.

```bash
docker compose -f directed_work/02_cloud_data/compose.local.yaml pull
docker compose -f directed_work/02_cloud_data/compose.local.yaml up -d
docker compose -f directed_work/02_cloud_data/compose.local.yaml ps
```

Ba endpoint trên máy host là `127.0.0.1:4443` (GCS), `127.0.0.1:9050` (BigQuery REST) và `127.0.0.1:8080` (Firestore). Đợi cả ba container khởi động; nếu có lỗi, xem `docker compose -f directed_work/02_cloud_data/compose.local.yaml logs <service>` với `<service>` là `gcs`, `bigquery` hoặc `firestore`.

Cài các phiên bản đã cố định trong [`requirements.txt`](../../requirements.txt) vào môi trường Python dùng để chạy notebook. Ví dụ với `.venv` ở gốc repo (nếu chưa có, chạy `python3 -m venv .venv` trước):

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

`jupyter lab` mở giao diện notebook; có thể dùng giao diện notebook trong IDE thay thế. Chọn đúng kernel của môi trường vừa cài. Nếu chạy notebook từ thư mục khác, sửa các đường dẫn `data/...` ở phần dưới tương ứng.

## 2. Kết nối local

Chạy ô này **trước mọi ô tạo client** trong notebook. Hai biến môi trường phải được đặt trước khi tạo GCS và Firestore client. `STORAGE_EMULATOR_HOST` có tiền tố `http://`; `FIRESTORE_EMULATOR_HOST` chỉ gồm host và port. Project ID ở đây là nhãn local, không phải một project trên GCP.

```python
import os

PROJECT_ID = "lab2-local"
os.environ["STORAGE_EMULATOR_HOST"] = "http://127.0.0.1:4443"
os.environ["FIRESTORE_EMULATOR_HOST"] = "127.0.0.1:8080"
```

Notebook chạy **trên máy host** dùng `127.0.0.1`; nếu sau này chạy notebook trong container, dùng tên service trong Compose (`gcs`, `bigquery`, `firestore`) và cổng nội bộ tương ứng.

## 2.2. GCS: bucket và file

Tạo một CSV nhỏ, bucket, upload, liệt kê và download. `AnonymousCredentials` chỉ dùng để gọi emulator. Fake GCS nhận bucket name local; không có quy tắc tên duy nhất trên toàn GCP.

```python
from pathlib import Path

from google.auth.credentials import AnonymousCredentials
from google.cloud import storage

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
source = data_dir / "students.csv"
source.write_text("name,age,score\nAlice,25,95\nBob,30,87\nCharlie,35,92\n", encoding="utf-8")

storage_client = storage.Client(
    project=PROJECT_ID,
    credentials=AnonymousCredentials(),
)
bucket_name = "lab2-students"
bucket = storage_client.bucket(bucket_name)
if not bucket.exists():
    bucket = storage_client.create_bucket(bucket_name)
blob = bucket.blob("datasets/students.csv")
blob.upload_from_filename(source)

print([item.name for item in storage_client.list_blobs(bucket_name)])
downloaded = data_dir / "students_downloaded.csv"
blob.download_to_filename(downloaded)
assert downloaded.read_bytes() == source.read_bytes()
print(f"Đã tải về: {downloaded}")
```

Có thể chạy lại ô này: bucket đã tồn tại sẽ được dùng lại, còn object được upload lại. Thư mục `data/` được `.gitignore` của repository bỏ qua.

## 2.3. BigQuery: dataset, bảng và SQL

BigQuery emulator không tự nhận `FIRESTORE_EMULATOR_HOST` hay `STORAGE_EMULATOR_HOST` của Python. Ta phải trỏ Python client đến REST endpoint local và dùng thông tin xác thực giả. Ví dụ này đọc CSV đã tạo ở mục GCS bằng pandas, tạo bảng có schema rồi nạp các hàng. Với image `0.8.1` và Python SDK hiện tại, `load_table_from_dataframe` của README gốc trả lỗi job; dùng `insert_rows_json` để hoàn thành cùng bài tập nạp dữ liệu.

```python
import pandas as pd
from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import NotFound
from google.auth.credentials import AnonymousCredentials
from google.cloud import bigquery

bq_client = bigquery.Client(
    project=PROJECT_ID,
    credentials=AnonymousCredentials(),
    client_options=ClientOptions(api_endpoint="http://127.0.0.1:9050"),
)

dataset_id = f"{PROJECT_ID}.mlops_lab"
try:
    bq_client.get_dataset(dataset_id)
except NotFound:
    bq_client.create_dataset(bigquery.Dataset(dataset_id))

df = pd.read_csv("data/students.csv")
table_id = f"{dataset_id}.students"
schema = [
    bigquery.SchemaField("name", "STRING"),
    bigquery.SchemaField("age", "INTEGER"),
    bigquery.SchemaField("score", "INTEGER"),
]
bq_client.delete_table(table_id, not_found_ok=True)
bq_client.create_table(bigquery.Table(table_id, schema=schema))
errors = bq_client.insert_rows_json(table_id, df.to_dict(orient="records"))
assert not errors, errors
print(f"Đã nạp {len(df)} hàng vào {table_id}")

query = f"""
SELECT name, age, score
FROM `{table_id}`
WHERE score > 90
ORDER BY score DESC
"""
result = bq_client.query(query).to_dataframe(create_bqstorage_client=False)
print(result)
```

Hãy thử thêm truy vấn `COUNT(*)`, `AVG(score)` và bộ lọc khác. `create_bqstorage_client=False` giữ việc đọc kết quả trên REST endpoint local thay vì cố kết nối BigQuery Storage API. BigQuery emulator vẫn đang phát triển; một số SQL và API của BigQuery thật có thể không được hỗ trợ.

## 2.4. Firestore: collection và CRUD

Firestore tạo collection khi document đầu tiên được ghi. Client trong ví dụ dùng database tên `mlops-db` như README gốc; emulator tạo database này khi SDK tham chiếu tới nó. Không cần chạy `gcloud firestore databases create`.

```python
from google.cloud import firestore
from google.cloud.firestore_v1.base_query import FieldFilter

db = firestore.Client(project=PROJECT_ID, database="mlops-db")
users = db.collection("users")

for user_id, name, score in [
    ("user_001", "Alice", 95),
    ("user_002", "Bob", 87),
    ("user_003", "Charlie", 92),
]:
    users.document(user_id).set({"name": name, "score": score})

print("Đọc:", users.document("user_001").get().to_dict())
users.document("user_002").update({"score": 98})
print("Sau khi sửa:", users.document("user_002").get().to_dict())

high_scorers = users.where(filter=FieldFilter("score", ">", 90)).stream()
print("Điểm > 90:", [(doc.id, doc.to_dict()) for doc in high_scorers])

users.document("user_003").delete()
assert not users.document("user_003").get().exists
print("Đã xóa user_003")
```

## 3. Tự kiểm tra và giới hạn

Notebook nên cho thấy kết quả upload/download GCS, bảng và kết quả SQL BigQuery, cùng các bước CRUD Firestore. Không xóa output trước khi chia sẻ notebook. Khi dùng emulator, các kết quả chỉ chứng minh thao tác local; phần project, billing, IAM và xác thực GCP thật đã được bỏ qua. **README gốc yêu cầu dùng GCP cho bài Lab 2 và cloud cho đồ án**: hãy hỏi giảng viên về cách nộp nếu không thể tạo tài khoản.

Firestore lưu dữ liệu trong bộ nhớ và mất dữ liệu khi container dừng. Compose này cũng dùng dữ liệu tạm cho GCS và BigQuery; hãy chạy lại notebook sau khi khởi động lại stack. Emulator không mô phỏng đầy đủ phân quyền, giới hạn và mọi tính năng của dịch vụ thật.

## 4. Dừng môi trường

```bash
docker compose -f directed_work/02_cloud_data/compose.local.yaml down
```

Nguồn tham khảo: [fake-gcs-server](https://github.com/fsouza/fake-gcs-server), [bigquery-emulator và ví dụ Python client](https://github.com/goccy/bigquery-emulator), [Google Cloud CLI image `:emulators`](https://github.com/GoogleCloudPlatform/cloud-sdk-docker), [Firestore Emulator](https://docs.cloud.google.com/firestore/native/docs/emulator), [Firestore named databases](https://firebase.google.com/docs/emulator-suite/connect_firestore).
