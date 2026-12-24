# Lab 5: triển khai Flask ML API trên Docker local

Hướng dẫn này thay các bước triển khai GCP của [README gốc](README.md) bằng
Docker trên máy cá nhân. Bạn vẫn thực hành đóng gói API, chạy Gunicorn, gọi
`/predict`, xem trạng thái và log, rồi dọn dẹp dịch vụ. Không cần tài khoản
GCP, `gcloud`, service account hay billing.

| Trong lab gốc | Thực hành local |
| --- | --- |
| Cloud Build | `docker compose build` |
| Artifact Registry | Image `lab5-ml-api:local` trong Docker image store |
| Cloud Run | Container `ml-api` do Docker Compose quản lý |
| Cloud Run URL | `http://127.0.0.1:9090` trên máy của bạn |
| Cloud Run logs và metrics | `docker compose logs`, `docker compose ps`, `docker stats` |

Docker local không tạo URL HTTPS công khai, IAM hay tự động scale về 0. Vì vậy
URL local **không đáp ứng** deliverable Cloud Run URL của Gradescope; nếu cần
nộp bài, hãy trao đổi với giảng viên về bằng chứng chạy local được chấp nhận.

## 1. Chuẩn bị mã nguồn từ lab 4

Yêu cầu: Docker Engine và Docker Compose đang chạy, `uv` đã cài, và branch
`feature/lab4` có thư mục `assignment/` đã commit. Trong repo này, branch
`feature/lab5` ban đầu chưa có `assignment/`.

Từ thư mục gốc repo, nếu `assignment/` chưa tồn tại, sao chép bản đã commit
ở lab 4 sang working tree của branch hiện tại:

```bash
git switch feature/lab5
git restore --source feature/lab4 --worktree -- assignment/
```

Lệnh trên không chuyển sang branch lab 4. Nếu bạn đã sửa `assignment/` trên
lab 5, bỏ qua bước `git restore` để tránh ghi đè các thay đổi đó.

Thêm Gunicorn bằng uv và cập nhật file dependency dùng khi nộp bài:

```bash
cd assignment
uv add gunicorn==23.0.0
uv export --locked --no-dev --no-hashes --no-emit-project \
  --output-file requirements.txt
cd ..
```

Trong `assignment/Dockerfile`, giữ bước `uv sync --locked --no-dev
--no-install-project` và thay dòng `CMD` cuối bằng:

```dockerfile
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "8", "app:app"]
```

`app:app` trỏ tới biến Flask `app` trong `assignment/app.py`. Dùng một worker
vì lịch sử dự đoán của lab 4 lưu trong bộ nhớ; nhiều worker sẽ có các lịch sử
riêng. Khi container khởi động lại, lịch sử này cũng mất.

## 2. Build và chạy dịch vụ

Từ thư mục gốc repo:

```bash
docker compose -f directed_work/05_gcp/compose.local.yaml build
docker compose -f directed_work/05_gcp/compose.local.yaml up -d
docker compose -f directed_work/05_gcp/compose.local.yaml ps
```

Compose build từ `assignment/Dockerfile`, dùng `pyproject.toml` và `uv.lock`
để cài đúng phiên bản dependency. Cổng 9090 chỉ được mở trên localhost. Trong
kết quả `ps`, chờ dịch vụ chuyển sang trạng thái `healthy`.

## 3. Kiểm tra 4 route của API

Chạy trên **host** ở một terminal khác, không chạy bên trong container:

```bash
curl -i http://127.0.0.1:9090/

curl -i -X POST http://127.0.0.1:9090/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'

curl -i http://127.0.0.1:9090/past_predictions

curl -i -X PUT http://127.0.0.1:9090/past_predictions/1 \
  -H 'Content-Type: application/json' \
  -d '{"features": [6.7, 3.0, 5.2, 2.3]}'
```

POST phải trả HTTP 201 cùng `id` và dự đoán `setosa`. Lệnh PUT mẫu dùng ID `1`
vì đó là ID đầu tiên khi container vừa khởi động; nếu bạn đã gọi POST trước đó,
hãy thay `1` bằng ID trong response mới nhất. PUT phải trả HTTP 200 và dự đoán
`virginica`. GET `/past_predictions` sẽ cho thấy bản ghi vừa được cập nhật.

## 4. Xem log, kiểm tra lỗi và dọn dẹp

```bash
docker compose -f directed_work/05_gcp/compose.local.yaml logs --tail=50 ml-api
docker compose -f directed_work/05_gcp/compose.local.yaml ps
```

- Nếu build báo thiếu `assignment/`, làm bước 1 trước.
- Nếu container báo `gunicorn: not found`, chạy lại `uv add gunicorn==23.0.0`
  trong `assignment/`, rồi build lại.
- Nếu cổng 9090 đã được dùng, đổi phần `9090` trong `compose.local.yaml` sang
  một cổng host còn trống và dùng cổng đó trong các lệnh `curl`.
- Nếu POST trả HTTP 400, kiểm tra JSON có đúng bốn số trong `features`.

Sau khi hoàn tất:

```bash
docker compose -f directed_work/05_gcp/compose.local.yaml down
```

`down` dừng và xóa container, còn image local để lần sau chạy lại nhanh hơn.
