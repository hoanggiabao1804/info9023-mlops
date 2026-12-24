# Lab 7 — Serving LLM bằng vLLM và Docker local

Bản này cung cấp **đầy đủ mã nguồn** trong `assignment/`. Bạn chạy lệnh trong terminal ở thư mục gốc repository, rồi kiểm tra API và các report JSON. Không cần GCP, Jupyter hay tài khoản OpenAI.

Lab này phục vụ model đã huấn luyện sẵn; dữ liệu cần tải là weights và tokenizer.

## 1. Phạm vi và cấu hình

| Lab cloud | Bản local |
|---|---|
| GPU VM + SSH tunnel | Container vLLM + gateway HTTP tại `127.0.0.1:8000` |
| Qwen3.5-9B trên GPU L4 | Qwen2.5-0.5B-Instruct cho máy cá nhân |
| Cloud Run Job tải weights | Container `tools download` |
| GCS bucket + GCS FUSE | `assignment/models/qwen` bind mount read-only vào server |
| Cloud Run deployment | Khởi động lại container từ weights đã tải |
| API chat | `/health`, `/v1/models`, `/v1/chat/completions`, streaming |
| Cloud monitoring | Docker logs và report kiểm tra/benchmark trong `assignment/artifacts/` |

Model nhỏ giữ bài thực hành triển khai và gọi API trong giới hạn phần cứng. Chất lượng câu trả lời và thông lượng không đại diện cho Qwen3.5-9B. CPU không đánh giá được hiệu năng GPU của bài gốc. GCP IAM, billing, managed HTTPS, tự mở rộng và scale-to-zero được bỏ qua; thao tác `stop`/khởi động lại ở đây là thủ công.

Cấu hình mặc định dùng **vLLM CPU trên Linux x86_64 có AVX2**, dtype float32, context tối đa 1024 token, tối đa hai sequence đồng thời. Cần Docker Engine + Compose hỗ trợ `up --wait` (và `gpus` nếu chọn GPU). Nên có ít nhất 8 GB RAM khả dụng và khoảng 10 GB đĩa trống cho bản CPU; dung lượng thực tế phụ thuộc cache/image sẵn có. Bản GPU cần thêm dung lượng đáng kể cho image CUDA, nên chuẩn bị ít nhất 25 GB đĩa trống.

Trên máy được kiểm tra khi chuẩn bị lab: CPU i5-12450H có AVX2, RAM 24 GB, RTX 4050 6 GB. Driver GPU hoạt động trên host nhưng Docker chưa có NVIDIA Container Toolkit, vì vậy **chạy CPU trước**. Docker không cung cấp thêm VRAM vật lý.

Các phiên bản được cố định:

| Thành phần | Phiên bản |
|---|---|
| vLLM CPU | `vllm/vllm-openai-cpu:v0.35.0-x86_64` |
| vLLM GPU (tùy chọn) | `vllm/vllm-openai:v0.35.0` |
| Python cho client/downloader | `python:3.12.12-slim-bookworm` |
| uv trong Dockerfile | `ghcr.io/astral-sh/uv:0.14.0` |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Dependencies client | Các phiên bản chính xác trong `assignment/uv.lock` |

Tag phiên bản thay cho `latest`/`nightly`; model cũng dùng commit revision cụ thể. vLLM được phân phối sẵn trong image của server. Project uv quản lý dependencies của client/downloader (`httpx`, `huggingface-hub`).

## 2. Chuẩn bị và cấu trúc mã nguồn

Kiểm tra trên **terminal host**:

```bash
# Tại thư mục gốc repo
docker version
docker compose version
lscpu
df -h .
```

Không cần `uv init`, copy code hoặc cài Python packages trên host. Project đã được init bằng uv, Docker sẽ cài đúng lockfile.

```text
assignment/
├── .python-version
├── .gitignore
├── .dockerignore
├── pyproject.toml
├── uv.lock
├── Dockerfile                 # Image client + downloader + gateway
├── README.md
├── run_lab.sh                 # Điều phối build/start/verify/stop
├── src/
│   ├── __init__.py
│   ├── client.py              # Download, chat, streaming, verify, benchmark
│   └── gateway.py             # Chuyển tiếp HTTP/SSE từ host vào server
├── models/qwen/               # Weights local, không commit
└── artifacts/                 # Reports/logs, không commit

directed_work/07_vllm/
├── compose.local.yaml         # CPU + tools
├── compose.gpu.yaml           # Override tùy chọn cho GPU
├── compose.offline.yaml       # Chặn mạng ra ngoài khi dùng weights local
└── README_DOCKER.md
```

Lần đầu cần mạng để tải image, dependencies và model khoảng 1 GB. Model công khai, không cần Hugging Face token. API key `lab7-local-key` là khóa lab do server local kiểm tra, không phải khóa của dịch vụ cloud; cổng chỉ bind vào loopback của host.

Image CPU có khoảng 1,83 GB dữ liệu nén cần tải. Lần chạy đầu có thể mất vài chục phút nếu kết nối chậm; các lần sau tận dụng image và weights đã lưu. Trong lúc chờ, dùng lệnh `logs` để phân biệt quá trình tải model với lỗi khởi động.

## 3. Phần 1 — Khởi động vLLM, tải model vào cache

```bash
bash assignment/run_lab.sh start
```

Script tự thực hiện:

1. Dừng stack `lab7-local` cũ để đổi chế độ mạng nếu cần, giữ volume cache.
2. Build image `lab7-tools:local` từ Dockerfile và `uv.lock`.
3. Khởi động server CPU từ image vLLM đã cố định phiên bản.
4. Tải model vào named volume `lab7-local_hf-cache` ở lần đầu.
5. Chờ `/health` thành công, tối đa 60 phút ở lần đầu có tải weights, rồi tự chạy `verify`. Có thể đặt `STARTUP_TIMEOUT` (giây) khi cần thay đổi giới hạn chờ.

Thành công khi log có `Server ready`, report có `"status": "passed"`, và script in `API: http://127.0.0.1:8000/v1`.

Nếu cổng 8000 đang được sử dụng:

```bash
LAB7_PORT=8007 bash assignment/run_lab.sh start
```

Các lệnh client trong container vẫn dùng `http://gateway:8000/v1`; khi gọi từ host, thay port bằng 8007.

Kiểm tra trạng thái và log trong terminal khác:

```bash
bash assignment/run_lab.sh status
bash assignment/run_lab.sh logs
```

`Ctrl+C` khi đang xem log chỉ thoát màn hình log. Dừng server bằng lệnh `stop` ở mục 8.

## 4. Gọi API và kiểm tra kết quả

### 4.1. Curl từ host

```bash
curl --fail-with-body http://127.0.0.1:8000/health

curl --fail-with-body http://127.0.0.1:8000/v1/models \
  -H 'Authorization: Bearer lab7-local-key'

curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer lab7-local-key' \
  -H 'Content-Type: application/json' \
  -d '{"model":"lab7-qwen","messages":[{"role":"user","content":"What is MLOps? Answer in two short sentences."}],"max_tokens":128,"temperature":0}'
```

`/health` có thể trả body rỗng với HTTP 200; `/v1/models` phải chứa ID `lab7-qwen`. Câu trả lời nằm ở `choices[0].message.content`, số token ở `usage`. Tên API luôn là `lab7-qwen` nhờ `--served-model-name`, kể cả khi server đọc model từ `/models/qwen`.

### 4.2. Client có sẵn trong container

```bash
bash assignment/run_lab.sh chat "Explain MLOps in two short sentences."
bash assignment/run_lab.sh chat --stream "Name two benefits of Docker."
bash assignment/run_lab.sh verify
```

`verify` kiểm tra health, danh sách model, chat có nội dung, streaming có nội dung và kết thúc bằng `[DONE]`, HTTP 404 cho model không tồn tại, HTTP 401 cho API key sai. Bất kỳ kiểm tra nào lỗi sẽ trả exit code khác 0. Mỗi lần thành công ghi file `assignment/artifacts/verification-<timestamp>.json`.

Model nhỏ có thể trả lời chưa chính xác; `verify` kiểm tra hoạt động của serving/API, không chấm độ đúng kiến thức. Không yêu cầu câu trả lời trùng từng chữ. Prompt và output phải nằm trong context 1024 token; nếu `finish_reason` là `length`, câu trả lời đã chạm giới hạn output.

### 4.3. Benchmark request đồng thời

```bash
bash assignment/run_lab.sh benchmark --requests 4 --concurrency 1
bash assignment/run_lab.sh benchmark --requests 4 --concurrency 2
```

Mỗi lần chạy ghi `benchmark-<timestamp>.json`, gồm số request thành công, thời gian toàn lượt, requests/s, completion tokens/s và latency p50/p95. Latency tính từ lúc mỗi request được gửi sau semaphore; không gồm thời gian chờ ở hàng đợi client. Throughput tính trên toàn lượt, có overhead HTTP, không phải tốc độ kernel thuần.

Đây là phép đo nhỏ để quan sát tải đồng thời, không đủ để kết luận chênh lệch hiệu năng production. Chỉ so sánh khi cùng model, cấu hình, phần cứng và server đã warm up; CPU không nhất thiết nhanh hơn khi tăng concurrency.

## 5. Phần 2 — Weights local thay GCS, phục vụ khi không có mạng ra ngoài

```bash
bash assignment/run_lab.sh mounted
```

Script tự tải đúng revision vào `assignment/models/qwen`, ghi `lab7-model.json`, rồi khởi động lại server với model path `/models/qwen`. Container server chỉ được đọc thư mục đó. Việc tải có thể tạo thêm một bản weights ngoài named volume của phần 1; giữ đủ dung lượng đĩa.

Sau khi tải xong, Compose đặt network `lab7-local_default` thành `internal: true` và bật `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. Server và client nằm trên mạng này; server không có default route ra Internet. Gateway HTTP nối mạng internal với network `edge` để publish cổng ra host, và chỉ chuyển tiếp request API tới vLLM. Gateway không phải proxy ra Internet. Cách bố trí này giữ API localhost hoạt động cả khi vLLM bị cách ly mạng ngoài. Script chờ healthy rồi tự chạy lại `verify`. Đây là cách kiểm tra model đã có đủ files để phục vụ từ local.

Kiểm chứng mount, network và manifest:

```bash
cat assignment/models/qwen/lab7-model.json

docker network inspect lab7-local_default --format '{{.Internal}}'
# Kết quả: true

docker compose -f directed_work/07_vllm/compose.local.yaml exec vllm \
  python3 -c 'import os; print(os.environ["HF_HUB_OFFLINE"]); print(os.path.isfile("/models/qwen/config.json"))'
# Kết quả: 1 và True

bash assignment/run_lab.sh chat "What is a container?"
```

API từ host vẫn ở `http://127.0.0.1:8000/v1`. Để khởi động lại **hoàn toàn offline** sau khi đã chạy phần 2 thành công, dùng các lệnh sau (không gọi downloader/build):

```bash
docker compose -f directed_work/07_vllm/compose.local.yaml down
MODEL_PATH=/models/qwen docker compose \
  -f directed_work/07_vllm/compose.local.yaml \
  -f directed_work/07_vllm/compose.offline.yaml \
  up -d --pull never --wait --wait-timeout 900 vllm gateway
bash assignment/run_lab.sh verify
```

Chạy `start` sẽ quay về chế độ phần 1. Chạy `mounted` sẽ kiểm tra lại download qua mạng trước khi đưa server vào chế độ offline. Lưu ý các lệnh trên là thao tác khởi động thủ công, không mô phỏng autoscaling của Cloud Run.

## 6. GPU tùy chọn

Chỉ dùng phần này khi muốn thực hành GPU thực sự. Cần GPU NVIDIA được hỗ trợ, driver hoạt động **và** Docker được cấu hình NVIDIA Container Toolkit. Driver chạy được `nvidia-smi` trên host chưa đủ để container dùng GPU.

Cài và cấu hình toolkit theo [hướng dẫn NVIDIA](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Sau đó kiểm tra và chạy:

```bash
nvidia-smi
docker info --format '{{json .Runtimes}}'
# Sau khi cấu hình toolkit, danh sách runtime thường có nvidia.

BACKEND=gpu bash assignment/run_lab.sh start
# Hoặc dùng weights local:
BACKEND=gpu bash assignment/run_lab.sh mounted
```

GPU override vẫn dùng Qwen2.5-0.5B, dtype half, `--gpu-memory-utilization 0.65`, context 1024 và eager mode để giảm yêu cầu bộ nhớ. Với GPU 6 GB, đóng ứng dụng đang chiếm VRAM nếu gặp OOM. Image GPU lớn hơn bản CPU; không tải nếu chưa đủ đĩa.

Đây là cấu hình tùy chọn; xem mục kiểm chứng cuối hướng dẫn để biết nhánh nào đã được chạy thực tế. Nếu máy không có GPU phù hợp, hoàn thành bản CPU và ghi rõ giới hạn trong báo cáo nộp bài.

## 7. Bằng chứng và kết quả cần lưu

- Ảnh `status` cho thấy server và gateway healthy.
- Report `verification-*.json` có trạng thái passed, nội dung chat và streaming.
- Hai report benchmark cùng cấu hình với concurrency 1 và 2.
- Manifest model đúng repo/revision và ảnh network internal ở phần 2.
- Startup logs, mã nguồn client, Dockerfile, Compose, script, `pyproject.toml` và `uv.lock`.

`models/`, `artifacts/` và `.venv/` đã được ignore để tránh commit weights/report lớn. Nếu giảng viên yêu cầu nộp reports, đính kèm riêng. Bản local không cung cấp bằng chứng triển khai trên GCP; ghi rõ phần cloud được thay thế trong bài nộp.

## 8. Dừng và xử lý lỗi

```bash
bash assignment/run_lab.sh stop
```

Lệnh này xóa container/network của lab, giữ cache và weights để chạy lại. Không dùng Docker prune toàn máy để dọn lab này. Nếu thực sự không cần cache của phần 1 nữa, sau khi stop có thể xóa riêng:

```bash
docker volume rm lab7-local_hf-cache
```

Weights ở `assignment/models/` và reports ở `assignment/artifacts/` vẫn còn trên host.

| Lỗi | Cách xử lý |
|---|---|
| Docker socket permission denied trong sandbox | Chạy lại trong terminal host có quyền Docker |
| `could not select device driver ... gpu` | Chưa cấu hình NVIDIA Container Toolkit; dùng CPU hoặc hoàn thành mục 6 |
| `Illegal instruction` | Kiểm tra CPU AVX2 và đúng image x86_64; bản này không dành cho ARM/Mac |
| `No space left on device` | Kiểm tra `df -h .`, `docker system df`; tự chọn dữ liệu không cần để dọn |
| Model download timeout | Kiểm tra Internet, chạy lại cùng lệnh để tận dụng cache |
| Startup timeout hoặc container exited | Xem `logs`; lỗi cuối log thường cho biết thiếu RAM, sai CPU instruction hoặc thiếu file |
| HTTP 401 | Dùng header `Authorization: Bearer lab7-local-key` |
| HTTP 404 khi chat | Dùng tên API `lab7-qwen`, không dùng tên repo hay đường dẫn weights |
| HTTP 400 do độ dài | Rút ngắn prompt hoặc giảm `--max-tokens` |
| Chạy offline báo thiếu weights | Chạy `mounted` khi có mạng để tải đầy đủ trước |

## 9. Tài liệu tham khảo

- [vLLM CPU installation](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/cpu/): image CPU và yêu cầu instruction set.
- [vLLM Docker deployment](https://docs.vllm.ai/en/v0.35.0/deployment/docker/): triển khai server bằng container.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): model được dùng trong bản local.

## 10. Kết quả kiểm chứng trên máy local

Đã chạy ngày 24/12/2026 trên Linux, CPU Intel i5-12450H (AVX2):

- Chế độ `start` và `mounted`: khởi động thành công, kiểm tra API qua gateway đều đạt.
- Health check, danh sách model, chat thường, streaming có dấu kết thúc `[DONE]`, model không tồn tại trả 404 và API key sai trả 401: đều đạt.
- Truy cập API từ host qua `localhost:8000`: thành công.
- Chế độ mounted: xác nhận `HF_HUB_OFFLINE=1`, container vLLM không có default route và thư mục weights được mount chỉ đọc.
- Benchmark 4 requests với concurrency 1 và 2: đều hoàn thành 4/4. Kết quả chỉ phản ánh máy và cấu hình lab này.

Reports được ghi trong `assignment/artifacts/`. Hai reports kiểm chứng cấu hình cuối cùng là `verification-20261224T120957530121Z.json` (mounted) và `verification-20261224T121220120246Z.json` (start); benchmark qua gateway ở chế độ mounted là `benchmark-20261224T121034642981Z.json`. Đây là artifacts local, không đưa vào Git; khi bạn chạy lại sẽ có reports mang timestamp mới.

Weights đã được đối chiếu SHA-256 với metadata của revision được cố định. Lần kiểm thử `start` dùng cache đã chuẩn bị sẵn; thời gian tải model lần đầu phụ thuộc mạng. Image, cache và weights được giữ lại để chạy lại.

GPU override đã kiểm tra cú pháp Compose và sự tồn tại của image tag. **Chưa kiểm thử inference GPU** vì máy chưa cài NVIDIA Container Toolkit; hãy dùng CPU mặc định hoặc làm theo mục 6 trước khi thử GPU.
