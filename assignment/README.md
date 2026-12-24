# Lab 7 — vLLM trên Docker local

Project uv này chứa client, downloader, gateway HTTP và script chạy hoàn chỉnh. Server dùng image vLLM có phiên bản cố định; bạn không phải cài vLLM/PyTorch trên host.

Chạy từ **thư mục gốc repository**:

```bash
# CPU: khởi động server, chờ healthy và tự kiểm tra API
bash assignment/run_lab.sh start

# Gửi câu hỏi, thử streaming và benchmark
bash assignment/run_lab.sh chat "Explain MLOps in two sentences."
bash assignment/run_lab.sh chat --stream "What is Docker?"
bash assignment/run_lab.sh benchmark --requests 4 --concurrency 2

# Tải weights vào assignment/models/qwen, chạy lại trên mạng chỉ có local
bash assignment/run_lab.sh mounted

# Dừng server khi hoàn tất; giữ weights và reports
bash assignment/run_lab.sh stop
```

Kết quả kiểm tra nằm trong `assignment/artifacts/`. Hướng dẫn đầy đủ, cấu hình GPU tùy chọn và xử lý lỗi: [README_DOCKER.md](../directed_work/07_vllm/README_DOCKER.md).
