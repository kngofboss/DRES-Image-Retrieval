# DRES - Image Retrieval System

Hệ thống truy xuất hình ảnh sử dụng mô hình Qwen3-VL-Embedding, FAISS, Weighted Reciprocal Rank Fusion (Weighted RRF) và Qwen3-VL Reranker.

## 1. Giới thiệu

Đây là hệ thống tìm kiếm hình ảnh bằng ngôn ngữ tự nhiên. Hệ thống hỗ trợ hai phương pháp:

- **Image-only Retrieval:** Truy xuất dựa trên đặc trưng hình ảnh.
- **Hybrid Retrieval:** Kết hợp các nguồn đặc trưng hình ảnh và thông tin ngữ nghĩa.

Hệ thống sử dụng Weighted RRF để hợp nhất kết quả truy xuất từ nhiều nhánh và Qwen3-VL Reranker để đánh giá lại mức độ phù hợp của các hình ảnh ứng viên.

## 2. Cấu trúc dự án

```text
DRES/
├── api/
├── core/
├── database/
├── model/
├── schemas/
├── scripts/
├── services/
├── Query cuộc thi cuối kì.xlsx
├── db.py
├── evaluate_dres.py
├── main.py
└── test.py
```

## 3. Chuẩn bị dữ liệu

Trước khi chạy hệ thống, cần chuẩn bị:

- Dữ liệu hình ảnh.
- Cơ sở dữ liệu metadata.
- Các chỉ mục FAISS.
- Các file ánh xạ giữa vector và frame ID.
- Các mô hình embedding và re-ranking.

Đảm bảo các đường dẫn dữ liệu và mô hình được cấu hình chính xác trong project.

## 4. Khởi chạy hệ thống

Mở terminal tại thư mục dự án, kích hoạt môi trường ảo:

Khởi chạy Backend bằng FastAPI:

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Sau khi khởi chạy thành công, API hoạt động tại:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Frontend:

```text
http://127.0.0.1:8000/test
```

## 5. Đánh giá hệ thống

File `evaluate_dres.py` được sử dụng để thực hiện đánh giá hệ thống truy xuất hình ảnh trên các truy vấn thuộc bộ dữ liệu cuộc thi.

File Excel chứa thông tin truy vấn và ground truth được sử dụng trong quá trình đánh giá.

Các độ đo đánh giá bao gồm:

- Precision@K
- Recall@K
- Average Precision (AP)
- Mean Average Precision (MAP)
- Reciprocal Rank (RR)
- Mean Reciprocal Rank (MRR)
- nDCG@K

## 6. Các file chính

| File / thư mục | Chức năng |
|---|---|
| `api/` | Định nghĩa các API endpoint |
| `core/` | Các thành phần cốt lõi của hệ thống |
| `database/` | Thành phần liên quan đến cơ sở dữ liệu |
| `model/` | Các mô hình embedding và reranker |
| `schemas/` | Các schema dữ liệu |
| `scripts/` | Các script hỗ trợ xử lý dữ liệu và xây dựng chỉ mục |
| `services/` | Các dịch vụ xử lý truy xuất hình ảnh |
| `db.py` | Thành phần kết nối và xử lý cơ sở dữ liệu |
| `main.py` | Điểm khởi chạy ứng dụng FastAPI |
| `evaluate_dres.py` | Script đánh giá hệ thống |
| `test.py` | Script kiểm thử |

## 7. Lưu ý

- Cần chuẩn bị dữ liệu và chỉ mục trước khi thực hiện truy xuất.
- Các mô hình có thể yêu cầu dung lượng bộ nhớ GPU lớn.
- Đảm bảo phiên bản PyTorch tương thích với CUDA.
- Cấu hình các đường dẫn dữ liệu và mô hình phù hợp với môi trường chạy.
- Không cần xây dựng lại chỉ mục nếu các file index đã được chuẩn bị sẵn và tương thích với cấu hình hiện tại.
