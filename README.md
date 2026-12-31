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

Database đã được trích xuất từ dữ liệu hình ảnh và xây dựng chỉ mục FAISS được cung cấp tại Google Drive:

**Database và FAISS Index:** [Google Drive - CASTLE5000 Database](https://drive.google.com/drive/folders/1UIQ5e3a1uu2OLBWhM36IcJk3ahv2CTDA)

Người dùng tải dữ liệu từ liên kết trên và đặt các file vào đúng thư mục được cấu hình trong project.

Các thành phần dữ liệu bao gồm:
- Database metadata.
- Các chỉ mục FAISS đã được xây dựng.
- Các file ánh xạ giữa vector và frame ID.

Lưu ý: Không cần thực hiện lại quá trình trích xuất đặc trưng và xây dựng chỉ mục FAISS nếu sử dụng database đã được cung cấp.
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

## 5. Hướng dẫn chạy file đánh giá

File `evaluate_dres.py` được sử dụng để đánh giá hiệu quả truy xuất hình ảnh trên các truy vấn thuộc bộ dữ liệu cuộc thi DRES.

### 5.1. Khởi chạy Backend

Trước khi thực hiện đánh giá, cần đảm bảo Backend đang hoạt động tại:

```text
http://127.0.0.1:8000
```

### 5.2. Chạy file đánh giá

Mở terminal tại thư mục dự án, kích hoạt môi trường ảo:

```powershell
.\.venv\Scripts\activate
```

Thực hiện chạy file đánh giá:

```bash
python evaluate_dres.py
```

### 5.3. Quá trình đánh giá

Chương trình thực hiện các bước:

1. Đọc danh sách truy vấn và Ground Truth từ file Excel.
2. Gửi truy vấn đến API tìm kiếm của hệ thống.
3. Thu thập danh sách hình ảnh được truy xuất.
4. Đối chiếu kết quả truy xuất với Ground Truth.
5. Tính toán các độ đo đánh giá.

Các độ đo được sử dụng bao gồm:

- Precision@10 (P@10)
- Recall@10 (R@10)
- Average Precision (AP)
- Mean Average Precision (MAP)
- Reciprocal Rank (RR)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@10)

Kết quả đánh giá được sử dụng để phân tích hiệu quả của hệ thống truy xuất hình ảnh.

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
