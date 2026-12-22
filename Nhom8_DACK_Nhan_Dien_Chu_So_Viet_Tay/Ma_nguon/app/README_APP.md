# Ứng dụng minh họa DA-10: chữ số viết tay, SVD cắt cụt riêng từng lớp

Ứng dụng web 6 màn hình (FastAPI + HTML/CSS/JavaScript thuần, biểu đồ Plotly.js đã tải về
`app/static/js/plotly.min.js`, không dùng CDN nên chạy được khi mất mạng).

## Chạy trên máy sạch, ba lệnh

```
pip install -r requirements.txt
python experiments/luu_mo_hinh.py
uvicorn app.main:app
```

Mở trình duyệt tại http://127.0.0.1:8000

- Lệnh 2 tải MNIST một lần (cần mạng lần đầu), huấn luyện và lưu mô hình vào `app/models/`.
  Ứng dụng chỉ nạp mô hình đã lưu, không huấn luyện trong request.
- Từ lần sau chạy không cần mạng.

## Sáu màn hình

| # | Màn hình | Trạng thái |
|---|---|---|
| 1 | Tổng quan bài toán và dữ liệu | xong |
| 2 | Thử mô hình trực tiếp | xong |
| 3 | Huấn luyện và đánh giá | xong |
| 4 | Phân tích giảm chiều | xong |
| 5 | So sánh và kết quả | xong |
| 6 | Vẽ chữ số và mười ảnh dựng lại | xong |

Ảnh chụp 6 màn hình:

**1. Tổng quan bài toán và dữ liệu**

![Màn hình 1: Tổng quan bài toán và dữ liệu](anh_man_hinh/1.png)

**2. Thử mô hình trực tiếp**

![Màn hình 2: Thử mô hình trực tiếp](anh_man_hinh/2.png)

**3. Huấn luyện và đánh giá**

![Màn hình 3: Huấn luyện và đánh giá](anh_man_hinh/3.png)

**4. Phân tích giảm chiều**

![Màn hình 4: Phân tích giảm chiều](anh_man_hinh/4.png)

**5. So sánh và kết quả**

![Màn hình 5: So sánh và kết quả](anh_man_hinh/5.png)

**6. Vẽ chữ số và mười ảnh dựng lại**

![Màn hình 6: Vẽ chữ số và mười ảnh dựng lại](anh_man_hinh/6.png)

## Kiểm tra

```
python -m pytest tests/ -v
python analysis/kiem_tra_tuong_phan.py     # tỉ lệ tương phản màu, kết quả ở results/tuong_phan.md
```
