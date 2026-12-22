# Nhận diện chữ số viết tay bằng SVD cắt cụt từng lớp

Đồ án cuối kì môn Học máy, đề tài DA-10, Trường ĐH Công Thương TP. HCM.

**Nhóm 08, lớp 15DHTH09.** GVHD: Nguyễn Tuấn Anh

| Họ và tên | MSSV |
|---|---|
| Lê Đỗ Yến Vy | 2045230119 |
| Lưu Trọng Ngân | 2001240290 |
| Trương Quốc Toản | 2001240508 |

Mỗi chữ số có một không gian con riêng, dựng bằng SVD cắt cụt. Ảnh mới thuộc về chữ số dựng lại nó với sai số nhỏ nhất. Trên MNIST, mô hình đạt **95,72 ± 0,04%** với 20 chiều mỗi chữ số, so với 81,93% của PCA chung.

![Vẽ chữ số trong ứng dụng](Ma_nguon/app/anh_man_hinh/6.png)

## Nội dung

| Thư mục | Bên trong |
|---|---|
| [Bao_cao](Bao_cao/) | Báo cáo cuối kì (PDF) |
| [PPT](PPT/) | Slide thuyết trình, 20 slide |
| [Ma_nguon](Ma_nguon/) | Mã nguồn, kết quả thí nghiệm, ứng dụng web |
| [Video](Video/) | Video thuyết trình |

## Chạy ứng dụng

Cần Python 3.9 đến 3.11.

```
cd Ma_nguon
pip install -r requirements.txt
uvicorn app.main:app
```

Mở http://127.0.0.1:8000. Nếu chưa có `Ma_nguon/data/raw/mnist_784.npz`, lần chạy đầu cần mạng để tải MNIST.

Cách chạy lại thí nghiệm và kiểm thử nằm trong [Ma_nguon/README.md](Ma_nguon/README.md).
