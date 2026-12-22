# DA-10: Chữ số viết tay, máy đọc chữ người như thế nào?

Đồ án cuối kì môn Học máy, Nhóm 08, lớp 15DHTH09, Trường ĐH Công Thương TP. HCM.

Thay vì chạy PCA một lần cho cả bộ MNIST, nhóm dựng **một không gian con riêng cho từng chữ số**
bằng SVD cắt cụt. Ảnh mới thuộc về chữ số dựng lại nó với sai số nhỏ nhất.

| Mô hình | Cấu hình | Độ chính xác kiểm tra (%) | Số tham số |
|---|---|---|---|
| k-NN trên 784 chiều | n = 1 | 96,80 ± 0,07 | 42.336.000 |
| **SVD cắt cụt từng lớp** | **k = 20** | **95,72 ± 0,04** | **156.800** |
| TruncatedSVD + LogReg | k = 200, C = 0,1 | 92,35 ± 0,07 | 158.810 |
| PCA chung + tâm lớp gần nhất | k = 80 | 81,93 ± 0,07 | 64.304 |
| Đoán lớp đông nhất | | 11,35 ± 0,00 | 1 |

Trung bình ± độ lệch chuẩn của 10 lần chạy. Bảng đầy đủ: `results/bang_ket_qua.md`.

## Chạy lại kết quả bằng ba lệnh

Đã chạy được trên Python 3.9 (macOS) và Python 3.11 (Windows 11). Chạy mọi lệnh từ thư mục chứa file này.

```
pip install -r requirements.txt
python experiments/chay.py --tat-ca
python analysis/ve_hinh.py
```

1. Cài đúng phiên bản thư viện đã ghim.
2. Quét k, k riêng và các baseline, 10 lần chạy. Lệnh này ghi đè các tệp số trong `results/`, mất khoảng nửa tiếng.
3. Vẽ lại đủ 15 hình vào `results/hinh/` từ các tệp số, không chạy lại thí nghiệm.

Lần chạy đầu cần mạng để tải MNIST từ OpenML. Sau đó dữ liệu nằm ở `data/raw/` nên không cần mạng nữa.

Nên tạo môi trường ảo trước khi cài:

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (macOS, Linux)
```

Nếu Windows báo lỗi `UnicodeEncodeError` khi ghi kết quả ra tệp, đặt biến môi trường `PYTHONUTF8=1` rồi chạy lại.

## Chạy ứng dụng web

```
python experiments/luu_mo_hinh.py
uvicorn app.main:app
```

Mở http://127.0.0.1:8000. Ứng dụng có 6 màn hình và chạy được khi không có mạng. Xem thêm `app/README_APP.md`.

## Các lệnh khác

| Lệnh | Việc làm |
|---|---|
| `python experiments/phan_tich.py` | Gom cụm k-means, sai số dựng lại chéo, các cặp hay lẫn (số liệu cho hình 10, 11, 13, 14) |
| `python analysis/bang_ket_qua.py` | Sinh lại `results/bang_ket_qua.md` |
| `python analysis/kiem_tra_nghieng.py` | Đo độ nghiêng nét chữ của các cụm |
| `python models/baseline.py` | Tinh chỉnh baseline trên tập kiểm định |
| `python models/giam_chieu.py` | Kiểm chứng định lý Eckart–Young bằng số |
| `python data/nap.py` | Tải và kiểm kê dữ liệu |
| `python -m pytest tests/ -v` | 76 bài kiểm thử, cần cài thêm `pip install httpx` |

## Cấu trúc thư mục

```
data/          nap.py tải và kiểm kê MNIST; tien_xu_ly.py chia tập, căn giữa, chống rò rỉ
models/        khong_gian_con.py   thuật toán lõi: SVD từng lớp, phân lớp theo sai số dựng lại
               giam_chieu.py       PCA tự viết, kiểm chứng Eckart–Young
               gom_cum.py          k-means++ và chỉ số ARI tự viết
               baseline.py         các mô hình đối chiếu
experiments/   cau_hinh.py mọi siêu tham số; chay.py thí nghiệm chính; phan_tich.py; luu_mo_hinh.py
analysis/      vẽ hình, lập bảng, đo độ nghiêng, đo tương phản màu
results/       số liệu (csv, npz) và hình
tests/         kiểm thử, gồm đối chiếu phần tự viết với scikit-learn
app/           máy chủ FastAPI và giao diện 6 màn hình
```

Nên đọc theo thứ tự: `experiments/cau_hinh.py`, `data/tien_xu_ly.py`, `models/khong_gian_con.py`, `experiments/chay.py`.

## Quy ước thí nghiệm

- 60.000 ảnh đầu để huấn luyện, 10.000 ảnh cuối để kiểm tra. Từ 60.000 ảnh tách phân tầng 10% làm tập kiểm định.
- Cấu hình chỉ được chọn trên tập kiểm định. Tập kiểm tra chỉ dùng để báo cáo.
- Mọi phép biến đổi chỉ khớp trên tập huấn luyện (`tests/test_khong_ro_ri.py`).
- Hạt giống của mỗi lần chạy là `20262027 + số thứ tự`, từ 0 đến 9.
