#!/bin/bash
# Chạy trong thư mục do_an_DA10:  bash khoi_tao.sh
set -e

mkdir -p data/raw models experiments analysis tests results/hinh \
         app/api app/models app/static/css app/static/js

touch data/__init__.py models/__init__.py experiments/__init__.py \
      analysis/__init__.py app/__init__.py app/api/__init__.py

for f in README.md data/tien_xu_ly.py models/khong_gian_con.py \
         models/giam_chieu.py models/doi_chieu.py experiments/chay.py \
         analysis/kham_pha.py analysis/ve_hinh.py \
         tests/test_thuat_toan.py app/main.py app/README_APP.md; do
  [ -f "$f" ] || touch "$f"
done

printf "data/raw/\n.venv/\n__pycache__/\n*.pyc\n.DS_Store\n" > .gitignore

cat > experiments/cau_hinh.py << 'EOF'
"""MỌI siêu tham số ở một chỗ."""
HAT_GIONG = 20262027
SO_LAN_CHAY = 5          # mọi con số báo cáo là trung bình của 5 lần
TY_LE_KIEM_DINH = 0.1    # tách từ 60.000 ảnh huấn luyện để chọn k
DANH_SACH_K = [1, 2, 5, 10, 20, 40, 80]
DO_DO_CHINH = "accuracy"  # 10 lớp gần cân bằng; chốt từ giai đoạn 0
EOF

cat > data/nap.py << 'EOF'
"""Nạp MNIST từ OpenML, lưu đệm float32 ra .npz, in bảng kiểm kê.

Chạy:  python data/nap.py
"""
from pathlib import Path
import numpy as np

THU_MUC_RAW = Path(__file__).resolve().parent / "raw"
FILE_DEM = THU_MUC_RAW / "mnist_784.npz"


def nap_mnist():
    """Trả về X (70000, 784) float32 trong [0, 1] và y (70000,) int.

    Thứ tự chuẩn của MNIST: 60.000 ảnh đầu là huấn luyện, 10.000 ảnh cuối là kiểm tra.
    """
    if FILE_DEM.exists():
        d = np.load(FILE_DEM)
        return d["X"], d["y"]

    from sklearn.datasets import fetch_openml  # chỉ dùng để TẢI dữ liệu
    print("Tải MNIST từ OpenML (lần đầu, cần internet)...")
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
    X = (X / 255.0).astype(np.float32)
    y = y.astype(np.int64)
    THU_MUC_RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FILE_DEM, X=X, y=y)
    return X, y


def chia_chuan(X, y):
    """Cách chia chuẩn của MNIST: 60.000 huấn luyện / 10.000 kiểm tra."""
    return X[:60000], X[60000:], y[:60000], y[60000:]


def kiem_ke(X, y):
    print("=" * 50)
    print("BẢNG KIỂM KÊ MNIST")
    print("=" * 50)
    print(f"Số dòng           : {X.shape[0]}")
    print(f"Số cột            : {X.shape[1]}")
    print(f"Kiểu dữ liệu      : {X.dtype}")
    print(f"Khoảng giá trị    : [{X.min():.3f}, {X.max():.3f}]")
    print(f"Ô khuyết (X)      : {int(np.isnan(X).sum())}")
    print(f"Ô khuyết (nhãn)   : {int(np.isnan(y.astype(float)).sum())}")

    anh_u8 = np.rint(X * 255).astype(np.uint8)
    so_duy_nhat = len({r.tobytes() for r in anh_u8})
    print(f"Bản ghi trùng hẳn : {X.shape[0] - so_duy_nhat}")

    luon_0 = int((X.max(axis=0) == 0).sum())
    print(f"Điểm ảnh luôn = 0 : {luon_0} / 784")

    print("\nPhân bố lớp (toàn bộ / huấn luyện / kiểm tra):")
    _, _, y_tr, y_te = chia_chuan(X, y)
    for c in range(10):
        n, ntr, nte = (y == c).sum(), (y_tr == c).sum(), (y_te == c).sum()
        print(f"  chữ số {c}: {n:6d} ({n / len(y):5.2%})  {ntr:6d}  {nte:5d}")
    print("\nĐối chiếu đề tài: 70.000 x 784, 10 lớp ->",
          "KHỚP" if X.shape == (70000, 784) and len(np.unique(y)) == 10
          else "CHÊNH LỆCH, phải ghi và giải thích trong báo cáo")


if __name__ == "__main__":
    X, y = nap_mnist()
    kiem_ke(X, y)
EOF

echo "Xong. Chạy tiếp: python data/nap.py"
