"""B3: Tiền xử lý và chia dữ liệu KHÔNG rò rỉ.

Quy ước: chia TRƯỚC, mọi phép biến đổi khớp SAU và chỉ trên tập huấn luyện.
Không dùng StandardScaler: mọi điểm ảnh cùng thang 0-1 (đã chia 255), chuẩn hoá
từng cột sẽ làm khuếch đại nhiễu ở các điểm ảnh gần như luôn bằng 0 ở viền.
"""
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np
from sklearn.model_selection import train_test_split  # chỉ dùng để CHIA dữ liệu

from data.nap import nap_mnist
from experiments.cau_hinh import HAT_GIONG, TY_LE_KIEM_DINH

SO_ANH_HUAN_LUYEN_CHUAN = 60000


def chia_chi_so(y, hat_giong=HAT_GIONG):
    """Trả về (idx_tr, idx_val, idx_te). Mỗi lần chạy dùng một hạt giống khác nhau.

    - Tập kiểm tra: 10.000 ảnh cuối, đúng cách chia chuẩn của MNIST.
    - Tập kiểm định: tách PHÂN TẦNG từ 60.000 ảnh đầu, dùng để chọn k.
      (Không bao giờ chọn k trên tập kiểm tra.)
    """
    idx_goc = np.arange(SO_ANH_HUAN_LUYEN_CHUAN)
    idx_te = np.arange(SO_ANH_HUAN_LUYEN_CHUAN, len(y))
    idx_tr, idx_val = train_test_split(
        idx_goc, test_size=TY_LE_KIEM_DINH,
        stratify=y[idx_goc], random_state=hat_giong)
    return np.sort(idx_tr), np.sort(idx_val), idx_te


class CanGiua:
    """Trừ véc-tơ trung bình (cần cho PCA). CHỈ khớp trên tập huấn luyện.

    Nhớ: khi dựng lại ảnh phải CỘNG LẠI trung bình (inverse_transform),
    quên bước này cho ra ảnh tối om và sai số vô nghĩa.
    """

    def fit(self, X):
        self.mu_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        return self

    def transform(self, X):
        return X - self.mu_

    def inverse_transform(self, Xc):
        return Xc + self.mu_


def chuan_bi_du_lieu(hat_giong=HAT_GIONG):
    """Trả về dict gồm X/y của tập huấn luyện, kiểm định, kiểm tra
    và bộ căn giữa đã khớp trên tập huấn luyện."""
    X, y = nap_mnist()
    idx_tr, idx_val, idx_te = chia_chi_so(y, hat_giong)
    bo = CanGiua().fit(X[idx_tr])
    return dict(
        X_tr=X[idx_tr], y_tr=y[idx_tr],
        X_val=X[idx_val], y_val=y[idx_val],
        X_te=X[idx_te], y_te=y[idx_te],
        bo_can_giua=bo,
    )


if __name__ == "__main__":
    d = chuan_bi_du_lieu()
    print(f"Huấn luyện: {d['X_tr'].shape}, kiểm định: {d['X_val'].shape}, "
          f"kiểm tra: {d['X_te'].shape}")
    print("Tỉ lệ từng chữ số (huấn luyện / kiểm định / kiểm tra):")
    for c in range(10):
        print(f"  {c}: {(d['y_tr'] == c).mean():.4f} / "
              f"{(d['y_val'] == c).mean():.4f} / {(d['y_te'] == c).mean():.4f}")
