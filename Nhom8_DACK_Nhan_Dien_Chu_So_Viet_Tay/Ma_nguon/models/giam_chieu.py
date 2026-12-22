"""B5: PCA chung tự viết qua SVD (nhánh so sánh) + kiểm chứng định lý Eckart-Young.

Tự viết bằng NumPy, không dùng sklearn trong file này.
"""
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np


class PCATuViet:
    """PCA qua SVD của ma trận đã trừ trung bình.

    Xc = X - mean = U S Vt. Các thành phần chính là HÀNG của Vt (không gian hàng,
    nằm trong R^784), nên lấy Vt[:k] chứ KHÔNG phải U[:, :k] (nằm trong R^n).
    Quên trừ trung bình thì thành phần đầu tiên chỉ chỉ về phía trung bình dữ liệu,
    chứ không phải hướng có phương sai lớn nhất.
    """

    def __init__(self, k=50):
        self.k_ = k

    def fit(self, X):
        X = X.astype(np.float64)
        self.mean_ = X.mean(axis=0)
        _, s, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.s_ = s                                   # toàn bộ giá trị kỳ dị
        self.Vt_ = Vt                                 # toàn bộ thành phần, để đổi k không phải SVD lại
        self.ty_le_phuong_sai_ = s ** 2 / (s ** 2).sum()
        return self

    def dat_k(self, k):
        assert 1 <= k <= self.Vt_.shape[0]
        self.k_ = k
        return self

    @property
    def components_(self):
        return self.Vt_[:self.k_]

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        """Dựng lại ảnh: PHẢI cộng lại trung bình đã trừ ở fit."""
        return Z @ self.components_ + self.mean_

    def so_tham_so(self):
        return int(self.k_ * self.Vt_.shape[1] + self.Vt_.shape[1])  # k thành phần + véc-tơ trung bình


def kiem_chung_eckart_young(pca, X, k):
    """Kiểm chứng bằng số: sai số Frobenius khi giữ k thành phần phải bằng
    căn bậc hai tổng bình phương các giá trị kỳ dị bị bỏ.

    X phải là đúng ma trận đã dùng để fit pca.
    Trả về (sai số thực tế, giá trị lý thuyết, sai lệch tương đối).
    """
    pca.dat_k(k)
    X = X.astype(np.float64)
    X_k = pca.inverse_transform(pca.transform(X))
    thuc_te = np.linalg.norm(X - X_k, "fro")
    ly_thuyet = np.sqrt((pca.s_[k:] ** 2).sum())
    return thuc_te, ly_thuyet, abs(thuc_te - ly_thuyet) / ly_thuyet


if __name__ == "__main__":
    import time
    from data.tien_xu_ly import chuan_bi_du_lieu

    d = chuan_bi_du_lieu()
    t0 = time.perf_counter()
    pca = PCATuViet().fit(d["X_tr"])
    print(f"Khớp PCA chung trên {d['X_tr'].shape[0]} ảnh huấn luyện: "
          f"{time.perf_counter() - t0:.2f} s\n")
    print(f"{'k':>4} {'phương sai tích luỹ':>20} {'sai số thực tế':>15} "
          f"{'lý thuyết':>12} {'lệch tương đối':>15}")
    for k in [1, 2, 5, 10, 20, 40, 80]:
        tt, lt, rel = kiem_chung_eckart_young(pca, d["X_tr"], k)
        print(f"{k:>4} {pca.ty_le_phuong_sai_[:k].sum():>20.4f} "
              f"{tt:>15.4f} {lt:>12.4f} {rel:>15.2e}")
    print("\nĐạt yêu cầu xuất sắc nếu cột cuối < 1e-6 ở mọi k.")
