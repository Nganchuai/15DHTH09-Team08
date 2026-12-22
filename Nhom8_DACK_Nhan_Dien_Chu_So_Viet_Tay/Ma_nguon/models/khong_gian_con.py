"""B4: SVD cắt cụt riêng cho từng lớp và bộ phân lớp theo sai số dựng lại.

Ý tưởng: với mỗi chữ số c, dựng một không gian con k chiều từ CHỈ ảnh huấn luyện
của chữ số c. Ảnh mới được xếp vào chữ số nào dựng lại nó với sai số nhỏ nhất.

Tự viết bằng NumPy, không dùng sklearn trong file này.
"""
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np

SO_LOP = 10


def co_so_lop(Xc, k):
    """Cơ sở trực chuẩn k chiều của không gian con lớp.

    Xc: (n, 784), mọi ảnh của riêng một chữ số.
    Trả về (V, s): V = k hàng đầu của Vt (k, 784), s = TOÀN BỘ giá trị kỳ dị.
    Lấy Vt[:k] (không gian hàng, nằm trong R^784), KHÔNG phải U[:, :k] (nằm trong R^n).
    SVD tính bằng float64 để cơ sở trực chuẩn tới ~1e-15.
    """
    U, s, Vt = np.linalg.svd(Xc.astype(np.float64), full_matrices=False)
    return Vt[:k], s


def sai_so_dung_lai(X, V):
    """Sai số dựng lại ||x - V^T V x|| của từng ảnh, dạng ma trận.

    X: (n, 784), V: (k, 784) trực chuẩn theo hàng. Trả về vector (n,).
    """
    R = X - (X @ V.T) @ V  # phần dư sau khi chiếu lên không gian con
    return np.linalg.norm(R, axis=1)


class PhanLopKhongGianCon:
    """Bộ phân lớp theo sai số dựng lại.

    k_toi_da : số chiều lớn nhất lưu sẵn cho mỗi lớp (để quét k không phải SVD lại).
    can_giua : True thì trừ trung bình từng lớp trước khi SVD, và PHẢI cộng lại
               trung bình đó khi dựng ảnh (xem dung_lai). Mặc định False.
    """

    def __init__(self, k_toi_da=80, can_giua=False, co_lo=5000):
        self.k_toi_da = k_toi_da
        self.can_giua = can_giua
        self.co_lo = co_lo

    def fit(self, X, y):
        self.V_, self.s_, self.mu_ = [], [], []
        for c in range(SO_LOP):
            Xc = X[y == c]  # CHỈ ảnh huấn luyện của lớp c
            mu = Xc.mean(axis=0, dtype=np.float64) if self.can_giua else np.zeros(X.shape[1])
            V, s = co_so_lop(Xc - mu, self.k_toi_da)
            self.V_.append(V)
            self.s_.append(s)
            self.mu_.append(mu)
        self.dat_k(self.k_toi_da)
        return self

    def dat_k(self, k):
        """k: một số chung cho cả 10 lớp, hoặc danh sách 10 số (k riêng từng lớp)."""
        k = np.full(SO_LOP, k) if np.isscalar(k) else np.asarray(k)
        assert k.shape == (SO_LOP,) and k.max() <= self.k_toi_da and k.min() >= 1
        self.k_ = k.astype(int)
        return self

    def sai_so(self, X):
        """Ma trận (n, 10): sai số dựng lại của mỗi ảnh trên không gian con từng lớp.
        Chia lô để chạy được trên cả chục nghìn ảnh."""
        ket_qua = np.empty((len(X), SO_LOP))
        for a in range(0, len(X), self.co_lo):
            lo = X[a:a + self.co_lo]
            for c in range(SO_LOP):
                V = self.V_[c][:self.k_[c]]
                ket_qua[a:a + self.co_lo, c] = sai_so_dung_lai(lo - self.mu_[c], V)
        return ket_qua

    def du_doan(self, X):
        return self.sai_so(X).argmin(axis=1)

    def dung_lai(self, X, c):
        """Ảnh dựng lại trên không gian con lớp c (đã cộng lại trung bình lớp)."""
        V = self.V_[c][:self.k_[c]]
        Xc = X - self.mu_[c]
        return self.mu_[c] + (Xc @ V.T) @ V

    def so_tham_so(self):
        """Số tham số phải lưu: ma trận cơ sở k_c x 784 mỗi lớp (+ véc-tơ trung bình)."""
        d = self.V_[0].shape[1]
        return int(sum(k * d for k in self.k_) + (SO_LOP * d if self.can_giua else 0))


if __name__ == "__main__":
    import time
    from data.tien_xu_ly import chuan_bi_du_lieu

    d = chuan_bi_du_lieu()
    t0 = time.perf_counter()
    mo_hinh = PhanLopKhongGianCon(k_toi_da=80).fit(d["X_tr"], d["y_tr"])
    print(f"Huấn luyện (10 SVD): {time.perf_counter() - t0:.2f} s")
    print(f"{'k':>4} {'acc kiểm định':>14} {'thời gian dự đoán (s)':>22} {'số tham số':>11}")
    for k in [1, 2, 5, 10, 20, 40, 80]:
        mo_hinh.dat_k(k)
        t0 = time.perf_counter()
        du_doan = mo_hinh.du_doan(d["X_val"])
        tg = time.perf_counter() - t0
        print(f"{k:>4} {(du_doan == d['y_val']).mean():>14.4f} {tg:>22.3f} {mo_hinh.so_tham_so():>11}")
