"""B6: các baseline bắt buộc của DA-10, tinh chỉnh trên tập KIỂM ĐỊNH.

1. Đoán lớp đông nhất (~11%)          - tự viết
2. PCA chung k chiều + tâm lớp gần nhất - tự viết (PCA từ giam_chieu.py)
3. k-NN trên 784 chiều gốc            - sklearn, chỉ để so sánh
4. TruncatedSVD + LogisticRegression  - sklearn, chỉ để đối chiếu

Chạy:  python models/baseline.py            (đầy đủ)
       python models/baseline.py --mau-con 5000   (chạy nhanh để thử)
"""
import sys
import time
import argparse
import warnings
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression

from models.giam_chieu import PCATuViet
from models.khong_gian_con import PhanLopKhongGianCon
from experiments.cau_hinh import HAT_GIONG

warnings.filterwarnings("ignore", category=UserWarning)


class DoanLopDongNhat:
    def fit(self, X, y):
        self.lop_ = int(np.bincount(y).argmax())
        return self

    def du_doan(self, X):
        return np.full(len(X), self.lop_)

    def so_tham_so(self):
        return 1


class PCATamLop:
    """PCA chung k chiều + phân lớp theo tâm lớp gần nhất (nhánh so sánh trung tâm)."""

    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.pca_ = PCATuViet().fit(X).dat_k(self.k)
        Z = self.pca_.transform(X)
        self.tam_ = np.stack([Z[y == c].mean(axis=0) for c in range(10)])
        return self

    def du_doan(self, X):
        Z = self.pca_.transform(X)
        d2 = (Z ** 2).sum(1)[:, None] - 2 * Z @ self.tam_.T + (self.tam_ ** 2).sum(1)[None]
        return d2.argmin(axis=1)

    def so_tham_so(self):
        return self.k * 784 + 784 + 10 * self.k  # thành phần + trung bình + 10 tâm lớp


class KNNGoc:
    """k láng giềng gần nhất trên 784 chiều gốc: mốc mạnh nhưng chậm, phải lưu cả tập huấn luyện."""

    def __init__(self, n):
        self.n = n

    def fit(self, X, y):
        self.mh_ = KNeighborsClassifier(n_neighbors=self.n, algorithm="brute", n_jobs=-1).fit(X, y)
        self.so_tham_so_ = int(X.size)
        return self

    def du_doan(self, X):
        return self.mh_.predict(X)

    def so_tham_so(self):
        return self.so_tham_so_


class SVDHoiQuy:
    def __init__(self, k, C):
        self.k, self.C = k, C

    def fit(self, X, y):
        self.svd_ = TruncatedSVD(n_components=self.k, random_state=HAT_GIONG).fit(X)
        self.lr_ = LogisticRegression(C=self.C, max_iter=500).fit(self.svd_.transform(X), y)
        return self

    def du_doan(self, X):
        return self.lr_.predict(self.svd_.transform(X))

    def so_tham_so(self):
        return self.k * 784 + self.k * 10 + 10


def do(mo_hinh_tao, X_tr, y_tr, X_val, y_val):
    """Trả về (độ chính xác, thời gian huấn luyện s, ms/mẫu khi dự đoán, số tham số)."""
    t0 = time.perf_counter()
    mh = mo_hinh_tao().fit(X_tr, y_tr)
    t_huan_luyen = time.perf_counter() - t0
    acc = float((mh.du_doan(X_val) == y_val).mean())
    mau = X_val[:2000]  # >= 1.000 mẫu, lặp 3 lần lấy trung vị
    lan = []
    for _ in range(3):
        t0 = time.perf_counter()
        mh.du_doan(mau)
        lan.append(time.perf_counter() - t0)
    ms_mau = np.median(lan) / len(mau) * 1000
    return acc, t_huan_luyen, ms_mau, mh.so_tham_so()


def in_dong(ten, kq):
    print(f"{ten:<34} {kq[0]:>8.4f} {kq[1]:>10.2f} {kq[2]:>12.4f} {kq[3]:>12,}")


if __name__ == "__main__":
    from data.tien_xu_ly import chuan_bi_du_lieu

    ap = argparse.ArgumentParser()
    ap.add_argument("--mau-con", type=int, default=None, help="chỉ dùng N ảnh huấn luyện đầu tiên")
    args = ap.parse_args()

    d = chuan_bi_du_lieu()
    X_tr, y_tr, X_val, y_val = d["X_tr"], d["y_tr"], d["X_val"], d["y_val"]
    if args.mau_con:
        X_tr, y_tr = X_tr[:args.mau_con], y_tr[:args.mau_con]
    print(f"Huấn luyện {len(X_tr)} ảnh, đánh giá trên {len(X_val)} ảnh KIỂM ĐỊNH\n")
    print(f"{'cấu hình':<34} {'acc':>8} {'huấn luyện(s)':>10} {'ms/mẫu':>12} {'số tham số':>12}")

    luoi = {
        "Đoán lớp đông nhất": [("", lambda: DoanLopDongNhat())],
        "PCA chung + tâm lớp": [(f"k={k}", lambda k=k: PCATamLop(k)) for k in (10, 20, 40, 80, 160)],
        "k-NN trên 784 chiều": [(f"k_lang_gieng={n}", lambda n=n: KNNGoc(n)) for n in (1, 3, 5, 7)],
        "TruncatedSVD + LogReg": [(f"k={k}, C={C}", lambda k=k, C=C: SVDHoiQuy(k, C))
                                 for k in (20, 50, 100, 200) for C in (0.1, 1.0, 10.0)],
    }
    tot_nhat = {}
    for nhom, cau_hinh in luoi.items():
        for ten, tao in cau_hinh:
            kq = do(tao, X_tr, y_tr, X_val, y_val)
            in_dong(f"{nhom} {ten}".strip(), kq)
            if nhom not in tot_nhat or kq[0] > tot_nhat[nhom][1][0]:
                tot_nhat[nhom] = (ten, kq)

    print("\nĐể so sánh: SVD cắt cụt từng lớp (mô hình của đề tài)")
    mh = PhanLopKhongGianCon(k_toi_da=80).fit(X_tr, y_tr)
    for k in (20, 40):
        mh.dat_k(k)
        acc = float((mh.du_doan(X_val) == y_val).mean())
        t0 = time.perf_counter()
        mh.du_doan(X_val[:2000])
        ms = (time.perf_counter() - t0) / 2000 * 1000
        print(f"{'SVD từng lớp k=' + str(k):<34} {acc:>8.4f} {'':>10} {ms:>12.4f} {mh.so_tham_so():>12,}")

    print("\nCẤU HÌNH TỐT NHẤT TRÊN TẬP KIỂM ĐỊNH:")
    for nhom, (ten, kq) in tot_nhat.items():
        print(f"  {nhom}: {ten}  (acc {kq[0]:.4f})")
