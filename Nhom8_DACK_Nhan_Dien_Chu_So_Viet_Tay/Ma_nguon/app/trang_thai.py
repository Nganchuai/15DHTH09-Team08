"""Trạng thái dùng chung của ứng dụng: dữ liệu (và sau này là mô hình) nạp MỘT LẦN khi khởi động.

Ứng dụng IMPORT từ data/ và models/ gốc, không sao chép mã sang app/.
"""
import copy
import sys
import threading
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

import joblib
import numpy as np

from experiments import cau_hinh as ch
from data import nap as nap_du_lieu
from data.tien_xu_ly import chia_chi_so
from models.khong_gian_con import PhanLopKhongGianCon
from models.giam_chieu import PCATuViet
from models.baseline import PCATamLop, KNNGoc

THU_MUC_MO_HINH = GOC / "app" / "models"
K_TOI_DA = 80
K_THAM_CHIEU = ch.K_PHAN_TICH  # k chung dùng làm mốc so sánh trong ứng dụng


def tinh_thong_ke(X, y, idx_tr, idx_val, idx_te):
    """Bảng kiểm kê dữ liệu, tính từ dữ liệu thật (không viết cứng)."""
    def dem_lop(idx):
        return np.bincount(y[idx], minlength=10).tolist()

    anh_u8 = np.rint(X * 255).astype(np.uint8)
    so_trung = int(len(X) - len({r.tobytes() for r in anh_u8}))
    so_lop = int(len(np.unique(y)))
    return {
        "ten_bo_du_lieu": "MNIST chữ số viết tay (OpenML mnist_784, version 1)",
        "so_dong": int(X.shape[0]),
        "so_cot": int(X.shape[1]),
        "kieu_du_lieu": f"{X.dtype} (đã chia 255; gốc là số nguyên 0-255)",
        "o_khuyet": int(np.isnan(X).sum()),
        "ban_ghi_trung": so_trung,
        "diem_anh_luon_0": int((X.max(axis=0) == 0).sum()),
        "so_lop": so_lop,
        "chia": {"huan_luyen": int(len(idx_tr)), "kiem_dinh": int(len(idx_val)), "kiem_tra": int(len(idx_te))},
        "phan_bo_lop": {"huan_luyen": dem_lop(idx_tr), "kiem_dinh": dem_lop(idx_val), "kiem_tra": dem_lop(idx_te)},
        "khop_de_tai": bool(X.shape == (70000, 784) and so_lop == 10),
    }


class MoHinh:
    """Mô hình đã huấn luyện NGOẠI TUYẾN (experiments/luu_mo_hinh.py), nạp từ app/models/.

    Dùng lại đúng các lớp trong models/ gốc: chỉ gán tham số đã lưu vào đối tượng, không sao chép thuật toán.
    """

    def __init__(self):
        z = np.load(THU_MUC_MO_HINH / "bo_phan_lop.npz")
        svd = PhanLopKhongGianCon(k_toi_da=K_TOI_DA)
        svd.V_ = [z["V"][c].astype(np.float64) for c in range(10)]
        svd.s_ = [z["s"][c] for c in range(10)]
        svd.mu_ = [z["mu"][c].astype(np.float64) for c in range(10)]
        svd.dat_k(K_THAM_CHIEU)
        self.svd = svd
        self.pho_ky_di = z["s"]

        p = np.load(THU_MUC_MO_HINH / "pca.npz")
        pca = PCATuViet()
        pca.mean_ = p["mean"].astype(np.float64)
        pca.Vt_ = p["Vt"].astype(np.float64)
        pca.s_ = p["s"]
        pca.ty_le_phuong_sai_ = p["ty_le_phuong_sai"]
        pca.dat_k(K_TOI_DA)
        self.pca = pca
        self.tam_lop = p["tam_lop"]
        self.logreg = joblib.load(THU_MUC_MO_HINH / "truncsvd_logreg.joblib")   # (TruncatedSVD, LogisticRegression)
        self.uu_tien = None    # tần suất từng lớp trong tập huấn luyện, gán sau khi nạp dữ liệu
        self._acc_tham_chieu = None

    # Mỗi yêu cầu dùng một bản sao nông riêng (chỉ khác k), nên nhiều yêu cầu song song không đè lên nhau.
    def svd_voi_k(self, k):
        m = copy.copy(self.svd)
        m.dat_k(k)
        return m

    def pca_tam_lop_voi_k(self, k):
        p = copy.copy(self.pca)
        p.dat_k(k)
        m = PCATamLop(k)
        m.pca_ = p
        m.tam_ = self.tam_lop[:, :k]
        return m

    def acc_tham_chieu(self, Xv, yv):
        if self._acc_tham_chieu is None:
            m = self.svd_voi_k(K_THAM_CHIEU)
            self._acc_tham_chieu = (m.du_doan(Xv) == yv, m.so_tham_so())
        return self._acc_tham_chieu


class TrangThai:
    def __init__(self):
        self.da_nap = False
        self._mo_hinh = None
        self._knn = None
        self._khoa = threading.Lock()

    @property
    def mo_hinh(self):
        """Nạp mô hình đã lưu ở lần dùng đầu tiên. Ném FileNotFoundError nếu chưa chạy luu_mo_hinh.py."""
        if self._mo_hinh is None:
            with self._khoa:
                if self._mo_hinh is None:
                    mh = MoHinh()
                    mh.uu_tien = np.bincount(self.y[self.idx_tr], minlength=10) / len(self.idx_tr)
                    self._mo_hinh = mh
        return self._mo_hinh

    @property
    def knn(self):
        """k-NN 784 chiều: khớp trên tập huấn luyện ở lần dùng đầu tiên (mô hình này phải lưu cả dữ liệu)."""
        if self._knn is None:
            with self._khoa:
                if self._knn is None:
                    self._knn = KNNGoc(ch.KNN_SO_LANG_GIENG).fit(self.X[self.idx_tr], self.y[self.idx_tr])
        return self._knn

    def nap(self):
        if not nap_du_lieu.FILE_DEM.exists():
            raise RuntimeError("Chưa có data/raw/mnist_784.npz. Chạy `python data/nap.py` (cần mạng một lần) rồi khởi động lại.")
        self.X, self.y = nap_du_lieu.nap_mnist()
        self.idx_tr, self.idx_val, self.idx_te = chia_chi_so(self.y, ch.HAT_GIONG)
        self.thong_ke = tinh_thong_ke(self.X, self.y, self.idx_tr, self.idx_val, self.idx_te)
        self.da_nap = True


TRANG_THAI = TrangThai()
