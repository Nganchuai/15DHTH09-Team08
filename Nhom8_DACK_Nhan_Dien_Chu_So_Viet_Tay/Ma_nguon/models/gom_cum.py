"""B7 (gom cụm): k-means và chỉ số ARI tự viết bằng NumPy, không dùng sklearn.

k-means: khởi tạo k-means++, lặp Lloyd (gán cụm gần nhất -> cập nhật tâm), chạy nhiều
lần khởi tạo và giữ lần có quán tính (tổng bình phương khoảng cách tới tâm) nhỏ nhất.
ARI: chỉ số Rand đã hiệu chỉnh theo bảng chéo giữa nhãn thật và nhãn cụm.
"""
import numpy as np


def _khoi_tao_kmeanspp(X, n_cum, rng):
    n = len(X)
    tam = np.empty((n_cum, X.shape[1]))
    tam[0] = X[rng.integers(n)]
    d2 = ((X - tam[0]) ** 2).sum(axis=1)
    for j in range(1, n_cum):
        tong = d2.sum()
        chi_so = rng.choice(n, p=d2 / tong) if tong > 0 else rng.integers(n)
        tam[j] = X[chi_so]
        d2 = np.minimum(d2, ((X - tam[j]) ** 2).sum(axis=1))
    return tam


def _gan_cum(X, x2, tam):
    """Gán mỗi điểm vào tâm gần nhất, dạng ma trận. Trả về (nhãn, d2 tới tâm đó)."""
    d2 = x2[:, None] - 2 * X @ tam.T + (tam ** 2).sum(axis=1)[None, :]
    nhan = d2.argmin(axis=1)
    return nhan, np.maximum(d2[np.arange(len(X)), nhan], 0.0)


class KMeansTuViet:
    def __init__(self, n_cum=10, n_lan_khoi_tao=10, toi_da_vong=300, dung_khi=1e-10, hat_giong=0):
        self.n_cum = n_cum
        self.n_lan_khoi_tao = n_lan_khoi_tao
        self.toi_da_vong = toi_da_vong
        self.dung_khi = dung_khi
        self.hat_giong = hat_giong

    def _mot_lan(self, X, x2, rng):
        tam = _khoi_tao_kmeanspp(X, self.n_cum, rng)
        lich_su = []
        nhan_cu = None
        for vong in range(self.toi_da_vong):
            nhan, d2 = _gan_cum(X, x2, tam)
            lich_su.append(float(d2.sum()))
            if nhan_cu is not None and np.array_equal(nhan, nhan_cu):
                break
            if len(lich_su) > 1 and lich_su[-2] - lich_su[-1] <= self.dung_khi * lich_su[-2]:
                break
            nhan_cu = nhan
            dem = np.bincount(nhan, minlength=self.n_cum)
            mot_nong = np.zeros((len(X), self.n_cum))
            mot_nong[np.arange(len(X)), nhan] = 1.0
            tam_moi = (mot_nong.T @ X) / np.maximum(dem, 1)[:, None]
            for j in np.where(dem == 0)[0]:  # cụm rỗng: chuyển tâm tới điểm đang xa tâm của nó nhất
                xa_nhat = d2.argmax()
                tam_moi[j] = X[xa_nhat]
                d2[xa_nhat] = 0.0
            tam = tam_moi
        return tam, nhan, lich_su[-1], lich_su, vong + 1

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.hat_giong)
        x2 = (X ** 2).sum(axis=1)
        tot = None
        for _ in range(self.n_lan_khoi_tao):
            ket_qua = self._mot_lan(X, x2, rng)
            if tot is None or ket_qua[2] < tot[2]:
                tot = ket_qua
        self.cluster_centers_, self.labels_, self.inertia_, self.lich_su_quan_tinh_, self.n_iter_ = tot
        return self

    def du_doan(self, X):
        X = np.asarray(X, dtype=np.float64)
        return _gan_cum(X, (X ** 2).sum(axis=1), self.cluster_centers_)[0]


def adjusted_rand_index(nhan_that, nhan_cum):
    """ARI = (RI - RI kỳ vọng) / (RI tối đa - RI kỳ vọng), tính từ bảng chéo."""
    a, b = np.asarray(nhan_that), np.asarray(nhan_cum)
    ia = np.unique(a, return_inverse=True)[1]
    ib = np.unique(b, return_inverse=True)[1]
    bang = np.zeros((ia.max() + 1, ib.max() + 1), dtype=np.int64)
    np.add.at(bang, (ia, ib), 1)

    def c2(x):  # số cặp: x(x-1)/2
        x = x.astype(np.float64)
        return x * (x - 1) / 2.0

    tong = c2(bang).sum()
    theo_hang = c2(bang.sum(axis=1)).sum()
    theo_cot = c2(bang.sum(axis=0)).sum()
    so_cap = c2(np.array(len(a)))
    ky_vong = theo_hang * theo_cot / so_cap
    toi_da = (theo_hang + theo_cot) / 2.0
    if toi_da == ky_vong:
        return 1.0
    return float((tong - ky_vong) / (toi_da - ky_vong))
