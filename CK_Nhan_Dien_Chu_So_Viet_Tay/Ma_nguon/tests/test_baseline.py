"""Kiểm chứng các baseline tự viết."""
import numpy as np
from sklearn.neighbors import NearestCentroid

from models.baseline import DoanLopDongNhat, PCATamLop


def tao_du_lieu(rng, n_moi_lop=100, d=20):
    # tâm lớp cố định cho mọi lần gọi (huấn luyện và kiểm tra cùng phân phối); chỉ nhiễu đổi theo rng
    tam = np.random.default_rng(12345).normal(scale=4.0, size=(10, d))
    X = np.vstack([tam[c] + rng.normal(size=(n_moi_lop, d)) for c in range(10)])
    y = np.repeat(np.arange(10), n_moi_lop)
    return X, y


def test_doan_lop_dong_nhat():
    y = np.array([3, 3, 3, 1, 1, 7])
    mh = DoanLopDongNhat().fit(np.zeros((6, 4)), y)
    assert (mh.du_doan(np.zeros((5, 4))) == 3).all()


def test_pca_tam_lop_khop_nearest_centroid_cua_sklearn():
    rng = np.random.default_rng(0)
    X, y = tao_du_lieu(rng)
    X_te, _ = tao_du_lieu(np.random.default_rng(1))
    mh = PCATamLop(k=5).fit(X, y)
    Z, Z_te = mh.pca_.transform(X), mh.pca_.transform(X_te)
    ho = NearestCentroid().fit(Z, y).predict(Z_te)
    assert np.array_equal(mh.du_doan(X_te), ho)


def test_pca_tam_lop_phan_lop_tot_tren_du_lieu_tach_ro():
    rng = np.random.default_rng(2)
    X, y = tao_du_lieu(rng)
    X_te, y_te = tao_du_lieu(np.random.default_rng(3))
    assert (PCATamLop(k=10).fit(X, y).du_doan(X_te) == y_te).mean() > 0.9
