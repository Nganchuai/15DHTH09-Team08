"""Kiểm chứng k-means và ARI tự viết khớp scikit-learn."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from models.gom_cum import KMeansTuViet, adjusted_rand_index


def tao_cum(rng, n_cum=5, n_moi_cum=200, d=3, khoang_cach=10.0, nhieu=0.5):
    tam = rng.normal(scale=khoang_cach, size=(n_cum, d))
    X = np.vstack([tam[c] + nhieu * rng.normal(size=(n_moi_cum, d)) for c in range(n_cum)])
    return X, np.repeat(np.arange(n_cum), n_moi_cum)


def test_ari_khop_sklearn_tren_nhieu_cach_gan_nhan_ngau_nhien():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        a = rng.integers(0, 10, size=500)
        b = rng.integers(0, 7, size=500)
        assert abs(adjusted_rand_index(a, b) - adjusted_rand_score(a, b)) < 1e-12


def test_ari_bang_1_khi_cung_phan_hoach_du_doi_ten_nhan():
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([2, 2, 0, 0, 1, 1])
    assert adjusted_rand_index(a, b) == 1.0


def test_ari_gan_0_khi_nhan_doc_lap():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 10, 20000), rng.integers(0, 10, 20000)
    assert abs(adjusted_rand_index(a, b)) < 0.01


def test_kmeans_tach_dung_cac_cum_ro_rang():
    X, y = tao_cum(np.random.default_rng(1))
    km = KMeansTuViet(n_cum=5, hat_giong=0).fit(X)
    assert adjusted_rand_index(y, km.labels_) == 1.0


def test_kmeans_khop_kmeans_cua_sklearn():
    X, _ = tao_cum(np.random.default_rng(2))
    ta = KMeansTuViet(n_cum=5, n_lan_khoi_tao=10, hat_giong=0).fit(X)
    ho = KMeans(n_clusters=5, n_init=10, random_state=0).fit(X)
    assert abs(ta.inertia_ - ho.inertia_) / ho.inertia_ < 1e-6
    assert adjusted_rand_index(ta.labels_, ho.labels_) == 1.0


def test_quan_tinh_khong_tang_qua_cac_vong_lap():
    X, _ = tao_cum(np.random.default_rng(3), khoang_cach=2.0, nhieu=1.5)  # cụm chồng lấn
    km = KMeansTuViet(n_cum=5, n_lan_khoi_tao=1, hat_giong=0).fit(X)
    ls = km.lich_su_quan_tinh_
    assert all(ls[i + 1] <= ls[i] + 1e-9 for i in range(len(ls) - 1))


def test_xu_ly_duoc_khi_so_cum_nhieu_hon_so_diem_khac_nhau():
    X = np.repeat(np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 0.0]]), 20, axis=0)
    km = KMeansTuViet(n_cum=5, hat_giong=0).fit(X)
    assert km.labels_.shape == (60,) and km.inertia_ < 1e-12


def test_du_doan_khop_nhan_luc_huan_luyen():
    X, _ = tao_cum(np.random.default_rng(4))
    km = KMeansTuViet(n_cum=5, hat_giong=0).fit(X)
    assert np.array_equal(km.du_doan(X), km.labels_)
