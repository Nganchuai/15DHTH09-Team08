"""Kiểm chứng PCA tự viết khớp scikit-learn và định lý Eckart-Young."""
import numpy as np
from sklearn.decomposition import PCA

from models.giam_chieu import PCATuViet, kiem_chung_eckart_young


def tao_X(seed=0, n=200, d=10):
    # phương sai các hướng phân biệt rõ để thứ tự thành phần không mơ hồ
    return np.random.default_rng(seed).normal(size=(n, d)) * np.linspace(3, 0.5, d) + 2.0


def test_pca_khop_sklearn():
    X = tao_X()
    ta = PCATuViet().fit(X).dat_k(5).transform(X)
    ho = PCA(n_components=5, svd_solver="full").fit_transform(X)
    # dấu của véc-tơ riêng có thể ngược nhau, so trị tuyệt đối
    assert np.allclose(np.abs(ta), np.abs(ho), atol=1e-8)


def test_ty_le_phuong_sai_khop_sklearn():
    X = tao_X(1)
    ta = PCATuViet().fit(X)
    ho = PCA(n_components=10, svd_solver="full").fit(X)
    assert np.allclose(ta.ty_le_phuong_sai_, ho.explained_variance_ratio_, atol=1e-10)


def test_inverse_transform_khop_sklearn():
    X = tao_X(2)
    ta = PCATuViet().fit(X).dat_k(4)
    ho = PCA(n_components=4, svd_solver="full").fit(X)
    assert np.allclose(ta.inverse_transform(ta.transform(X)),
                       ho.inverse_transform(ho.transform(X)), atol=1e-8)


def test_giu_du_chieu_thi_dung_lai_chinh_xac_va_quen_trung_binh_thi_sai():
    X = tao_X(3)
    pca = PCATuViet().fit(X).dat_k(10)
    Z = pca.transform(X)
    assert np.allclose(pca.inverse_transform(Z), X, atol=1e-10)
    quen_cong = Z @ pca.components_  # quên cộng lại trung bình
    assert np.abs(quen_cong - X).max() > 1.0


def test_dinh_ly_eckart_young_bang_so():
    X = tao_X(4, n=300, d=20)
    pca = PCATuViet().fit(X)
    for k in [1, 3, 7, 15]:
        _, _, rel = kiem_chung_eckart_young(pca, X, k)
        assert rel < 1e-6


def test_dat_k_doi_so_chieu_dau_ra():
    X = tao_X(5)
    pca = PCATuViet().fit(X)
    for k in [1, 4, 9]:
        assert pca.dat_k(k).transform(X).shape == (len(X), k)
