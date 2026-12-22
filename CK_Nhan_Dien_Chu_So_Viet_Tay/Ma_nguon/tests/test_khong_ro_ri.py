"""Bài kiểm thử chứng minh quy trình chia và tiền xử lý KHÔNG rò rỉ.

Chạy từ thư mục gốc:  python -m pytest tests/ -v
"""
import numpy as np
import pytest

from data.nap import nap_mnist
from data.tien_xu_ly import chia_chi_so, CanGiua, chuan_bi_du_lieu


@pytest.fixture(scope="module")
def nhan():
    return nap_mnist()[1]


def test_tap_kiem_tra_la_10000_anh_cuoi_cua_mnist(nhan):
    _, _, idx_te = chia_chi_so(nhan)
    assert np.array_equal(idx_te, np.arange(60000, 70000))


def test_ba_tap_khong_giao_nhau_va_du_60000(nhan):
    idx_tr, idx_val, idx_te = chia_chi_so(nhan)
    assert len(set(idx_tr) & set(idx_val)) == 0
    assert len(set(idx_tr) & set(idx_te)) == 0
    assert len(set(idx_val) & set(idx_te)) == 0
    assert len(idx_tr) + len(idx_val) == 60000
    assert len(idx_val) == 6000


def test_tap_kiem_dinh_phan_tang_theo_chu_so(nhan):
    idx_tr, idx_val, _ = chia_chi_so(nhan)
    for c in range(10):
        chenh = abs((nhan[idx_tr] == c).mean() - (nhan[idx_val] == c).mean())
        assert chenh < 0.005, f"chữ số {c} lệch tỉ lệ {chenh:.4f}"


def test_bo_can_giua_chi_nhin_tap_huan_luyen():
    rng = np.random.default_rng(0)
    X_tr = rng.normal(0, 1, size=(500, 20)).astype(np.float32)
    X_te = rng.normal(5, 1, size=(100, 20)).astype(np.float32)  # cố tình lệch hẳn

    bo = CanGiua().fit(X_tr)
    mu_truoc = bo.mu_.copy()
    bo.transform(X_te)  # áp cho tập kiểm tra KHÔNG được làm đổi bộ biến đổi
    assert np.array_equal(bo.mu_, mu_truoc)
    assert np.allclose(bo.mu_, X_tr.mean(axis=0), atol=1e-6)

    # Đối chứng: nếu khớp trên cả hai tập thì trung bình khác hẳn -> bài test nhạy
    bo_sai = CanGiua().fit(np.vstack([X_tr, X_te]))
    assert not np.allclose(bo_sai.mu_, bo.mu_, atol=0.1)


def test_cong_lai_trung_binh_khi_dung_lai_anh():
    X = np.random.default_rng(1).random((50, 784)).astype(np.float32)
    bo = CanGiua().fit(X)
    assert np.allclose(bo.inverse_transform(bo.transform(X)), X, atol=1e-6)


def test_du_lieu_that_bo_can_giua_khop_tren_tap_huan_luyen():
    d = chuan_bi_du_lieu()
    mu_tr = d["X_tr"].mean(axis=0, dtype=np.float64)
    assert np.allclose(d["bo_can_giua"].mu_, mu_tr, atol=1e-6)
