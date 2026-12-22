"""Kiểm chứng bản tự viết (B4): trực chuẩn, khớp TruncatedSVD, phân lớp đúng, không rò rỉ."""
import numpy as np
from sklearn.decomposition import TruncatedSVD

from models.khong_gian_con import co_so_lop, sai_so_dung_lai, PhanLopKhongGianCon


def tao_du_lieu(rng, n_moi_lop=150, d=60, r=5, nhieu=0.05):
    """10 lớp, mỗi lớp nằm gần một không gian con r chiều ngẫu nhiên riêng."""
    X, y = [], []
    for c in range(10):
        B, _ = np.linalg.qr(rng.normal(size=(d, r)))
        he_so = rng.normal(size=(n_moi_lop, r)) * np.linspace(3, 1, r)
        X.append(he_so @ B.T + nhieu * rng.normal(size=(n_moi_lop, d)))
        y.append(np.full(n_moi_lop, c))
    return np.vstack(X).astype(np.float32), np.concatenate(y)


def test_co_so_truc_chuan():
    Xc = np.random.default_rng(0).random((300, 784)).astype(np.float32)
    V, _ = co_so_lop(Xc, 20)
    assert np.abs(V @ V.T - np.eye(20)).max() < 1e-10


def test_khop_truncated_svd_cua_sklearn():
    rng = np.random.default_rng(1)
    # giá trị kỳ dị phân biệt rõ để thứ tự các hướng không mơ hồ
    Xc = rng.normal(size=(200, 40)) * np.linspace(5, 0.5, 40)
    k = 5
    V, s = co_so_lop(Xc, k)
    sk = TruncatedSVD(n_components=k, algorithm="arpack", tol=0, random_state=0).fit(Xc)
    # dấu của véc-tơ riêng có thể ngược nhau, so trị tuyệt đối
    assert np.allclose(np.abs(V), np.abs(sk.components_), atol=1e-6)
    assert np.allclose(s[:k], sk.singular_values_, rtol=1e-6)


def test_sai_so_dung_lai_bang_can_bac_hai_tong_binh_phuong_phan_bi_bo():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 30))
    k = 7
    V, s = co_so_lop(X, k)
    # Eckart-Young: sai số Frobenius = căn bậc hai tổng bình phương các giá trị kỳ dị bị bỏ
    sai_so = np.linalg.norm(sai_so_dung_lai(X, V))
    assert abs(sai_so - np.sqrt((s[k:] ** 2).sum())) < 1e-8


def test_phan_lop_dung_tren_du_lieu_tong_hop():
    rng = np.random.default_rng(3)
    X, y = tao_du_lieu(rng)
    idx = rng.permutation(len(y))
    tr, te = idx[:1000], idx[1000:]
    mh = PhanLopKhongGianCon(k_toi_da=10).fit(X[tr], y[tr]).dat_k(5)
    assert (mh.du_doan(X[te]) == y[te]).mean() > 0.99


def test_chia_lo_cho_ket_qua_giong_chay_mot_lan():
    rng = np.random.default_rng(4)
    X, y = tao_du_lieu(rng)
    mh = PhanLopKhongGianCon(k_toi_da=10, co_lo=64).fit(X, y).dat_k(5)
    mh_lon = PhanLopKhongGianCon(k_toi_da=10, co_lo=10**6).fit(X, y).dat_k(5)
    assert np.allclose(mh.sai_so(X), mh_lon.sai_so(X))


def test_tang_k_thi_sai_so_dung_lai_khong_tang():
    rng = np.random.default_rng(5)
    X, y = tao_du_lieu(rng)
    mh = PhanLopKhongGianCon(k_toi_da=20).fit(X, y)
    Xc = X[y == 0]
    tam = []
    for k in [1, 5, 10, 20]:
        mh.dat_k(k)
        tam.append(sai_so_dung_lai(Xc.astype(np.float64), mh.V_[0][:k]).mean())
    assert all(a >= b - 1e-12 for a, b in zip(tam, tam[1:]))


def test_khong_gian_con_cua_lop_chi_phu_thuoc_anh_cua_lop_do():
    rng = np.random.default_rng(6)
    X, y = tao_du_lieu(rng)
    mh1 = PhanLopKhongGianCon(k_toi_da=10).fit(X, y)
    X2 = X.copy()
    X2[y != 0] = rng.normal(size=X2[y != 0].shape)  # thay toàn bộ ảnh các lớp khác
    mh2 = PhanLopKhongGianCon(k_toi_da=10).fit(X2, y)
    assert np.array_equal(mh1.V_[0], mh2.V_[0])


def test_can_giua_thi_dung_lai_phai_cong_lai_trung_binh():
    rng = np.random.default_rng(7)
    # 30 ảnh/lớp, 60 chiều: sau khi trừ trung bình hạng tối đa là 29,
    # nên giữ k=29 thì dựng lại ảnh huấn luyện phải chính xác tuyệt đối
    X, y = tao_du_lieu(rng, n_moi_lop=30, d=60)
    X = X + 3.0  # trung bình lớp khác 0 rõ rệt
    mh = PhanLopKhongGianCon(k_toi_da=29, can_giua=True).fit(X, y).dat_k(29)
    Xc = X[y == 0].astype(np.float64)
    assert np.abs(mh.dung_lai(Xc, 0) - Xc).max() < 1e-5
    # quên cộng lại trung bình thì ảnh dựng lại lệch hẳn
    V = mh.V_[0]
    quen_cong = ((Xc - mh.mu_[0]) @ V.T) @ V
    assert np.abs(quen_cong - Xc).max() > 1.0
