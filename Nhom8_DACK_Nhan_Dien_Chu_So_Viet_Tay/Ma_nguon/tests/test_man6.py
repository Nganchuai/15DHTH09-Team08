"""Kiểm thử màn hình 6: căn giữa ảnh vẽ tay, API dựng lại, độ chính xác theo k riêng.
Cần đã chạy `python experiments/luu_mo_hinh.py` và `pip install httpx`."""
import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.main import app
from app.trang_thai import TRANG_THAI, THU_MUC_MO_HINH
from app.xu_ly_anh import can_giua_theo_khoi_tam
from models.khong_gian_con import PhanLopKhongGianCon

CO_MO_HINH = (THU_MUC_MO_HINH / "bo_phan_lop.npz").exists() and (THU_MUC_MO_HINH / "pca.npz").exists()
can_mo_hinh = pytest.mark.skipif(not CO_MO_HINH, reason="chưa chạy experiments/luu_mo_hinh.py")


@pytest.fixture(scope="module")
def khach():
    with TestClient(app) as c:
        yield c


def anh_that(chi_so_trong_tap_kiem_tra=0):
    i = TRANG_THAI.idx_te[chi_so_trong_tap_kiem_tra]
    return np.rint(TRANG_THAI.X[i] * 255).astype(int).tolist(), int(TRANG_THAI.y[i])


def khoi_tam(im):
    im = im.reshape(28, 28)
    t = im.sum()
    return (im.sum(axis=1) * np.arange(28)).sum() / t, (im.sum(axis=0) * np.arange(28)).sum() / t


# ---------- căn giữa theo khối tâm ----------
def test_can_giua_dua_khoi_tam_ve_giua_khung_va_giu_nguyen_tong_cuong_do():
    im = np.zeros((28, 28))
    im[2:8, 3:9] = 1.0                       # nét chữ lệch hẳn về góc trên trái
    ra = can_giua_theo_khoi_tam(im.ravel())
    cy, cx = khoi_tam(ra)
    assert abs(cy - 13.5) < 0.6 and abs(cx - 13.5) < 0.6
    assert abs(ra.sum() - im.sum()) < 1e-9


def test_anh_da_o_giua_khong_bi_dich():
    im = np.zeros((28, 28))
    im[10:18, 10:18] = 1.0
    assert np.array_equal(can_giua_theo_khoi_tam(im.ravel()), im.ravel())


def test_anh_trong_van_la_anh_trong():
    assert can_giua_theo_khoi_tam(np.zeros(784)).sum() == 0


# ---------- API ----------
@can_mo_hinh
def test_mo_hinh_da_luu_cho_dung_cung_du_doan_nhu_huan_luyen_lai(khach):
    """Mô hình trong app/models/ phải trùng với mô hình huấn luyện lại bằng đúng mã gốc."""
    tr = TRANG_THAI.idx_tr
    moi = PhanLopKhongGianCon(k_toi_da=80).fit(TRANG_THAI.X[tr], TRANG_THAI.y[tr]).dat_k(20)
    Xv = TRANG_THAI.X[TRANG_THAI.idx_val][:300]
    da_luu = TRANG_THAI.mo_hinh.svd_voi_k(20)
    assert np.array_equal(moi.du_doan(Xv), da_luu.du_doan(Xv))


@can_mo_hinh
def test_dung_lai_tra_ve_muoi_anh_va_du_doan_la_sai_so_nho_nhat(khach):
    anh, _ = anh_that(0)
    d = khach.post("/api/dung_lai", json={"anh": anh, "k": 20, "can_giua": False}).json()
    assert len(d["anh_dung_lai"]) == 10 and all(len(a) == 784 for a in d["anh_dung_lai"])
    assert len(d["sai_so"]) == 10 and d["du_doan"] == int(np.argmin(d["sai_so"]))
    assert min(min(a) for a in d["anh_dung_lai"]) >= 0 and max(max(a) for a in d["anh_dung_lai"]) <= 255


@can_mo_hinh
def test_tang_k_thi_sai_so_dung_lai_khong_tang(khach):
    anh, _ = anh_that(1)
    a = khach.post("/api/dung_lai", json={"anh": anh, "k": 1, "can_giua": False}).json()["sai_so"]
    b = khach.post("/api/dung_lai", json={"anh": anh, "k": 80, "can_giua": False}).json()["sai_so"]
    assert all(y <= x + 1e-9 for x, y in zip(a, b))


@can_mo_hinh
def test_k_rieng_duoc_ap_dung_dung_cho_tung_chu_so(khach):
    anh, _ = anh_that(2)
    k_rieng = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    d = khach.post("/api/dung_lai", json={"anh": anh, "k_rieng": k_rieng, "can_giua": False}).json()
    assert d["k"] == k_rieng


@can_mo_hinh
def test_che_do_pca_chung_tra_ve_khoang_cach_den_tam_lop(khach):
    anh, _ = anh_that(3)
    d = khach.post("/api/dung_lai", json={"anh": anh, "k": 20, "che_do": "pca_chung", "can_giua": False}).json()
    assert d["che_do"] == "pca_chung" and len(d["sai_so"]) == 10 and len(d["anh_pca_chung"]) == 784
    assert d["du_doan"] == int(np.argmin(d["sai_so"]))


@can_mo_hinh
def test_do_chinh_xac_theo_k_rieng(khach):
    k = [20] * 10
    d = khach.post("/api/do_chinh_xac", json={"k_rieng": k}).json()
    assert d["tap"] == "kiểm định" and d["so_anh"] == 6000
    assert d["so_tham_so"] == sum(k) * 784
    assert abs(d["acc"] - d["acc_tham_chieu"]) < 1e-12      # k = 20 chung chính là mốc tham chiếu


@can_mo_hinh
def test_vec_ky_di_truc_chuan_va_pho(khach):
    v = np.array(khach.get("/api/vec_ky_di?chu_so=1&so_luong=6").json()["v"])
    assert v.shape == (6, 784) and np.allclose(v @ v.T, np.eye(6), atol=1e-3)
    p = khach.get("/api/pho_ky_di").json()["gia_tri_ky_di"]
    assert len(p) == 10 and len(p[0]) == 80 and all(p[0][i] >= p[0][i + 1] for i in range(79))


def test_du_lieu_dau_vao_sai_bi_tu_choi(khach):
    assert khach.post("/api/dung_lai", json={"anh": [0] * 100}).status_code == 422
    assert khach.post("/api/dung_lai", json={"anh": [0] * 784, "k": 0}).status_code == 422
    assert khach.post("/api/dung_lai", json={"anh": [0] * 784, "k": 999}).status_code == 422
    assert khach.post("/api/dung_lai", json={"anh": [0] * 784, "che_do": "khac"}).status_code == 422
    assert khach.post("/api/do_chinh_xac", json={"k_rieng": [5] * 9}).status_code in (422, 503)


def test_anh_kiem_tra_la_anh_that_cua_tap_kiem_tra(khach):
    d = khach.get("/api/anh_kiem_tra?chu_so=7&hat=3").json()
    assert d["nhan"] == 7 and d["chi_so"] in set(TRANG_THAI.idx_te.tolist()) and len(d["anh"]) == 784
