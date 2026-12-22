"""Kiểm thử màn hình 2 (dự đoán cạnh nhau) và 3 (huấn luyện chạy nền, dừng được)."""
import time

import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.api.du_doan import softmax_am, MO_HINH
from app.api.huan_luyen import chi_so_theo_lop
from app.main import app
from app.trang_thai import TRANG_THAI, THU_MUC_MO_HINH

CO_MO_HINH = all((THU_MUC_MO_HINH / f).exists() for f in ("bo_phan_lop.npz", "pca.npz", "truncsvd_logreg.joblib"))
can_mo_hinh = pytest.mark.skipif(not CO_MO_HINH, reason="chưa chạy experiments/luu_mo_hinh.py")


@pytest.fixture(scope="module")
def khach():
    with TestClient(app) as c:
        yield c


def anh_kiem_tra(i=0):
    j = TRANG_THAI.idx_te[i]
    return np.rint(TRANG_THAI.X[j] * 255).astype(int).tolist(), int(TRANG_THAI.y[j])


# ---------- hàm nhỏ ----------
def test_softmax_am_tong_bang_1_va_khoang_cach_nho_nhat_cao_nhat():
    p = softmax_am(np.array([5.0, 3.0, 4.0, 9.0]))
    assert abs(p.sum() - 1.0) < 1e-12 and p.argmax() == 1 and np.all(p > 0)


def test_chi_so_theo_lop_precision_recall_f1():
    cm = np.zeros((10, 10), dtype=int)
    np.fill_diagonal(cm, 10)
    cm[0, 1] = 5        # 5 ảnh chữ số 0 bị đoán thành 1
    r = chi_so_theo_lop(cm)
    assert r[0]["recall"] == pytest.approx(10 / 15) and r[0]["precision"] == pytest.approx(1.0)
    assert r[1]["precision"] == pytest.approx(10 / 15) and r[1]["recall"] == pytest.approx(1.0)
    assert r[0]["f1"] == pytest.approx(2 * 1.0 * (10 / 15) / (1.0 + 10 / 15)) and r[0]["so_mau"] == 15


# ---------- màn hình 2 ----------
@can_mo_hinh
def test_du_doan_cinq_mo_hinh_cung_luc(khach):
    anh, nhan = anh_kiem_tra(0)
    d = khach.post("/api/du_doan", json={"anh": anh, "mo_hinh": list(MO_HINH), "k": 20}).json()
    assert [r["mo_hinh"] for r in d["ket_qua"]] == list(MO_HINH)
    for r in d["ket_qua"]:
        xs = np.array(r["xac_suat"])
        assert len(xs) == 10 and abs(xs.sum() - 1.0) < 1e-9 and r["du_doan"] == int(xs.argmax())
        assert r["do_tin_cay"] == pytest.approx(xs.max()) and r["thoi_gian_ms"] >= 0 and r["nhom"] and r["ghi_chu"]


@can_mo_hinh
def test_baseline_luon_doan_lop_dong_nhat_cua_tap_huan_luyen(khach):
    anh, _ = anh_kiem_tra(3)
    r = khach.post("/api/du_doan", json={"anh": anh, "mo_hinh": ["doan_lop_dong_nhat"]}).json()["ket_qua"][0]
    assert r["du_doan"] == int(np.bincount(TRANG_THAI.y[TRANG_THAI.idx_tr]).argmax())


@can_mo_hinh
def test_svd_tu_viet_cho_cung_du_doan_nhu_man_hinh_6(khach):
    anh, _ = anh_kiem_tra(5)
    a = khach.post("/api/du_doan", json={"anh": anh, "mo_hinh": ["svd_tung_lop"], "k": 20}).json()["ket_qua"][0]
    b = khach.post("/api/dung_lai", json={"anh": anh, "k": 20, "can_giua": False}).json()
    assert a["du_doan"] == b["du_doan"]


@can_mo_hinh
def test_knn_bat_lai_dung_nhan_cua_anh_huan_luyen(khach):
    i = TRANG_THAI.idx_tr[7]       # ảnh huấn luyện: láng giềng gần nhất là chính nó
    anh = np.rint(TRANG_THAI.X[i] * 255).astype(int).tolist()
    r = khach.post("/api/du_doan", json={"anh": anh, "mo_hinh": ["knn_784"]}).json()["ket_qua"][0]
    assert r["du_doan"] == int(TRANG_THAI.y[i]) and r["do_tin_cay"] == pytest.approx(1.0)


def test_du_doan_du_lieu_sai_bi_tu_choi(khach):
    ok = [0] * 784
    assert khach.post("/api/du_doan", json={"anh": [0] * 10, "mo_hinh": ["svd_tung_lop"]}).status_code == 422
    assert khach.post("/api/du_doan", json={"anh": ok, "mo_hinh": []}).status_code == 422
    assert khach.post("/api/du_doan", json={"anh": ok, "mo_hinh": ["khong_co"]}).status_code == 422
    assert khach.post("/api/du_doan", json={"anh": ok, "mo_hinh": ["svd_tung_lop"], "k": 500}).status_code == 422
    assert khach.post("/api/du_doan", json={"anh": [300] + [0] * 783, "mo_hinh": ["doan_lop_dong_nhat"]}).status_code in (422, 503)


# ---------- màn hình 3 ----------
def cho_xong(khach, toi_da=60):
    het = time.time() + toi_da
    while time.time() < het:
        d = khach.get("/api/train/status").json()
        if d["trang_thai"] != "dang_chay":
            return d
        time.sleep(0.2)
    raise AssertionError("việc huấn luyện không kết thúc trong thời hạn")


def test_huan_luyen_nen_chay_xong_va_ket_qua_hop_le(khach):
    cho_xong(khach)
    khach.post("/api/train", json={"mo_hinh": "svd_tung_lop", "k": 10, "so_mau": 400, "so_lan": 2}).json()
    d = cho_xong(khach)
    assert d["trang_thai"] == "xong" and d["tien_do"] == 1.0 and len(d["nhat_ky"]) >= 5
    kq = d["ket_qua"]
    cm = np.array(kq["ma_tran_nham_lan"])
    assert cm.shape == (10, 10) and cm.sum() == kq["so_lan"] * kq["so_anh_kiem_dinh"]
    assert len(kq["acc_tung_lan"]) == 2 and 0.0 <= kq["acc_tb"] <= 1.0 and kq["acc_tb"] == pytest.approx(np.trace(cm) / cm.sum())
    assert len(kq["theo_lop"]) == 10 and sum(r["so_mau"] for r in kq["theo_lop"]) == cm.sum()


@pytest.mark.parametrize("mo_hinh", ["pca_chung_tam_lop", "knn_784", "truncatedsvd_logreg"])
def test_moi_mo_hinh_huan_luyen_duoc(khach, mo_hinh):
    cho_xong(khach)
    khach.post("/api/train", json={"mo_hinh": mo_hinh, "k": 5, "so_mau": 300, "so_lan": 1})
    d = cho_xong(khach)
    assert d["trang_thai"] == "xong", d["buoc"]
    assert d["ket_qua"]["acc_tb"] >= 0.0


def test_k_duoc_gioi_han_boi_so_mau_it_nhat_cua_mot_lop(khach):
    cho_xong(khach)
    khach.post("/api/train", json={"mo_hinh": "svd_tung_lop", "k": 80, "so_mau": 100, "so_lan": 1})
    d = cho_xong(khach)
    assert d["trang_thai"] == "xong" and d["ket_qua"]["k_dung"] < 80   # mỗi chữ số chỉ có khoảng 10 ảnh


def test_khong_cho_chay_hai_viec_cung_luc_va_dung_duoc(khach):
    cho_xong(khach)
    r1 = khach.post("/api/train", json={"mo_hinh": "truncatedsvd_logreg", "k": 60, "so_mau": 5000, "so_lan": 5})
    assert r1.status_code == 200
    assert khach.post("/api/train", json={"mo_hinh": "svd_tung_lop"}).status_code == 409
    khach.post("/api/train/stop")
    d = cho_xong(khach)
    assert d["trang_thai"] in ("da_dung", "xong") and (d["trang_thai"] == "da_dung") == (d["ket_qua"] is None)


def test_tham_so_vuot_gioi_han_bi_tu_choi(khach):
    assert khach.post("/api/train", json={"so_mau": 5001}).status_code == 422
    assert khach.post("/api/train", json={"so_lan": 6}).status_code == 422
    assert khach.post("/api/train", json={"k": 81}).status_code == 422
    assert khach.post("/api/train", json={"mo_hinh": "khong_co"}).status_code == 422


def test_anh_kiem_tra_theo_chi_so_dung_thu_tu_mnist(khach):
    d = khach.get("/api/anh_kiem_tra_theo_chi_so?chi_so=0").json()
    j = int(TRANG_THAI.idx_te[0])
    assert d["chi_so"] == 0 and d["nhan"] == int(TRANG_THAI.y[j]) and len(d["anh"]) == 784
    assert khach.get("/api/anh_kiem_tra_theo_chi_so?chi_so=10000").status_code == 422
