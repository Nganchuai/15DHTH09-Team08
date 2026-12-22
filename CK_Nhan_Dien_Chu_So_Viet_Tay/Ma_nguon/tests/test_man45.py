"""Kiểm thử màn hình 4 (giảm chiều) và 5 (so sánh). Cần: mô hình đã lưu, results/ đã có, httpx."""
import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.main import app
from app.trang_thai import TRANG_THAI, THU_MUC_MO_HINH, GOC

CO_MO_HINH = (THU_MUC_MO_HINH / "bo_phan_lop.npz").exists() and (THU_MUC_MO_HINH / "pca.npz").exists()
CO_KET_QUA = (GOC / "results" / "quet_k.csv").exists() and (GOC / "results" / "baseline.csv").exists()
can_mo_hinh = pytest.mark.skipif(not CO_MO_HINH, reason="chưa chạy experiments/luu_mo_hinh.py")
can_ket_qua = pytest.mark.skipif(not CO_KET_QUA, reason="chưa chạy experiments/chay.py --tat-ca")


@pytest.fixture(scope="module")
def khach():
    with TestClient(app) as c:
        yield c


# ---------- màn hình 5 ----------
@can_ket_qua
def test_results_co_bang_va_duong_cong_hop_le(khach):
    d = khach.get("/api/results").json()
    assert d["so_lan_chay"] >= 1 and len(d["bang"]) >= 10
    for r in d["bang"]:
        for khoa in ("acc_kiem_dinh", "acc_kiem_tra"):
            assert 0.0 <= r[khoa]["mean"] <= 1.0 and r[khoa]["std"] >= 0.0
    for mo_hinh in ("svd_tung_lop", "pca_chung_tam_lop"):
        assert sum(r["chon_tren_kiem_dinh"] for r in d["bang"] if r["mo_hinh"] == mo_hinh) == 1   # k chọn trên kiểm định
        dc = d["duong_cong"][mo_hinh]
        assert dc["k"] == sorted(dc["k"]) and len(dc["kiem_tra"]["mean"]) == len(dc["k"]) == len(dc["kiem_dinh"]["std"])


@can_ket_qua
def test_results_khop_voi_cac_file_csv_goc(khach):
    import pandas as pd
    q = pd.read_csv(GOC / "results" / "quet_k.csv")
    x = q[(q.mo_hinh == "svd_tung_lop") & (q.cau_hinh == "k=20")]
    r = [r for r in khach.get("/api/results").json()["bang"] if r["mo_hinh"] == "svd_tung_lop" and r["cau_hinh"] == "k=20"][0]
    assert abs(r["acc_kiem_tra"]["mean"] - x.acc_kiem_tra.mean()) < 1e-12
    assert abs(r["acc_kiem_tra"]["std"] - x.acc_kiem_tra.std(ddof=1)) < 1e-12 if len(x) > 1 else True


@can_ket_qua
def test_results_csv_tai_ve_duoc(khach):
    r = khach.get("/api/results/csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    dong = r.text.lstrip("\ufeff").splitlines()
    assert dong[0].startswith("mo_hinh,cau_hinh,acc_kiem_dinh_tb") and len(dong) >= 11


# ---------- màn hình 4 ----------
@can_mo_hinh
def test_phuong_sai_tich_luy_tang_dan_va_khop_k(khach):
    d = khach.get("/api/phuong_sai?k=20").json()
    t = np.array(d["pca_tich_luy"])
    assert np.all(np.diff(t) >= -1e-12) and t[-1] <= 1.0 + 1e-9
    assert abs(d["giu_pca"] - t[19]) < 1e-12 and abs(d["ti_so_nen"] - 784 / 20) < 1e-12
    assert khach.get("/api/phuong_sai?k=0").status_code == 422 and khach.get("/api/phuong_sai?k=81").status_code == 422


@can_mo_hinh
def test_phan_tan_co_3000_diem_can_bang_va_truc_hop_le(khach):
    d = khach.get("/api/pca?truc_x=1&truc_y=3").json()
    assert len(d["x"]) == len(d["y"]) == len(d["nhan"]) == 3000
    assert np.bincount(d["nhan"], minlength=10).tolist() == [300] * 10
    assert d["ty_le_x"] >= d["ty_le_y"] > 0          # thành phần 1 giữ nhiều phương sai hơn thành phần 3
    assert khach.get("/api/pca?truc_x=0").status_code == 422 and khach.get("/api/pca?truc_y=81").status_code == 422


@can_mo_hinh
def test_hieu_nang_do_truc_tiep_khop_do_chinh_xac_cua_man_hinh_6(khach):
    k = 10
    a = khach.get(f"/api/hieu_nang?k={k}").json()
    b = khach.post("/api/do_chinh_xac", json={"k_rieng": [k] * 10}).json()
    assert a["tap"] == "kiểm định" and abs(a["svd_tung_lop"] - b["acc"]) < 1e-12
    assert 0.0 <= a["pca_chung_tam_lop"] <= 1.0


@can_mo_hinh
def test_thanh_phan_top_trong_so_giam_dan_va_dung_chuan(khach):
    d = khach.get("/api/thanh_phan?nguon=pca&chi_so=2&top=10").json()
    v = np.array(d["v"])
    assert len(v) == 784 and abs(np.linalg.norm(v) - 1.0) < 1e-3
    tr = [abs(t["trong_so"]) for t in d["top"]]
    assert len(tr) == 10 and tr == sorted(tr, reverse=True) and tr[0] == pytest.approx(np.abs(v).max(), abs=1e-5)
    assert all(t["diem_anh"] == t["hang"] * 28 + t["cot"] for t in d["top"])
    assert khach.get("/api/thanh_phan?nguon=7&chi_so=1").status_code == 200
    assert khach.get("/api/thanh_phan?nguon=abc").status_code == 422


@can_mo_hinh
def test_pca_chung_tra_sai_so_dung_lai_khop_anh_dung_lai(khach):
    i = TRANG_THAI.idx_te[0]
    anh = np.rint(TRANG_THAI.X[i] * 255).astype(int).tolist()
    d = khach.post("/api/dung_lai", json={"anh": anh, "k": 15, "che_do": "pca_chung", "can_giua": False}).json()
    sai_so = np.linalg.norm((np.array(d["anh_vao"]) - np.array(d["anh_pca_chung"])) / 255.0)
    assert abs(sai_so - d["sai_so_pca_chung"]) < 0.15   # chỉ lệch do làm tròn về số nguyên 0-255 và cắt về [0, 1]
