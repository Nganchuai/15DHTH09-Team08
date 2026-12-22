"""Kiểm thử API của ứng dụng (màn hình 1). Cần: pip install httpx"""
import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.main import app
from app.trang_thai import TRANG_THAI


@pytest.fixture(scope="module")
def khach():
    with TestClient(app) as c:  # chạy cả bước nạp dữ liệu khi khởi động
        yield c


def test_thong_ke_khop_du_lieu_that(khach):
    tk = khach.get("/api/thong_ke").json()
    assert tk["so_dong"] == 70000 and tk["so_cot"] == 784 and tk["so_lop"] == 10
    assert tk["chia"] == {"huan_luyen": 54000, "kiem_dinh": 6000, "kiem_tra": 10000}
    assert sum(tk["phan_bo_lop"]["huan_luyen"]) == 54000
    assert sum(tk["phan_bo_lop"]["kiem_tra"]) == 10000
    assert tk["o_khuyet"] == 0


def test_mau_that_du_784_gia_tri_nhan_dung_va_chi_tu_tap_huan_luyen(khach):
    d = khach.get("/api/mau?so_luong=10").json()
    assert len(d["mau"]) == 10
    tap_huan_luyen = set(TRANG_THAI.idx_tr.tolist())
    for m in d["mau"]:
        assert len(m["anh"]) == 784 and min(m["anh"]) >= 0 and max(m["anh"]) <= 255
        assert m["nhan"] == int(TRANG_THAI.y[m["chi_so"]])
        assert m["chi_so"] in tap_huan_luyen
        assert np.array_equal(m["anh"], np.rint(TRANG_THAI.X[m["chi_so"]] * 255))


def test_mau_cung_hat_cho_cung_ket_qua_va_khac_hat_cho_mau_khac(khach):
    a = khach.get("/api/mau?hat=1").json()["mau"]
    b = khach.get("/api/mau?hat=1").json()["mau"]
    c = khach.get("/api/mau?hat=2").json()["mau"]
    assert [m["chi_so"] for m in a] == [m["chi_so"] for m in b]
    assert [m["chi_so"] for m in a] != [m["chi_so"] for m in c]


def test_so_mau_toi_thieu_la_5(khach):
    assert khach.get("/api/mau?so_luong=3").status_code == 422
    assert len(khach.get("/api/mau?so_luong=5").json()["mau"]) == 5
