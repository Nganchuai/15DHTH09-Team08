"""Màn hình 1: kiểm kê dữ liệu và mẫu thật. GET /api/thong_ke, GET /api/mau"""
from typing import Optional

import numpy as np
from fastapi import APIRouter, Query

from app.trang_thai import TRANG_THAI
from experiments import cau_hinh as ch

router = APIRouter()


@router.get("/thong_ke")
def thong_ke():
    """Bảng kiểm kê tính từ dữ liệu thật lúc khởi động."""
    return TRANG_THAI.thong_ke


@router.get("/mau")
def lay_mau(so_luong: int = Query(10, ge=5, le=20), hat: Optional[int] = None):
    """Mẫu THẬT từ tập huấn luyện: đủ 784 giá trị điểm ảnh (nguyên 0-255) và nhãn đúng.
    Mặc định mỗi chữ số một mẫu; đổi `hat` để lấy mẫu khác."""
    rng = np.random.default_rng(ch.HAT_GIONG if hat is None else hat)
    chu_so = list(rng.permutation(10)) + list(rng.integers(0, 10, max(0, so_luong - 10)))
    ket_qua = []
    for c in chu_so[:so_luong]:
        ung_vien = TRANG_THAI.idx_tr[TRANG_THAI.y[TRANG_THAI.idx_tr] == c]
        i = int(rng.choice(ung_vien))
        anh = np.rint(TRANG_THAI.X[i] * 255).astype(int).tolist()
        ket_qua.append({"chi_so": i, "nhan": int(TRANG_THAI.y[i]), "anh": anh})
    return {"tap": "huấn luyện", "mau": ket_qua}
