"""Màn hình 4: phân tích giảm chiều (CLO1).

GET /api/pca         điểm 2D (hai thành phần chọn tuỳ ý) của mẫu phân tầng, kèm nhãn
GET /api/phuong_sai  phương sai tích luỹ của PCA chung và năng lượng tích luỹ từng chữ số, tại k
GET /api/hieu_nang   độ chính xác đo TRỰC TIẾP trên tập kiểm định tại đúng k
GET /api/thanh_phan  một thành phần chính (hoặc véc-tơ kỳ dị của một chữ số) và trọng số điểm ảnh lớn nhất
"""
import threading
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.api.dung_lai import lay_mo_hinh
from app.trang_thai import TRANG_THAI, K_TOI_DA, GOC
from experiments import cau_hinh as ch

router = APIRouter()
_khoa = threading.Lock()
_nho = {"mau": None, "pho": "chua_doc", "hieu_nang": {}}
SO_MOI_CHU_SO = 300   # 3.000 điểm: đủ để thấy cấu trúc mà trình duyệt không bị treo


def mau_phan_tan(mh):
    with _khoa:
        if _nho["mau"] is None:
            rng = np.random.default_rng(ch.HAT_GIONG)
            tr, y = TRANG_THAI.idx_tr, TRANG_THAI.y
            chon = np.concatenate([rng.choice(tr[y[tr] == c], SO_MOI_CHU_SO, replace=False) for c in range(10)])
            _nho["mau"] = (mh.pca.transform(TRANG_THAI.X[chon]), y[chon])
        return _nho["mau"]


def nang_luong_lop():
    """Năng lượng tích luỹ từng chữ số (lần chạy 0), đọc từ results/pho_ky_di.csv nếu có."""
    with _khoa:
        if isinstance(_nho["pho"], str):
            duong_dan = GOC / "results" / "pho_ky_di.csv"
            if duong_dan.exists():
                p = pd.read_csv(duong_dan)
                _nho["pho"] = [p[p.chu_so == c].sort_values("chi_so").nang_luong_tich_luy.to_numpy()[:100] for c in range(10)]
            else:
                _nho["pho"] = None
        return _nho["pho"]


@router.get("/pca")
def pca(truc_x: int = Query(1, ge=1, le=K_TOI_DA), truc_y: int = Query(2, ge=1, le=K_TOI_DA)):
    mh = lay_mo_hinh()
    Z, y = mau_phan_tan(mh)
    return {"truc_x": truc_x, "truc_y": truc_y,
            "ty_le_x": float(mh.pca.ty_le_phuong_sai_[truc_x - 1]), "ty_le_y": float(mh.pca.ty_le_phuong_sai_[truc_y - 1]),
            "x": np.round(Z[:, truc_x - 1], 4).tolist(), "y": np.round(Z[:, truc_y - 1], 4).tolist(), "nhan": y.tolist()}


@router.get("/phuong_sai")
def phuong_sai(k: int = Query(20, ge=1, le=K_TOI_DA)):
    mh = lay_mo_hinh()
    tich_luy = np.cumsum(mh.pca.ty_le_phuong_sai_)
    nl = nang_luong_lop()
    return {"k": k, "pca_tich_luy": tich_luy[:100].tolist(), "giu_pca": float(tich_luy[k - 1]),
            "nang_luong_lop": None if nl is None else [v.tolist() for v in nl],
            "giu_lop": None if nl is None else [float(v[k - 1]) for v in nl],
            "ti_so_nen": 784 / k}


@router.get("/hieu_nang")
def hieu_nang(k: int = Query(20, ge=1, le=K_TOI_DA)):
    """Độ chính xác trên tập KIỂM ĐỊNH (lần chạy 0) tại đúng k, cho cả hai cách tiếp cận."""
    mh = lay_mo_hinh()
    if k not in _nho["hieu_nang"]:
        Xv, yv = TRANG_THAI.X[TRANG_THAI.idx_val], TRANG_THAI.y[TRANG_THAI.idx_val]
        _nho["hieu_nang"][k] = {
            "svd_tung_lop": float((mh.svd_voi_k(k).du_doan(Xv) == yv).mean()),
            "pca_chung_tam_lop": float((mh.pca_tam_lop_voi_k(k).du_doan(Xv) == yv).mean()),
        }
    return {"k": k, "tap": "kiểm định", "so_anh": int(len(TRANG_THAI.idx_val)), **_nho["hieu_nang"][k]}


@router.get("/thanh_phan")
def thanh_phan(nguon: str = Query("pca", pattern=r"^(pca|[0-9])$"), chi_so: int = Query(1, ge=1, le=K_TOI_DA),
               top: int = Query(10, ge=1, le=50)):
    mh = lay_mo_hinh()
    v = mh.pca.Vt_[chi_so - 1] if nguon == "pca" else mh.svd.V_[int(nguon)][chi_so - 1]
    thu_tu = np.argsort(-np.abs(v))[:top]
    return {"nguon": nguon, "chi_so": chi_so, "v": np.round(v, 5).tolist(),
            "ty_le_phuong_sai": float(mh.pca.ty_le_phuong_sai_[chi_so - 1]) if nguon == "pca" else None,
            "top": [{"diem_anh": int(i), "hang": int(i // 28), "cot": int(i % 28), "trong_so": float(v[i])} for i in thu_tu]}
