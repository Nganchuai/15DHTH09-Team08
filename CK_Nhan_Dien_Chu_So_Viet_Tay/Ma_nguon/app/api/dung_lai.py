"""Màn hình 6: vẽ chữ số và mười ảnh dựng lại.

POST /api/dung_lai       chiếu ảnh lên mười không gian con (hoặc PCA chung + tâm lớp)
POST /api/do_chinh_xac   độ chính xác trên tập KIỂM ĐỊNH theo vector k người dùng đặt
GET  /api/anh_kiem_tra   một ảnh thật của tập kiểm tra
GET  /api/vec_ky_di      sáu véc-tơ kỳ dị đầu của một chữ số
GET  /api/pho_ky_di      phổ giá trị kỳ dị của mười chữ số
GET  /api/k_rieng        k riêng từng chữ số theo tiêu chí 90% năng lượng (kết quả thí nghiệm)
"""
import csv
import time
from typing import List, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.trang_thai import TRANG_THAI, K_TOI_DA, K_THAM_CHIEU, GOC
from app.xu_ly_anh import can_giua_theo_khoi_tam
from experiments import cau_hinh as ch

router = APIRouter()


def lay_mo_hinh():
    try:
        return TRANG_THAI.mo_hinh
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Chưa có mô hình đã huấn luyện. Chạy `python experiments/luu_mo_hinh.py` "
                                                    "rồi khởi động lại ứng dụng.")


def kiem_tra_k(k_rieng):
    if len(k_rieng) != 10 or min(k_rieng) < 1 or max(k_rieng) > K_TOI_DA:
        raise HTTPException(status_code=422, detail=f"k_rieng phải gồm 10 số nguyên từ 1 đến {K_TOI_DA}.")
    return np.array(k_rieng, dtype=int)


def ve_anh(v):
    """Mảng giá trị 0-1 -> danh sách số nguyên 0-255 để gửi về trình duyệt."""
    return np.rint(np.clip(v, 0.0, 1.0) * 255).astype(int).tolist()


class YeuCauDungLai(BaseModel):
    anh: List[float] = Field(..., min_length=784, max_length=784)   # 784 điểm ảnh, 0-255, nét chữ có giá trị cao
    che_do: Literal["svd_tung_lop", "pca_chung"] = "svd_tung_lop"
    k: Optional[int] = Field(None, ge=1, le=K_TOI_DA)
    k_rieng: Optional[List[int]] = None
    can_giua: bool = True


@router.post("/dung_lai")
def dung_lai(yc: YeuCauDungLai):
    mh = lay_mo_hinh()
    x = np.clip(np.asarray(yc.anh, dtype=np.float64) / 255.0, 0.0, 1.0)
    if yc.can_giua:
        x = can_giua_theo_khoi_tam(x)
    X = x[None, :]
    t0 = time.perf_counter()

    if yc.che_do == "svd_tung_lop":
        k = kiem_tra_k(yc.k_rieng) if yc.k_rieng else np.full(10, yc.k or K_THAM_CHIEU)
        m = mh.svd_voi_k(k)
        sai_so = m.sai_so(X)[0]
        anh_dung_lai = [ve_anh(m.dung_lai(X, c)[0]) for c in range(10)]
        extra = {}
    else:  # PCA chung + tâm lớp gần nhất: mười "ảnh" là tâm lớp dựng lại từ k thành phần chung
        k = np.full(10, yc.k or K_THAM_CHIEU)
        m = mh.pca_tam_lop_voi_k(int(k[0]))
        Z = m.pca_.transform(X)
        sai_so = np.linalg.norm(Z - m.tam_, axis=1)
        anh_dung_lai = [ve_anh(a) for a in m.pca_.inverse_transform(m.tam_)]
        recon = m.pca_.inverse_transform(Z)[0]
        extra = {"anh_pca_chung": ve_anh(recon), "sai_so_pca_chung": float(np.linalg.norm(x - recon))}

    return {"che_do": yc.che_do, "k": k.tolist(), "sai_so": sai_so.tolist(), "du_doan": int(sai_so.argmin()),
            "anh_dung_lai": anh_dung_lai, "anh_vao": ve_anh(x),
            "thoi_gian_ms": (time.perf_counter() - t0) * 1000, **extra}


class YeuCauDoChinhXac(BaseModel):
    k_rieng: List[int]


@router.post("/do_chinh_xac")
def do_chinh_xac(yc: YeuCauDoChinhXac):
    """Độ chính xác trên tập KIỂM ĐỊNH (6.000 ảnh), không dùng tập kiểm tra để chọn k."""
    mh = lay_mo_hinh()
    k = kiem_tra_k(yc.k_rieng)
    Xv, yv = TRANG_THAI.X[TRANG_THAI.idx_val], TRANG_THAI.y[TRANG_THAI.idx_val]
    t0 = time.perf_counter()
    m = mh.svd_voi_k(k)
    dung = m.du_doan(Xv) == yv
    dung_tc, tham_so_tc = mh.acc_tham_chieu(Xv, yv)
    return {
        "tap": "kiểm định", "so_anh": int(len(yv)), "k": k.tolist(), "k_tham_chieu": K_THAM_CHIEU,
        "acc": float(dung.mean()), "acc_tham_chieu": float(dung_tc.mean()),
        "acc_tung_chu_so": [float(dung[yv == c].mean()) for c in range(10)],
        "acc_tung_chu_so_tham_chieu": [float(dung_tc[yv == c].mean()) for c in range(10)],
        "so_tham_so": m.so_tham_so(), "so_tham_so_tham_chieu": int(tham_so_tc),
        "thoi_gian_ms": (time.perf_counter() - t0) * 1000,
    }


@router.get("/anh_kiem_tra")
def anh_kiem_tra(chu_so: Optional[int] = Query(None, ge=0, le=9), hat: Optional[int] = None):
    """Một ảnh THẬT của tập kiểm tra (chữ số cho trước, hoặc ngẫu nhiên)."""
    rng = np.random.default_rng(hat) if hat is not None else np.random.default_rng()
    c = int(rng.integers(0, 10)) if chu_so is None else chu_so
    ung_vien = TRANG_THAI.idx_te[TRANG_THAI.y[TRANG_THAI.idx_te] == c]
    i = int(rng.choice(ung_vien))
    return {"tap": "kiểm tra", "chi_so": i, "nhan": int(TRANG_THAI.y[i]),
            "anh": np.rint(TRANG_THAI.X[i] * 255).astype(int).tolist()}


@router.get("/anh_kiem_tra_theo_chi_so")
def anh_kiem_tra_theo_chi_so(chi_so: int = Query(..., ge=0, le=9999)):
    """Ảnh thứ `chi_so` (0 đến 9999) của tập kiểm tra theo đúng thứ tự của MNIST."""
    i = int(TRANG_THAI.idx_te[chi_so])
    return {"tap": "kiểm tra", "chi_so": chi_so, "nhan": int(TRANG_THAI.y[i]),
            "anh": np.rint(TRANG_THAI.X[i] * 255).astype(int).tolist()}


@router.get("/vec_ky_di")
def vec_ky_di(chu_so: int = Query(..., ge=0, le=9), so_luong: int = Query(6, ge=1, le=10)):
    mh = lay_mo_hinh()
    return {"chu_so": chu_so, "v": np.round(mh.svd.V_[chu_so][:so_luong], 5).tolist(),
            "gia_tri_ky_di": mh.pho_ky_di[chu_so][:so_luong].tolist()}


@router.get("/pho_ky_di")
def pho_ky_di():
    mh = lay_mo_hinh()
    return {"k_toi_da": K_TOI_DA, "gia_tri_ky_di": mh.pho_ky_di.tolist()}


@router.get("/k_rieng")
def k_rieng():
    duong_dan = GOC / "results" / "k_toi_uu_rieng.csv"
    if not duong_dan.exists():
        raise HTTPException(status_code=404, detail="Chưa có results/k_toi_uu_rieng.csv. Chạy `python experiments/chay.py --tat-ca`.")
    gop = {c: [] for c in range(10)}
    with open(duong_dan, newline="", encoding="utf-8") as f:
        for h in csv.DictReader(f):
            gop[int(h["chu_so"])].append(int(h["k_rieng"]))
    return {"k": [int(round(float(np.mean(gop[c])))) for c in range(10)],
            "tieu_chi": f"k nhỏ nhất giữ {int(ch.NGUONG_NANG_LUONG * 100)}% năng lượng của lớp, trung bình các lần chạy"}
