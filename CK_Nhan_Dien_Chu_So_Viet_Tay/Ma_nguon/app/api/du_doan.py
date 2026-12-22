"""Màn hình 2: thử mô hình trực tiếp. POST /api/du_doan"""
import time
from typing import List, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.dung_lai import lay_mo_hinh
from app.trang_thai import TRANG_THAI, K_TOI_DA, K_THAM_CHIEU
from app.xu_ly_anh import can_giua_theo_khoi_tam

router = APIRouter()
TAU = 0.5   # nhiệt độ của softmax(-khoảng cách / TAU) cho hai mô hình dựa trên khoảng cách

MO_HINH = {
    "doan_lop_dong_nhat": ("Đoán lớp đông nhất", "Baseline"),
    "knn_784": ("k-NN trên 784 chiều (n = 1)", "Baseline mạnh (scikit-learn)"),
    "svd_tung_lop": ("SVD cắt cụt từng lớp", "Mô hình tự viết"),
    "truncatedsvd_logreg": ("TruncatedSVD + LogReg", "Mô hình scikit-learn"),
    "pca_chung_tam_lop": ("PCA chung + tâm lớp", "Mô hình sau giảm chiều (tự viết)"),
}


def softmax_am(khoang_cach, tau=TAU):
    """Điểm tin cậy tương đối: khoảng cách nhỏ nhất được điểm cao nhất. Chưa hiệu chỉnh thành xác suất."""
    z = -(khoang_cach - khoang_cach.min()) / tau
    e = np.exp(z)
    return e / e.sum()


class YeuCauDuDoan(BaseModel):
    anh: List[float] = Field(..., min_length=784, max_length=784)   # 784 điểm ảnh, 0-255
    mo_hinh: List[Literal["doan_lop_dong_nhat", "knn_784", "svd_tung_lop", "truncatedsvd_logreg", "pca_chung_tam_lop"]] = Field(..., min_length=1)
    k: int = Field(K_THAM_CHIEU, ge=1, le=K_TOI_DA)
    can_giua: bool = False


def du_doan_mot_mo_hinh(ten, X, k, mh):
    if ten == "doan_lop_dong_nhat":
        return np.asarray(mh.uu_tien), "Luôn đoán lớp chiếm nhiều nhất trong tập huấn luyện; \"xác suất\" ở đây chỉ là tần suất của lớp."
    if ten == "knn_784":
        knn = TRANG_THAI.knn.mh_
        xs = knn.predict_proba(X)[0]
        khoang_cach = float(knn.kneighbors(X, n_neighbors=1)[0][0, 0])
        return xs, f"Với 1 láng giềng, phiếu bầu chỉ có 0 hoặc 1. Láng giềng gần nhất cách {khoang_cach:.2f}."
    if ten == "svd_tung_lop":
        sai_so = mh.svd_voi_k(k).sai_so(X)[0]
        return softmax_am(sai_so), f"Điểm tin cậy = softmax(-sai số dựng lại / {TAU}); sai số nhỏ nhất {sai_so.min():.2f}."
    if ten == "truncatedsvd_logreg":
        svd, lr = mh.logreg
        return lr.predict_proba(svd.transform(X.astype(np.float32)))[0], "Xác suất của hồi quy logistic trên 200 thành phần TruncatedSVD."
    m = mh.pca_tam_lop_voi_k(k)   # pca_chung_tam_lop
    khoang_cach = np.linalg.norm(m.pca_.transform(X) - m.tam_, axis=1)
    return softmax_am(khoang_cach), f"Điểm tin cậy = softmax(-khoảng cách tới tâm lớp / {TAU}); gần nhất {khoang_cach.min():.2f}."


@router.post("/du_doan")
def du_doan(yc: YeuCauDuDoan):
    mh = lay_mo_hinh()
    x = np.asarray(yc.anh, dtype=np.float64)
    if x.min() < -1e-9 or x.max() > 255 + 1e-9:
        raise HTTPException(status_code=422, detail="Giá trị điểm ảnh phải nằm trong khoảng 0 đến 255.")
    x = x / 255.0
    if yc.can_giua:
        x = can_giua_theo_khoi_tam(x)
    X = x[None, :]
    if "knn_784" in yc.mo_hinh:
        TRANG_THAI.knn   # nạp trước để thời gian suy luận không tính cả bước khớp lần đầu
    ket_qua = []
    for ten in yc.mo_hinh:
        t0 = time.perf_counter()
        xs, ghi_chu = du_doan_mot_mo_hinh(ten, X, yc.k, mh)
        ms = (time.perf_counter() - t0) * 1000
        xs = np.asarray(xs, dtype=np.float64)
        ket_qua.append({"mo_hinh": ten, "ten": MO_HINH[ten][0], "nhom": MO_HINH[ten][1], "du_doan": int(xs.argmax()),
                        "xac_suat": xs.tolist(), "do_tin_cay": float(xs.max()), "thoi_gian_ms": ms, "ghi_chu": ghi_chu})
    return {"k": yc.k, "ket_qua": ket_qua}
