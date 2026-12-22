"""Màn hình 3: huấn luyện cấu hình NHỎ chạy nền, hỏi trạng thái định kỳ, có nút dừng.

POST /api/train          bắt đầu một việc chạy nền (mẫu con tối đa 5.000 ảnh, tối đa 5 lần chạy)
GET  /api/train/status   tiến độ, nhật ký, kết quả khi xong
POST /api/train/stop     yêu cầu dừng

Mô hình đầy đủ (54.000 ảnh) đã được huấn luyện NGOẠI TUYẾN bằng experiments/chay.py; màn hình này
chỉ để người xem tự quan sát tham số ảnh hưởng thế nào, và không bao giờ chặn một request HTTP.
"""
import threading
import time
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.trang_thai import TRANG_THAI, K_TOI_DA
from experiments import cau_hinh as ch
from experiments.chay import ma_tran_nham_lan, pca_tam_lop_tu_pca
from models.baseline import KNNGoc, SVDHoiQuy
from models.giam_chieu import PCATuViet
from models.khong_gian_con import PhanLopKhongGianCon, co_so_lop

router = APIRouter()
SO_ANH_KIEM_DINH = 2000
KHOA = threading.Lock()
DUNG = threading.Event()
TRANG_THAI_JOB = {"id": 0, "trang_thai": "rong", "tien_do": 0.0, "buoc": "", "nhat_ky": [], "ket_qua": None,
                  "tham_so": None, "bat_dau": None, "thoi_gian_s": 0.0}


class DungJob(Exception):
    pass


class YeuCauHuanLuyen(BaseModel):
    mo_hinh: Literal["svd_tung_lop", "pca_chung_tam_lop", "truncatedsvd_logreg", "knn_784"] = "svd_tung_lop"
    k: int = Field(20, ge=1, le=K_TOI_DA)
    so_mau: int = Field(3000, ge=100, le=5000)
    so_lan: int = Field(3, ge=1, le=5)
    hat_giong: int = Field(ch.HAT_GIONG, ge=0)


def chi_so_theo_lop(cm):
    """Precision, recall, F1 và số mẫu của từng chữ số, tính từ ma trận nhầm lẫn (hàng = thật, cột = đoán)."""
    cm = np.asarray(cm, dtype=np.float64)
    kq = []
    for c in range(cm.shape[0]):
        tp, du_doan, that = cm[c, c], cm[:, c].sum(), cm[c, :].sum()
        p = tp / du_doan if du_doan else 0.0
        r = tp / that if that else 0.0
        kq.append({"chu_so": c, "precision": float(p), "recall": float(r),
                   "f1": float(2 * p * r / (p + r)) if p + r else 0.0, "so_mau": int(that)})
    return kq


def dat(**kw):
    with KHOA:
        TRANG_THAI_JOB.update(kw)


def ghi_log(noi_dung):
    with KHOA:
        t = time.perf_counter() - TRANG_THAI_JOB["bat_dau"]
        TRANG_THAI_JOB["nhat_ky"].append(f"[{t:5.1f} s] {noi_dung}")


def kiem_dung():
    if DUNG.is_set():
        raise DungJob()


def lay_mau_con(rng, so_mau):
    """Mẫu con PHÂN TẦNG từ tập huấn luyện (không bao giờ lấy từ kiểm định hay kiểm tra)."""
    tr, y = TRANG_THAI.idx_tr, TRANG_THAI.y
    chon = []
    for c in range(10):
        pool = tr[y[tr] == c]
        n = max(2, int(round(so_mau * len(pool) / len(tr))))
        chon.append(rng.choice(pool, min(n, len(pool)), replace=False))
    return np.concatenate(chon)


def huan_luyen_mot_lan(p, Xs, ys, tien):
    """Trả về (mô hình, k thực dùng). `tien(f, buoc)` báo tiến độ trong lần chạy này, f từ 0 đến 1."""
    n_min = int(np.bincount(ys, minlength=10).min())
    if p.mo_hinh == "svd_tung_lop":
        k = max(1, min(p.k, n_min))
        V, s = [], []
        for c in range(10):
            kiem_dung()
            v, sv = co_so_lop(Xs[ys == c], k)
            V.append(v)
            s.append(sv)
            tien((c + 1) / 10, f"SVD cắt cụt chữ số {c} ({int((ys == c).sum())} ảnh, k = {k})")
        m = PhanLopKhongGianCon(k_toi_da=k)
        m.V_, m.s_, m.mu_ = V, s, [np.zeros(784)] * 10
        return m.dat_k(k), k
    k = max(1, min(p.k, len(Xs) - 1))
    if p.mo_hinh == "pca_chung_tam_lop":
        tien(0.2, f"Khớp PCA chung trên {len(Xs)} ảnh (SVD của ma trận đã trừ trung bình)")
        pca = PCATuViet().fit(Xs)
        kiem_dung()
        tien(0.8, "Tính tâm lớp trong không gian PCA")
        return pca_tam_lop_tu_pca(pca, k, Xs, ys), k
    if p.mo_hinh == "truncatedsvd_logreg":
        tien(0.2, f"Huấn luyện TruncatedSVD (k = {k}) và hồi quy logistic (scikit-learn)")
        return SVDHoiQuy(k, ch.LOGREG_C).fit(Xs, ys), k
    tien(0.5, "k-NN: lưu lại tập huấn luyện (không có bước huấn luyện thật sự)")
    return KNNGoc(ch.KNN_SO_LANG_GIENG).fit(Xs, ys), 0


def chay_job(p):
    X, y = TRANG_THAI.X, TRANG_THAI.y
    cm = np.zeros((10, 10), dtype=np.int64)
    acc, t_huan_luyen, ms_mau = [], [], []
    try:
        for lan in range(p.so_lan):
            dau, cuoi = lan / p.so_lan, (lan + 1) / p.so_lan

            def tien(f, buoc, a=dau, b=cuoi):
                dat(tien_do=a + (b - a) * f, buoc=buoc)

            kiem_dung()
            hat = p.hat_giong + lan
            rng = np.random.default_rng(hat)
            chon = lay_mau_con(rng, p.so_mau)
            val = rng.choice(TRANG_THAI.idx_val, min(SO_ANH_KIEM_DINH, len(TRANG_THAI.idx_val)), replace=False)
            Xs, ys, Xv, yv = X[chon], y[chon], X[val], y[val]
            ghi_log(f"Lần {lan + 1}/{p.so_lan}: {len(chon)} ảnh huấn luyện (phân tầng), {len(val)} ảnh kiểm định, hạt giống {hat}")
            tien(0.05, f"Lần {lan + 1}/{p.so_lan}: lấy mẫu con")

            t0 = time.perf_counter()
            m, k = huan_luyen_mot_lan(p, Xs, ys, lambda f, b: tien(0.05 + 0.45 * f, b))
            t_huan_luyen.append(time.perf_counter() - t0)
            ghi_log(f"  huấn luyện xong sau {t_huan_luyen[-1]:.2f} s" + (f" (k thực dùng = {k})" if k else ""))

            t0 = time.perf_counter()
            pred = np.empty(len(Xv), dtype=int)
            for a in range(0, len(Xv), 250):
                kiem_dung()
                pred[a:a + 250] = m.du_doan(Xv[a:a + 250])
                tien(0.5 + 0.45 * min(a + 250, len(Xv)) / len(Xv), f"Lần {lan + 1}/{p.so_lan}: dự đoán {min(a + 250, len(Xv))}/{len(Xv)} ảnh kiểm định")
            ms_mau.append((time.perf_counter() - t0) / len(Xv) * 1000)
            acc.append(float((pred == yv).mean()))
            cm += ma_tran_nham_lan(yv, pred)
            ghi_log(f"  độ chính xác trên tập kiểm định: {acc[-1] * 100:.2f}%")
            tien(1.0, f"Lần {lan + 1}/{p.so_lan}: xong")
        ket_qua = {"mo_hinh": p.mo_hinh, "k_dung": k, "so_mau": int(len(chon)), "so_lan": p.so_lan, "so_anh_kiem_dinh": int(len(yv)),
                   "acc_tung_lan": acc, "acc_tb": float(np.mean(acc)), "acc_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else 0.0,
                   "t_huan_luyen_s_tb": float(np.mean(t_huan_luyen)), "ms_moi_mau_tb": float(np.mean(ms_mau)),
                   "ma_tran_nham_lan": cm.tolist(), "theo_lop": chi_so_theo_lop(cm)}
        dat(trang_thai="xong", tien_do=1.0, buoc="Hoàn tất", ket_qua=ket_qua)
        ghi_log(f"Hoàn tất: độ chính xác {ket_qua['acc_tb'] * 100:.2f}% ± {ket_qua['acc_sd'] * 100:.2f}%")
    except DungJob:
        dat(trang_thai="da_dung", buoc="Đã dừng theo yêu cầu")
        ghi_log("Đã dừng theo yêu cầu của người dùng.")
    except Exception as loi:   # báo lỗi lên giao diện thay vì làm chết luồng im lặng
        dat(trang_thai="loi", buoc=f"Lỗi: {loi}")
        ghi_log(f"LỖI: {type(loi).__name__}: {loi}")
    finally:
        with KHOA:
            TRANG_THAI_JOB["thoi_gian_s"] = time.perf_counter() - TRANG_THAI_JOB["bat_dau"]


@router.post("/train")
def bat_dau(yc: YeuCauHuanLuyen):
    with KHOA:
        if TRANG_THAI_JOB["trang_thai"] == "dang_chay":
            raise HTTPException(status_code=409, detail="Đang có một lần huấn luyện chạy. Hãy đợi xong hoặc bấm Dừng.")
        DUNG.clear()
        TRANG_THAI_JOB.update(id=TRANG_THAI_JOB["id"] + 1, trang_thai="dang_chay", tien_do=0.0, buoc="Bắt đầu", nhat_ky=[],
                              ket_qua=None, tham_so=yc.model_dump() if hasattr(yc, "model_dump") else yc.dict(),
                              bat_dau=time.perf_counter(), thoi_gian_s=0.0)
        ma = TRANG_THAI_JOB["id"]
    ghi_log(f"Bắt đầu: {yc.mo_hinh}, k = {yc.k}, {yc.so_mau} ảnh huấn luyện, {yc.so_lan} lần chạy")
    threading.Thread(target=chay_job, args=(yc,), daemon=True).start()
    return {"id": ma}


@router.get("/train/status")
def trang_thai():
    with KHOA:
        d = dict(TRANG_THAI_JOB)
        d["nhat_ky"] = list(d["nhat_ky"])[-80:]
        if d["trang_thai"] == "dang_chay":
            d["thoi_gian_s"] = time.perf_counter() - d["bat_dau"]
        d.pop("bat_dau")
        return d


@router.post("/train/stop")
def dung():
    DUNG.set()
    return {"da_gui_yeu_cau_dung": True}
