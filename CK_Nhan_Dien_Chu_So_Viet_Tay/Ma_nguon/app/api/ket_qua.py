"""Màn hình 5: so sánh và kết quả. Đọc results/*.csv ĐÃ TÍNH SẴN, không tính lại.

GET /api/results       bảng trung bình ± độ lệch chuẩn và đường cong theo k
GET /api/results/csv   cùng bảng đó dạng CSV để tải về
"""
import csv
import io

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.trang_thai import GOC

router = APIRouter()

TEN = {
    "doan_lop_dong_nhat": "Đoán lớp đông nhất (baseline)",
    "pca_chung_tam_lop": "PCA chung + tâm lớp (tự viết)",
    "truncatedsvd_logreg": "TruncatedSVD + LogReg (scikit-learn)",
    "svd_tung_lop": "SVD cắt cụt từng lớp (tự viết)",
    "svd_tung_lop_k_rieng": "SVD từng lớp, k riêng theo năng lượng",
    "svd_tung_lop_k_chung_tuong_duong": "SVD từng lớp, k chung cùng ngân sách",
    "knn_784": "k-NN trên 784 chiều (scikit-learn)",
}
QUET_K = ("svd_tung_lop", "pca_chung_tam_lop")


def doc_ket_qua():
    q, b = GOC / "results" / "quet_k.csv", GOC / "results" / "baseline.csv"
    if not (q.exists() and b.exists()):
        raise HTTPException(status_code=404, detail="Chưa có results/quet_k.csv và results/baseline.csv. "
                                                    "Chạy `python experiments/chay.py --tat-ca`.")
    d = pd.concat([pd.read_csv(q), pd.read_csv(b)])
    d["cau_hinh"] = d["cau_hinh"].fillna("")
    return d


def trung_binh_sd(x, cot):
    return {"mean": float(x[cot].mean()), "std": float(x[cot].std(ddof=1)) if len(x) > 1 else 0.0}


def tong_hop(d):
    bang = []
    for (mo_hinh, cau_hinh), x in d.groupby(["mo_hinh", "cau_hinh"], sort=False):
        k = int(cau_hinh.split("=")[1]) if mo_hinh in QUET_K else None
        bang.append({"mo_hinh": mo_hinh, "ten": TEN.get(mo_hinh, mo_hinh), "cau_hinh": cau_hinh, "k": k,
                     "acc_kiem_dinh": trung_binh_sd(x, "acc_kiem_dinh"), "acc_kiem_tra": trung_binh_sd(x, "acc_kiem_tra"),
                     "t_huan_luyen_s": float(x.t_huan_luyen_s.median()), "ms_moi_mau": float(x.ms_moi_mau.median()),
                     "so_tham_so": int(x.so_tham_so.median()), "so_lan": int(len(x)), "chon_tren_kiem_dinh": False})
    for mo_hinh in QUET_K:   # k chọn trên tập KIỂM ĐỊNH, không phải tập kiểm tra
        ung = [r for r in bang if r["mo_hinh"] == mo_hinh]
        max(ung, key=lambda r: r["acc_kiem_dinh"]["mean"])["chon_tren_kiem_dinh"] = True
    duong_cong = {}
    for mo_hinh in QUET_K:
        dong = sorted((r for r in bang if r["mo_hinh"] == mo_hinh), key=lambda r: r["k"])
        duong_cong[mo_hinh] = {"ten": TEN[mo_hinh], "k": [r["k"] for r in dong],
                               "kiem_tra": {"mean": [r["acc_kiem_tra"]["mean"] for r in dong], "std": [r["acc_kiem_tra"]["std"] for r in dong]},
                               "kiem_dinh": {"mean": [r["acc_kiem_dinh"]["mean"] for r in dong], "std": [r["acc_kiem_dinh"]["std"] for r in dong]}}
    return {"so_lan_chay": int(d["lan_chay"].nunique()), "bang": bang, "duong_cong": duong_cong}


@router.get("/results")
def results():
    return tong_hop(doc_ket_qua())


@router.get("/results/csv")
def results_csv():
    t = tong_hop(doc_ket_qua())
    ra = io.StringIO()
    w = csv.writer(ra)
    w.writerow(["mo_hinh", "cau_hinh", "acc_kiem_dinh_tb", "acc_kiem_dinh_sd", "acc_kiem_tra_tb", "acc_kiem_tra_sd",
                "t_huan_luyen_s", "ms_moi_mau", "so_tham_so", "so_lan_chay", "chon_tren_kiem_dinh"])
    for r in t["bang"]:
        w.writerow([r["ten"], r["cau_hinh"], r["acc_kiem_dinh"]["mean"], r["acc_kiem_dinh"]["std"], r["acc_kiem_tra"]["mean"],
                    r["acc_kiem_tra"]["std"], r["t_huan_luyen_s"], r["ms_moi_mau"], r["so_tham_so"], r["so_lan"],
                    r["chon_tren_kiem_dinh"]])
    return Response(content="\ufeff" + ra.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="ket_qua_da10.csv"'})
