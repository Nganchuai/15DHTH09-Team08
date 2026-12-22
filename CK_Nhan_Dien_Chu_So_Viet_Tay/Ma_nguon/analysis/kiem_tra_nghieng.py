"""Kiểm tra giả thuyết "chữ số bị tách làm hai cụm vì nghiêng khác nhau" TRỰC TIẾP trên từng ảnh.

Phép đo trên ảnh tâm cụm có điểm yếu: cụm còn chứa chữ số khác (ví dụ cụm 2 có 14% chữ số 5)
nên độ nghiêng của tâm cụm bị trộn. Ở đây ta đo độ nghiêng của TỪNG ảnh chữ số rồi mới
gộp theo cụm, nên chỉ còn ảnh của chính chữ số đó.

Dựng lại đúng lần chạy 0 của experiments/phan_tich.py (cùng chia dữ liệu, cùng hạt giống).

  python analysis/kiem_tra_nghieng.py
"""
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np

from experiments import cau_hinh as ch
from data.tien_xu_ly import chuan_bi_du_lieu
from models.giam_chieu import PCATuViet
from models.gom_cum import KMeansTuViet

YY, XX = np.mgrid[0:28, 0:28]


def thong_ke_hinh(X):
    """Với mỗi ảnh: góc lệch so với thẳng đứng (độ; âm = nghiêng phải '/'),
    độ rộng (độ lệch chuẩn theo cột, px) và độ cao (độ lệch chuẩn theo hàng, px)."""
    im = X.reshape(-1, 28, 28).astype(np.float64)
    m = im.sum(axis=(1, 2))
    cx = (im * XX).sum(axis=(1, 2)) / m
    cy = (im * YY).sum(axis=(1, 2)) / m
    dx, dy = XX[None] - cx[:, None, None], YY[None] - cy[:, None, None]
    mu20 = (im * dx ** 2).sum(axis=(1, 2)) / m
    mu02 = (im * dy ** 2).sum(axis=(1, 2)) / m
    mu11 = (im * dx * dy).sum(axis=(1, 2)) / m
    return np.degrees(np.arctan(mu11 / mu02)), np.sqrt(mu20), np.sqrt(mu02)


if __name__ == "__main__":
    d = chuan_bi_du_lieu(ch.HAT_GIONG)
    X_tr, y_tr = d["X_tr"], d["y_tr"]
    pca = PCATuViet().fit(X_tr).dat_k(ch.GOM_CUM_K_PCA)
    km = KMeansTuViet(n_cum=10, n_lan_khoi_tao=ch.GOM_CUM_SO_KHOI_TAO_PCA, hat_giong=ch.HAT_GIONG).fit(pca.transform(X_tr))
    nhan = km.labels_

    for chu_so in (1, 0):
        m = y_tr == chu_so
        goc, rong, cao = thong_ke_hinh(X_tr[m])
        cum_cua = nhan[m]
        hai_cum = np.argsort(-np.bincount(cum_cua, minlength=10))[:2]
        print(f"\nChữ số {chu_so}: hai cụm chứa nhiều ảnh nhất, đo trên TỪNG ảnh chữ số {chu_so} trong cụm")
        print(f"{'cụm':>5}{'số ảnh':>9}{'% chữ số':>10}{'góc TB ± sd (độ)':>22}{'độ rộng TB (px)':>18}{'độ cao TB (px)':>16}")
        for j in hai_cum:
            k = cum_cua == j
            print(f"{j:>5}{int(k.sum()):>9}{k.mean() * 100:>10.1f}{goc[k].mean():>13.1f} ±{goc[k].std():>5.1f}"
                  f"{rong[k].mean():>18.2f}{cao[k].mean():>16.2f}")
        a, b = hai_cum
        print(f"  Chênh lệch góc TB giữa hai cụm: {abs(goc[cum_cua == a].mean() - goc[cum_cua == b].mean()):.1f} độ; "
              f"chênh độ rộng TB: {abs(rong[cum_cua == a].mean() - rong[cum_cua == b].mean()):.2f} px")
    print("\nĐọc: góc gần 0 là thẳng đứng, âm là nghiêng phải ('/'), dương là nghiêng trái ('\\').")
    print("Hai cụm tách vì NGHIÊNG nếu góc TB chênh rõ so với độ lệch chuẩn; tách vì RỘNG/HẸP nếu độ rộng chênh.")
