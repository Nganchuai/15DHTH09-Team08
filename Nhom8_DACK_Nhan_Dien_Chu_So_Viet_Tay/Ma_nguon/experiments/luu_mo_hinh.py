"""Huấn luyện NGOẠI TUYẾN và lưu các mô hình cho ứng dụng web vào app/models/.

Ứng dụng chỉ NẠP các file này và suy luận (trình duyệt hết thời gian chờ sau 30-60 giây nên
không được khớp PCA hay huấn luyện lại trong một request HTTP).

  python experiments/luu_mo_hinh.py

Dùng đúng cách chia và hạt giống của lần chạy 0 (54.000 ảnh huấn luyện) để khớp các con số
trong báo cáo.
"""
import sys
import json
import argparse
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np
import joblib

from experiments import cau_hinh as ch
from data.tien_xu_ly import chuan_bi_du_lieu
from models.khong_gian_con import PhanLopKhongGianCon
from models.giam_chieu import PCATuViet
from models.baseline import SVDHoiQuy

DICH = GOC / "app" / "models"
K_TOI_DA = max(ch.DANH_SACH_K)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mau-con", type=int, default=None, help="chỉ dùng N ảnh huấn luyện (để thử nhanh)")
    args = ap.parse_args(argv)
    DICH.mkdir(parents=True, exist_ok=True)

    d = chuan_bi_du_lieu(ch.HAT_GIONG)
    X_tr, y_tr = d["X_tr"], d["y_tr"]
    if args.mau_con:
        X_tr, y_tr = X_tr[:args.mau_con], y_tr[:args.mau_con]
    print(f"Huấn luyện trên {len(X_tr)} ảnh (hạt giống {ch.HAT_GIONG})")

    # 1) SVD cắt cụt từng lớp: cơ sở trực chuẩn 80 chiều cho mỗi chữ số
    mh = PhanLopKhongGianCon(k_toi_da=K_TOI_DA).fit(X_tr, y_tr)
    np.savez(DICH / "bo_phan_lop.npz", V=np.stack(mh.V_).astype(np.float32),
             s=np.stack([s[:K_TOI_DA] for s in mh.s_]), mu=np.stack(mh.mu_).astype(np.float32))
    print("  -> bo_phan_lop.npz")

    # 2) PCA chung + tâm lớp. Tâm lớp trong không gian k chiều là k toạ độ đầu của tâm 80 chiều
    #    (các thành phần chính lồng nhau), nên chỉ cần lưu một bộ tâm cho k tối đa.
    pca = PCATuViet().fit(X_tr).dat_k(K_TOI_DA)
    Z = pca.transform(X_tr)
    tam = np.stack([Z[y_tr == c].mean(axis=0) for c in range(10)])
    np.savez(DICH / "pca.npz", mean=pca.mean_.astype(np.float32), Vt=pca.Vt_[:K_TOI_DA].astype(np.float32),
             s=pca.s_, ty_le_phuong_sai=pca.ty_le_phuong_sai_, tam_lop=tam)
    print("  -> pca.npz")

    # 3) bộ căn giữa (trung bình huấn luyện)
    np.savez(DICH / "bo_chuan.npz", mu=d["bo_can_giua"].mu_)
    print("  -> bo_chuan.npz")

    # 4) mô hình scikit-learn đối chiếu: TruncatedSVD + LogisticRegression
    lr = SVDHoiQuy(ch.LOGREG_K, ch.LOGREG_C).fit(X_tr, y_tr)
    joblib.dump((lr.svd_, lr.lr_), DICH / "truncsvd_logreg.joblib")
    print("  -> truncsvd_logreg.joblib")

    meta = dict(hat_giong=ch.HAT_GIONG, so_anh_huan_luyen=int(len(X_tr)), k_toi_da=K_TOI_DA,
                k_mac_dinh=ch.K_PHAN_TICH, logreg=dict(k=ch.LOGREG_K, C=ch.LOGREG_C),
                knn_so_lang_gieng=ch.KNN_SO_LANG_GIENG)
    (DICH / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  -> meta.json\nXong. Ứng dụng sẽ nạp mô hình từ app/models/")


if __name__ == "__main__":
    main()
