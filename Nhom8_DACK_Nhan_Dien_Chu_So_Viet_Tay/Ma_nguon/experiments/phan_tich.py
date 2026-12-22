"""B7: gom cụm (k-means và ARI tự viết) và phân tích nhầm lẫn bằng không gian con.

  python experiments/phan_tich.py

Ghi vào results/: gom_cum.csv, gom_cum_bang.npz, cap_hay_lan.csv, vec_ky_di.npz, dung_lai.npz
(chỉ ghi SỐ; hình do analysis/ve_hinh.py vẽ từ các file này).
"""
import sys
import time
import argparse
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np

from experiments import cau_hinh as ch
from experiments.chay import ghi_csv, ma_tran_nham_lan
from data.tien_xu_ly import chuan_bi_du_lieu
from models.khong_gian_con import PhanLopKhongGianCon
from models.giam_chieu import PCATuViet
from models.gom_cum import KMeansTuViet, adjusted_rand_index

THU_MUC = GOC / "results"


# ---------- hàm nhỏ có kiểm thử ----------
def bang_chu_so_cum(y, nhan_cum, n_cum=10):
    """Bảng đếm: hàng = chữ số thật, cột = cụm."""
    return np.bincount(y * n_cum + nhan_cum, minlength=10 * n_cum).reshape(10, n_cum)


def cap_hay_lan(cm, n):
    """n cặp (thật, đoán) bị nhầm nhiều nhất, không tính đường chéo."""
    ngoai = cm.astype(np.float64).copy()
    np.fill_diagonal(ngoai, 0)
    cap = []
    for t in np.argsort(-ngoai, axis=None)[:n]:
        a, b = np.unravel_index(t, ngoai.shape)
        cap.append((int(a), int(b)))
    return cap


def sai_so_cheo(E, y, a, b):
    """Với ảnh chữ số a: sai số dựng lại trung bình trên không gian con của a và của b.
    E: ma trận (n, 10) sai số dựng lại. Trả về (sai số trên a, sai số trên b, tỉ số b/a,
    tỉ lệ ảnh mà không gian con b dựng lại tốt hơn không gian con a)."""
    m = y == a
    ea, eb = float(E[m, a].mean()), float(E[m, b].mean())
    return ea, eb, eb / ea, float((E[m, b] < E[m, a]).mean())


# ---------- phân tích nhầm lẫn bằng véc-tơ kỳ dị ----------
def phan_tich_nham_lan(d, X_tr, y_tr, pca):
    K_toi_da = max(ch.K_DUNG_LAI + [ch.K_PHAN_TICH])
    mh = PhanLopKhongGianCon(k_toi_da=K_toi_da).fit(X_tr, y_tr)
    mh.dat_k(ch.K_PHAN_TICH)
    y_te = d["y_te"]
    E = mh.sai_so(d["X_te"])

    duong_nl = THU_MUC / "nham_lan.npz"
    if duong_nl.exists():  # ưu tiên ma trận nhầm lẫn gộp các lần chạy (ổn định hơn)
        z = np.load(duong_nl)
        cm = z["cm_svd"][list(z["k"]).index(ch.K_PHAN_TICH)]
        nguon = "cm gộp các lần chạy; sai số từ lần chạy 0"
    else:
        cm = ma_tran_nham_lan(y_te, E.argmin(axis=1))
        nguon = "một lần chạy"

    cap = cap_hay_lan(cm, ch.SO_CAP_HAY_LAN)
    for a, b in ch.CAP_DE_TAI:  # thêm hai chiều của các cặp mà đề dự đoán
        for c in ((a, b), (b, a)):
            if c not in cap:
                cap.append(c)
    hang = []
    for a, b in cap:
        ea, eb, ty_so, thang = sai_so_cheo(E, y_te, a, b)
        hang.append(dict(that=a, doan=b, so_anh=int(cm[a, b]), ty_le_cua_lop_that=float(cm[a, b] / cm[a].sum()),
                         sai_so_tb_lop_that=ea, sai_so_tb_lop_doan=eb, ty_so=ty_so,
                         ty_le_lop_doan_thang=thang, nguon=nguon))
    ghi_csv(THU_MUC / "cap_hay_lan.csv", list(hang[0].keys()), hang)

    # 6 véc-tơ kỳ dị đầu của từng chữ số (để vẽ dạng ảnh 28x28)
    np.savez(THU_MUC / "vec_ky_di.npz", V=np.stack([mh.V_[c][:6] for c in range(10)]),
             s=np.stack([mh.s_[c][:6] for c in range(10)]))

    # ảnh gốc và ảnh dựng lại ở nhiều mức k (SVD từng lớp so với PCA chung)
    idx = [int(np.where(y_te == c)[0][0]) for c in range(10)]
    X0 = d["X_te"][idx]
    ks = np.array(ch.K_DUNG_LAI)
    rec_svd, rec_pca = np.zeros((10, len(ks), 784)), np.zeros((10, len(ks), 784))
    for j, k in enumerate(ks):
        mh.dat_k(int(k))
        pca.dat_k(int(k))
        for c in range(10):
            rec_svd[c, j] = mh.dung_lai(X0[c:c + 1], c)[0]
        rec_pca[:, j] = pca.inverse_transform(pca.transform(X0))
    pca.dat_k(ch.GOM_CUM_K_PCA)  # khôi phục k dùng cho gom cụm
    np.savez(THU_MUC / "dung_lai.npz", ks=ks, X0=X0, rec_svd=rec_svd, rec_pca=rec_pca)
    return hang


# ---------- chương trình chính ----------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-lan", type=int, default=None, help="ghi đè GOM_CUM_SO_LAN (để thử nhanh)")
    ap.add_argument("--mau-con", type=int, default=None, help="chỉ dùng N ảnh huấn luyện (để thử nhanh)")
    args = ap.parse_args(argv)
    so_lan = args.so_lan or ch.GOM_CUM_SO_LAN
    THU_MUC.mkdir(exist_ok=True)
    ten_pca = f"pca_k{ch.GOM_CUM_K_PCA}"
    print(f"{so_lan} lần chạy, hạt giống {ch.HAT_GIONG}…{ch.HAT_GIONG + so_lan - 1}")

    hang_gom, bang, hang_cap = [], {}, []
    for lan in range(so_lan):
        t0 = time.perf_counter()
        hat = ch.HAT_GIONG + lan
        d = chuan_bi_du_lieu(hat)
        X_tr, y_tr = d["X_tr"], d["y_tr"]
        if args.mau_con:
            X_tr, y_tr = X_tr[:args.mau_con], y_tr[:args.mau_con]
        pca = PCATuViet().fit(X_tr).dat_k(ch.GOM_CUM_K_PCA)
        Z_tr, Z_te = pca.transform(X_tr), pca.transform(d["X_te"])

        for ten, A_tr, A_te, n_init in [(ten_pca, Z_tr, Z_te, ch.GOM_CUM_SO_KHOI_TAO_PCA),
                                        ("pixel_784", X_tr, d["X_te"], ch.GOM_CUM_SO_KHOI_TAO_GOC)]:
            t1 = time.perf_counter()
            km = KMeansTuViet(n_cum=10, n_lan_khoi_tao=n_init, hat_giong=hat).fit(A_tr)
            hang_gom.append(dict(
                lan_chay=lan, hat_giong=hat, khong_gian=ten,
                ari_huan_luyen=adjusted_rand_index(y_tr, km.labels_),
                ari_kiem_tra=adjusted_rand_index(d["y_te"], km.du_doan(A_te)),
                quan_tinh=km.inertia_, so_vong=km.n_iter_, thoi_gian_s=time.perf_counter() - t1))
            if lan == 0:
                khoa = "pca" if ten == ten_pca else "pixel"
                bang["bang_" + khoa] = bang_chu_so_cum(y_tr, km.labels_)
                # ảnh tâm cụm (đưa về 784 điểm ảnh) để xem cụm trông như thế nào
                bang["tam_" + khoa] = pca.inverse_transform(km.cluster_centers_) if khoa == "pca" else km.cluster_centers_

        if lan == 0:
            hang_cap = phan_tich_nham_lan(d, X_tr, y_tr, pca)
        ghi_csv(THU_MUC / "gom_cum.csv", list(hang_gom[0].keys()), hang_gom)
        np.savez(THU_MUC / "gom_cum_bang.npz", **bang)
        print(f"  xong lần {lan + 1}/{so_lan} ({time.perf_counter() - t0:.0f} s)")

    print(f"\n{'không gian':<12}{'ARI huấn luyện':>18}{'ARI kiểm tra':>16}")
    for ten in (ten_pca, "pixel_784"):
        x = [h for h in hang_gom if h["khong_gian"] == ten]
        a = np.array([h["ari_huan_luyen"] for h in x])
        b = np.array([h["ari_kiem_tra"] for h in x])
        sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0
        print(f"{ten:<12}{a.mean():>10.3f} ±{sd(a):.3f}{b.mean():>10.3f} ±{sd(b):.3f}")

    print("\nCặp hay lẫn (thật -> đoán): số ảnh, sai số TB trên lớp thật / lớp đoán, tỉ số")
    for h in hang_cap:
        print(f"  {h['that']} -> {h['doan']}: {h['so_anh']:>5}  "
              f"{h['sai_so_tb_lop_that']:.2f} / {h['sai_so_tb_lop_doan']:.2f}  x{h['ty_so']:.2f}")
    print("\nĐã ghi vào results/: gom_cum.csv, gom_cum_bang.npz, cap_hay_lan.csv, vec_ky_di.npz, dung_lai.npz")


if __name__ == "__main__":
    main()
