"""B6: thí nghiệm chính, chạy nhiều lần, ghi SỐ ra results/ (không vẽ hình).

  python experiments/chay.py --quet-k      phổ giá trị kỳ dị, quét k, k riêng từng chữ số
  python experiments/chay.py --baseline    các baseline bắt buộc
  python experiments/chay.py --tat-ca      cả hai (lệnh trong README)

Mỗi lần chạy dùng hạt giống HAT_GIONG + lan_chay: cách chia 54.000/6.000 khác nhau.
Quy ước: CHỌN cấu hình trên tập kiểm định; số báo cáo cuối lấy trên tập kiểm tra.
"""
import sys
import csv
import time
import argparse
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np

from experiments import cau_hinh as ch
from data.tien_xu_ly import chuan_bi_du_lieu
from models.khong_gian_con import PhanLopKhongGianCon
from models.giam_chieu import PCATuViet
from models.baseline import PCATamLop, DoanLopDongNhat, KNNGoc, SVDHoiQuy

THU_MUC = GOC / "results"
COT = ["lan_chay", "hat_giong", "mo_hinh", "cau_hinh", "k", "acc_kiem_dinh",
       "acc_kiem_tra", "t_huan_luyen_s", "ms_moi_mau", "so_tham_so"]


# ---------- hàm nhỏ có kiểm thử ----------
def k_theo_nang_luong(danh_sach_s, nguong=ch.NGUONG_NANG_LUONG, k_toi_da=ch.K_RIENG_TOI_DA):
    """k nhỏ nhất giữ được >= nguong năng lượng (tổng bình phương giá trị kỳ dị) của từng lớp."""
    ks = []
    for s in danh_sach_s:
        nang_luong = np.cumsum(s ** 2) / np.sum(s ** 2)
        ks.append(min(int(np.searchsorted(nang_luong, nguong)) + 1, k_toi_da))
    return np.array(ks)


def ma_tran_nham_lan(y, y_hat):
    """Hàng = chữ số thật, cột = chữ số dự đoán."""
    return np.bincount(y * 10 + y_hat, minlength=100).reshape(10, 10)


# ---------- đo lường ----------
def ms_moi_mau(mh, X):
    mau = X[:ch.MAU_DO_THOI_GIAN]
    lan = []
    for _ in range(ch.LAN_DO_THOI_GIAN):
        t0 = time.perf_counter()
        mh.du_doan(mau)
        lan.append(time.perf_counter() - t0)
    return float(np.median(lan)) / len(mau) * 1000


def danh_gia(mh, d):
    y_hat_val = mh.du_doan(d["X_val"])
    y_hat_te = mh.du_doan(d["X_te"])
    return dict(acc_kiem_dinh=float((y_hat_val == d["y_val"]).mean()),
                acc_kiem_tra=float((y_hat_te == d["y_te"]).mean()),
                ms_moi_mau=ms_moi_mau(mh, d["X_val"]),
                y_hat_te=y_hat_te)


def dong(lan, hat, mo_hinh, cau_hinh, k, kq, t_fit, so_tham_so):
    return dict(lan_chay=lan, hat_giong=hat, mo_hinh=mo_hinh, cau_hinh=cau_hinh, k=k,
                acc_kiem_dinh=kq["acc_kiem_dinh"], acc_kiem_tra=kq["acc_kiem_tra"],
                t_huan_luyen_s=t_fit, ms_moi_mau=kq["ms_moi_mau"], so_tham_so=so_tham_so)


def pca_tam_lop_tu_pca(pca, k, X_tr, y_tr):
    """Dựng PCATamLop từ PCA đã khớp sẵn, để quét k không phải SVD lại 7 lần."""
    mh = PCATamLop(k)
    mh.pca_ = pca.dat_k(k)
    Z = pca.transform(X_tr)
    mh.tam_ = np.stack([Z[y_tr == c].mean(axis=0) for c in range(10)])
    return mh


# ---------- một lần chạy ----------
def mot_lan_chay(lan, quet_k, baseline, mau_con):
    hat = ch.HAT_GIONG + lan
    d = chuan_bi_du_lieu(hat)
    X_tr, y_tr = d["X_tr"], d["y_tr"]
    if mau_con:
        X_tr, y_tr = X_tr[:mau_con], y_tr[:mau_con]
    K = ch.DANH_SACH_K
    kq_chay = dict(hang=[], hang_k_rieng=[], pho=None)

    if quet_k:
        # SVD cắt cụt từng lớp: một lần khớp (k tối đa), đổi k tức thì
        t0 = time.perf_counter()
        mh = PhanLopKhongGianCon(k_toi_da=max(K)).fit(X_tr, y_tr)
        t_svd = time.perf_counter() - t0
        cm_svd = np.zeros((len(K), 10, 10), dtype=np.int64)
        for i, k in enumerate(K):
            mh.dat_k(k)
            kq = danh_gia(mh, d)
            cm_svd[i] = ma_tran_nham_lan(d["y_te"], kq["y_hat_te"])
            kq_chay["hang"].append(dong(lan, hat, "svd_tung_lop", f"k={k}", k, kq, t_svd, mh.so_tham_so()))

        # k riêng từng chữ số theo tiêu chí năng lượng; so với k chung CÙNG ngân sách tham số
        k_rieng = k_theo_nang_luong(mh.s_)
        for c in range(10):
            kq_chay["hang_k_rieng"].append(dict(lan_chay=lan, chu_so=c, k_rieng=int(k_rieng[c])))
        mh.dat_k(k_rieng)
        kq = danh_gia(mh, d)
        cm_rieng = ma_tran_nham_lan(d["y_te"], kq["y_hat_te"])
        kq_chay["hang"].append(dong(lan, hat, "svd_tung_lop_k_rieng", f"nang_luong>={ch.NGUONG_NANG_LUONG}",
                                    float(k_rieng.mean()), kq, t_svd, mh.so_tham_so()))
        k_td = int(round(k_rieng.mean()))
        mh.dat_k(k_td)
        kq = danh_gia(mh, d)
        cm_td = ma_tran_nham_lan(d["y_te"], kq["y_hat_te"])
        kq_chay["hang"].append(dong(lan, hat, "svd_tung_lop_k_chung_tuong_duong", f"k={k_td}", k_td,
                                    kq, t_svd, mh.so_tham_so()))

        # PCA chung + tâm lớp gần nhất (nhánh so sánh trung tâm)
        t0 = time.perf_counter()
        pca = PCATuViet().fit(X_tr)
        t_pca = time.perf_counter() - t0
        cm_pca = np.zeros((len(K), 10, 10), dtype=np.int64)
        for i, k in enumerate(K):
            mp = pca_tam_lop_tu_pca(pca, k, X_tr, y_tr)
            kq = danh_gia(mp, d)
            cm_pca[i] = ma_tran_nham_lan(d["y_te"], kq["y_hat_te"])
            kq_chay["hang"].append(dong(lan, hat, "pca_chung_tam_lop", f"k={k}", k, kq, t_pca, mp.so_tham_so()))

        kq_chay["cm"] = dict(cm_svd=cm_svd, cm_pca=cm_pca, cm_k_rieng=cm_rieng, cm_k_tuong_duong=cm_td)
        if lan == 0:
            kq_chay["pho"] = [s for s in mh.s_]

    if baseline:
        cau = [("doan_lop_dong_nhat", "", None, lambda: DoanLopDongNhat()),
               ("knn_784", f"n={ch.KNN_SO_LANG_GIENG}", None, lambda: KNNGoc(ch.KNN_SO_LANG_GIENG)),
               ("truncatedsvd_logreg", f"k={ch.LOGREG_K},C={ch.LOGREG_C}", ch.LOGREG_K,
                lambda: SVDHoiQuy(ch.LOGREG_K, ch.LOGREG_C))]
        for ten, cau_hinh, k, tao in cau:
            t0 = time.perf_counter()
            m = tao().fit(X_tr, y_tr)
            t_fit = time.perf_counter() - t0
            kq = danh_gia(m, d)
            kq_chay["hang"].append(dong(lan, hat, ten, cau_hinh, k, kq, t_fit, m.so_tham_so()))
    return kq_chay


# ---------- ghi file và tóm tắt ----------
def ghi_csv(duong_dan, cot, hang):
    with open(duong_dan, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cot)
        w.writeheader()
        w.writerows(hang)


def tom_tat(hang):
    nhom = {}
    for h in hang:
        nhom.setdefault((h["mo_hinh"], h["cau_hinh"]), []).append(h)
    print(f"\n{'mô hình':<34}{'cấu hình':<22}{'acc kiểm định':>16}{'acc kiểm tra':>16}{'ms/mẫu':>10}")
    for (mo_hinh, cau_hinh), ds in nhom.items():
        v = np.array([x["acc_kiem_dinh"] for x in ds])
        t = np.array([x["acc_kiem_tra"] for x in ds])
        m = np.median([x["ms_moi_mau"] for x in ds])
        print(f"{mo_hinh:<34}{cau_hinh:<22}{v.mean():>9.4f} ±{v.std(ddof=1) if len(v) > 1 else 0:.4f}"
              f"{t.mean():>9.4f} ±{t.std(ddof=1) if len(t) > 1 else 0:.4f}{m:>10.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quet-k", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--tat-ca", action="store_true")
    ap.add_argument("--so-lan", type=int, default=None, help="ghi đè SO_LAN_CHAY (để thử nhanh)")
    ap.add_argument("--mau-con", type=int, default=None, help="chỉ dùng N ảnh huấn luyện (để thử nhanh)")
    args = ap.parse_args()
    quet_k, baseline = args.quet_k or args.tat_ca, args.baseline or args.tat_ca
    if not (quet_k or baseline):
        ap.error("chọn --quet-k, --baseline hoặc --tat-ca")

    so_lan = args.so_lan or ch.SO_LAN_CHAY
    print(f"{so_lan} lần chạy, hạt giống {ch.HAT_GIONG}…{ch.HAT_GIONG + so_lan - 1}")
    THU_MUC.mkdir(exist_ok=True)

    hang, hang_k_rieng, cm_tong, pho = [], [], None, None
    for lan in range(so_lan):
        t0 = time.perf_counter()
        r = mot_lan_chay(lan, quet_k, baseline, args.mau_con)
        hang += r["hang"]
        hang_k_rieng += r["hang_k_rieng"]
        if "cm" in r:  # cộng dồn ma trận nhầm lẫn (tập kiểm tra) qua các lần chạy
            cm_tong = r["cm"] if cm_tong is None else {k: cm_tong[k] + v for k, v in r["cm"].items()}
        if r["pho"] is not None:
            pho = r["pho"]
        print(f"  xong lần {lan + 1}/{so_lan} ({time.perf_counter() - t0:.0f} s)")

        # ghi sau mỗi lần chạy để không mất kết quả nếu bị ngắt giữa chừng
        if quet_k:
            ghi_csv(THU_MUC / "quet_k.csv", COT, [h for h in hang if not _la_baseline(h)])
            ghi_csv(THU_MUC / "k_toi_uu_rieng.csv", ["lan_chay", "chu_so", "k_rieng"], hang_k_rieng)
            np.savez(THU_MUC / "nham_lan.npz", k=np.array(ch.DANH_SACH_K), **cm_tong)
        if baseline:
            ghi_csv(THU_MUC / "baseline.csv", COT, [h for h in hang if _la_baseline(h)])

    if quet_k and pho is not None:
        rows = []
        for c, s in enumerate(pho):
            nl = np.cumsum(s ** 2) / np.sum(s ** 2)
            rows += [dict(chu_so=c, chi_so=i + 1, gia_tri_ky_di=float(s[i]), nang_luong_tich_luy=float(nl[i]))
                     for i in range(len(s))]
        ghi_csv(THU_MUC / "pho_ky_di.csv", ["chu_so", "chi_so", "gia_tri_ky_di", "nang_luong_tich_luy"], rows)

    tom_tat(hang)
    print("\nĐã ghi vào results/:",
          ", ".join(n for n in ("quet_k.csv", "k_toi_uu_rieng.csv", "nham_lan.npz", "pho_ky_di.csv", "baseline.csv")
                    if (THU_MUC / n).exists()))


def _la_baseline(h):
    return h["mo_hinh"] in ("doan_lop_dong_nhat", "knn_784", "truncatedsvd_logreg")


if __name__ == "__main__":
    main()
