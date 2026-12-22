"""Sinh MỌI hình của báo cáo TỪ results/ (không chạy lại thí nghiệm), lưu vào results/hinh/.

  python analysis/ve_hinh.py

Hình 01-06 (khám phá dữ liệu) do analysis/kham_pha.py sinh từ dữ liệu gốc; file này gọi luôn nó
để một lệnh tái tạo toàn bộ hình. Hình 07-15 đọc từ results/*.csv và results/*.npz.
"""
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import cau_hinh as ch

R = GOC / "results"
H = R / "hinh"
H.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
KIEU = ["-", "--", ":"]


def luu(fig, ten):
    fig.savefig(H / ten, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> đã lưu results/hinh/{ten}")


def doc_csv(ten):
    d = pd.read_csv(R / ten)
    if "cau_hinh" in d:
        d["cau_hinh"] = d["cau_hinh"].fillna("")
    return d


# ---------------- Hình 07: phổ giá trị kỳ dị ----------------
def hinh_pho_ky_di():
    p = doc_csv("pho_ky_di.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    k90 = {}
    for c in range(10):
        x = p[p.chu_so == c]
        nl = x.nang_luong_tich_luy.to_numpy()
        a1.semilogy(x.chi_so.iloc[:100], x.gia_tri_ky_di.iloc[:100], KIEU[c % 3], color=plt.cm.tab10(c),
                    label=f"chữ số {c}")
        a2.plot(x.chi_so.iloc[:100], nl[:100], KIEU[c % 3], color=plt.cm.tab10(c), label=f"chữ số {c}")
        k90[c] = int(np.searchsorted(nl, ch.NGUONG_NANG_LUONG)) + 1
    a2.axhline(ch.NGUONG_NANG_LUONG, color="black", linestyle="-.", linewidth=1, label="ngưỡng 90% năng lượng")
    a1.set_xlabel("Chỉ số giá trị kỳ dị (thứ tự giảm dần)")
    a1.set_ylabel("Giá trị kỳ dị (không đơn vị, thang log)")
    a1.set_title("(a) Phổ giá trị kỳ dị của từng chữ số")
    a2.set_xlabel("Số thành phần k giữ lại")
    a2.set_ylabel("Năng lượng tích luỹ (tỉ lệ 0-1)")
    a2.set_title("(b) Năng lượng tích luỹ theo k")
    a1.legend(ncol=2, fontsize=8)
    a2.legend(ncol=2, fontsize=8, loc="lower right")
    fig.suptitle("Hình 7. Phổ giá trị kỳ dị của mười chữ số (SVD không trừ trung bình, tập huấn luyện)")
    luu(fig, "07_pho_ky_di.png")
    nhanh, cham = min(k90, key=k90.get), max(k90, key=k90.get)
    print(f"     NHẬN XÉT: giữ 90% năng lượng cần k = {k90}; phổ tụt nhanh nhất ở chữ số {nhanh} "
          f"(k={k90[nhanh]}), chậm nhất ở chữ số {cham} (k={k90[cham]})")


# ---------------- Hình 08: độ chính xác theo k ----------------
def hinh_acc_theo_k():
    q, b = doc_csv("quet_k.csv"), doc_csv("baseline.csv")
    fig, a = plt.subplots(figsize=(8, 5.2))
    for mo_hinh, ten, mau, mk in [("svd_tung_lop", "SVD cắt cụt từng lớp", "C0", "o"),
                                  ("pca_chung_tam_lop", "PCA chung + tâm lớp gần nhất", "C1", "s")]:
        x = q[q.mo_hinh == mo_hinh].groupby("k").acc_kiem_tra.agg(["mean", "std"]).fillna(0)
        a.plot(x.index, x["mean"] * 100, marker=mk, color=mau, label=ten)
        a.fill_between(x.index, (x["mean"] - x["std"]) * 100, (x["mean"] + x["std"]) * 100, color=mau, alpha=0.3)
    for mo_hinh, ten, kieu in [("knn_784", "k-NN 784 chiều", "-."), ("truncatedsvd_logreg", "TruncatedSVD + LogReg (k=200)", "--"),
                               ("doan_lop_dong_nhat", "Đoán lớp đông nhất", ":")]:
        a.axhline(b[b.mo_hinh == mo_hinh].acc_kiem_tra.mean() * 100, color="gray", linestyle=kieu, label=ten)
    ks = sorted(q[q.mo_hinh == "svd_tung_lop"].k.unique())
    a.set_xscale("log")
    a.set_xticks(ks)
    a.set_xticklabels([str(int(k)) for k in ks])
    a.set_xlabel("Số chiều k (mỗi lớp với SVD từng lớp; chung với PCA)")
    a.set_ylabel("Độ chính xác trên tập kiểm tra (%)")
    a.set_title("Hình 8. Độ chính xác theo k (trung bình ± độ lệch chuẩn, dải tô màu)")
    a.legend(fontsize=8, loc="center right")
    luu(fig, "08_acc_theo_k.png")


# ---------------- Hình 09: đánh đổi độ chính xác, tham số, thời gian ----------------
def hinh_danh_doi():
    q, b = doc_csv("quet_k.csv"), doc_csv("baseline.csv")
    d = pd.concat([q[q.mo_hinh.isin(["svd_tung_lop", "pca_chung_tam_lop"])], b[b.mo_hinh != "doan_lop_dong_nhat"]])
    g = d.groupby(["mo_hinh", "cau_hinh"], sort=False).agg(
        acc=("acc_kiem_tra", "mean"), tham_so=("so_tham_so", "median"), ms=("ms_moi_mau", "median")).reset_index()
    kieu = {"svd_tung_lop": ("SVD cắt cụt từng lớp", "o", "C0"), "pca_chung_tam_lop": ("PCA chung + tâm lớp", "s", "C1"),
            "truncatedsvd_logreg": ("TruncatedSVD + LogReg", "^", "C2"), "knn_784": ("k-NN 784 chiều", "D", "C3")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for a, cot, nhan_x in [(a1, "tham_so", "Số tham số phải lưu (thang log)"), (a2, "ms", "Thời gian dự đoán (ms/mẫu, thang log)")]:
        for mo_hinh, (ten, mk, mau) in kieu.items():
            x = g[g.mo_hinh == mo_hinh]
            a.scatter(x[cot], x.acc * 100, marker=mk, color=mau, s=55, label=ten)
            if mo_hinh in ("svd_tung_lop", "pca_chung_tam_lop"):
                for _, r in x.iterrows():
                    a.annotate(r.cau_hinh.replace("k=", ""), (r[cot], r.acc * 100), fontsize=7,
                               textcoords="offset points", xytext=(4, 4))
        a.set_xscale("log")
        a.set_xlabel(nhan_x)
        a.set_ylabel("Độ chính xác trên tập kiểm tra (%)")
    a1.set_title("(a) Độ chính xác theo bộ nhớ")
    a2.set_title("(b) Độ chính xác theo thời gian dự đoán")
    a1.legend(fontsize=8, loc="lower right")
    fig.suptitle("Hình 9. Đánh đổi độ chính xác, kích thước và tốc độ (số cạnh điểm là k)")
    luu(fig, "09_danh_doi.png")


# ---------------- Hình 10: véc-tơ kỳ dị dạng ảnh ----------------
def hinh_vec_ky_di():
    V = np.load(R / "vec_ky_di.npz")["V"]
    chu_so = [0, 1, 4, 9]
    fig, truc = plt.subplots(len(chu_so), 6, figsize=(10, 7))
    for i, c in enumerate(chu_so):
        for j in range(6):
            v = V[c, j].reshape(28, 28)
            m = np.abs(v).max()
            truc[i, j].imshow(v, cmap="RdBu_r", vmin=-m, vmax=m)
            truc[i, j].set_xticks([])
            truc[i, j].set_yticks([])
            truc[i, j].grid(False)
            if i == 0:
                truc[i, j].set_title(f"véc-tơ {j + 1}")
        truc[i, 0].set_ylabel(f"chữ số {c}\n(28 hàng px)")
    fig.text(0.5, 0.04, "28 cột điểm ảnh (px). Đỏ = trọng số dương, xanh = trọng số âm (dấu của véc-tơ riêng là tuỳ ý)",
             ha="center", fontsize=9)
    fig.suptitle("Hình 10. Sáu véc-tơ kỳ dị đầu của vài chữ số, hiển thị dạng ảnh 28×28")
    luu(fig, "10_vec_ky_di.png")


# ---------------- Hình 11: ảnh dựng lại ----------------
def hinh_dung_lai():
    z = np.load(R / "dung_lai.npz")
    ks, X0, svd, pca = z["ks"], z["X0"], z["rec_svd"], z["rec_pca"]
    chu_so = [4, 9, 5]
    cot = 1 + len(ks)
    fig, truc = plt.subplots(2 * len(chu_so), cot, figsize=(1.7 * cot + 0.9, 1.75 * 2 * len(chu_so)))
    for i, c in enumerate(chu_so):
        for r, (ten, rec) in enumerate([("SVD từng lớp", svd), ("PCA chung", pca)]):
            a = truc[2 * i + r]
            a[0].imshow(X0[c].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
            for j in range(len(ks)):
                a[1 + j].imshow(np.clip(rec[c, j].reshape(28, 28), 0, 1), cmap="gray_r", vmin=0, vmax=1)
            for x in a:
                x.set_xticks([])
                x.set_yticks([])
                x.grid(False)
            a[0].set_ylabel(f"chữ số {c}\n{ten}", fontsize=8)
    for j, t in enumerate(["ảnh gốc"] + [f"k={int(k)}" for k in ks]):
        truc[0, j].set_title(t)
    fig.suptitle("Hình 11. Ảnh gốc và ảnh dựng lại ở các mức k (hiển thị cắt về khoảng 0-1)")
    luu(fig, "11_dung_lai.png")


# ---------------- Hình 12: ma trận nhầm lẫn ----------------
def hinh_nham_lan():
    z = np.load(R / "nham_lan.npz")
    cm = z["cm_svd"][list(z["k"]).index(ch.K_PHAN_TICH)]
    ty_le = cm / cm.sum(axis=1, keepdims=True) * 100
    ngoai = ty_le.copy()
    np.fill_diagonal(ngoai, np.nan)
    fig, a = plt.subplots(figsize=(8, 6.8))
    im = a.imshow(ngoai, cmap="Reds")
    for i in range(10):
        for j in range(10):
            if i == j:
                a.text(j, i, f"{ty_le[i, j]:.1f}", ha="center", va="center", color="dimgray", fontsize=8, fontweight="bold")
            elif ngoai[i, j] >= 0.3:
                a.text(j, i, f"{ngoai[i, j]:.1f}", ha="center", va="center", fontsize=8,
                       color="white" if ngoai[i, j] > 1.5 * np.nanmax(ngoai) / 2 else "black")
    a.set_xticks(range(10))
    a.set_yticks(range(10))
    a.grid(False)
    a.set_xlabel("Chữ số dự đoán")
    a.set_ylabel("Chữ số thật")
    fig.colorbar(im, ax=a, label="% ảnh của chữ số thật bị đoán sai thành chữ số ở cột")
    a.set_title(f"Hình 12. Ma trận nhầm lẫn 10×10 (SVD từng lớp, k={ch.K_PHAN_TICH}, tập kiểm tra)\n"
                "Đường chéo (xám) là độ chính xác từng chữ số (%), ô đỏ là tỉ lệ nhầm (%)")
    luu(fig, "12_nham_lan.png")


# ---------------- Hình 13, 14: gom cụm ----------------
def hinh_gom_cum():
    bang = np.load(R / "gom_cum_bang.npz")["bang_pca"]
    ty_le = bang / bang.sum(axis=1, keepdims=True) * 100
    fig, a = plt.subplots(figsize=(8, 6.8))
    im = a.imshow(ty_le, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if ty_le[i, j] >= 1:
                a.text(j, i, f"{ty_le[i, j]:.0f}", ha="center", va="center", fontsize=8,
                       color="white" if ty_le[i, j] > 50 else "black")
    a.set_xticks(range(10))
    a.set_yticks(range(10))
    a.grid(False)
    a.set_xlabel("Cụm k-means (nhãn cụm 0-9, không có ý nghĩa thứ tự)")
    a.set_ylabel("Chữ số thật")
    fig.colorbar(im, ax=a, label="% ảnh của chữ số thật rơi vào cụm")
    a.set_title(f"Hình 13. Chữ số thật theo cụm (k-means 10 cụm trên PCA {ch.GOM_CUM_K_PCA} chiều, lần chạy 0)")
    luu(fig, "13_gom_cum.png")


def hinh_tam_cum():
    z = np.load(R / "gom_cum_bang.npz")
    if "tam_pca" not in z.files:
        print("  (bỏ qua hình 14: chạy lại experiments/phan_tich.py để có ảnh tâm cụm)")
        return
    tam, bang = z["tam_pca"], z["bang_pca"]
    fig, truc = plt.subplots(2, 5, figsize=(11, 5))
    for j in range(10):
        chinh = int(bang[:, j].argmax())
        ty = bang[chinh, j] / max(bang[:, j].sum(), 1) * 100
        a = truc[j // 5, j % 5]
        a.imshow(np.clip(tam[j].reshape(28, 28), 0, 1), cmap="gray_r", vmin=0, vmax=1)
        a.set_title(f"cụm {j}: chủ yếu chữ số {chinh} ({ty:.0f}%)", fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.suptitle("Hình 14. Ảnh tâm của mười cụm k-means (đưa về 784 điểm ảnh)")
    luu(fig, "14_tam_cum.png")


# ---------------- Hình 15: k riêng từng chữ số ----------------
def hinh_k_rieng():
    kr = pd.read_csv(R / "k_toi_uu_rieng.csv").groupby("chu_so").k_rieng.agg(["mean", "std"]).fillna(0)
    q = doc_csv("quet_k.csv")
    k_td = int(q[q.mo_hinh == "svd_tung_lop_k_chung_tuong_duong"].k.mode()[0])
    z = np.load(R / "nham_lan.npz")
    acc_td = np.diag(z["cm_k_tuong_duong"]) / z["cm_k_tuong_duong"].sum(axis=1) * 100
    acc_ri = np.diag(z["cm_k_rieng"]) / z["cm_k_rieng"].sum(axis=1) * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    a1.bar(kr.index, kr["mean"], yerr=kr["std"], color="C0", edgecolor="black", capsize=3)
    a1.axhline(k_td, color="C3", linestyle="--", label=f"k chung cùng ngân sách (k={k_td})")
    a1.set_xticks(range(10))
    a1.set_xlabel("Chữ số")
    a1.set_ylabel("k nhỏ nhất giữ 90% năng lượng (số chiều)")
    a1.set_title("(a) k riêng của từng chữ số (trung bình ± sd)")
    a1.legend()
    r = np.arange(10)
    a2.bar(r - 0.2, acc_td, 0.4, label=f"k chung (k={k_td})", color="C0", edgecolor="black")
    a2.bar(r + 0.2, acc_ri, 0.4, label="k riêng (theo năng lượng)", color="C1", edgecolor="black", hatch="//")
    a2.set_ylim(80, 100)
    a2.set_xticks(r)
    a2.set_xlabel("Chữ số")
    a2.set_ylabel("Độ chính xác trên tập kiểm tra (%)")
    a2.set_title("(b) Độ chính xác từng chữ số: k chung và k riêng")
    a2.legend(loc="lower left")
    fig.suptitle("Hình 15. Chọn k riêng theo năng lượng có giúp phân lớp không?")
    luu(fig, "15_k_rieng.png")


def thu(ten, ham):
    print(ten)
    try:
        ham()
    except FileNotFoundError as e:
        print(f"  (bỏ qua: thiếu file {Path(str(e).split(chr(39))[1]).name if chr(39) in str(e) else e})")


if __name__ == "__main__":
    for ten, ham in [("Hình 07: phổ giá trị kỳ dị", hinh_pho_ky_di), ("Hình 08: độ chính xác theo k", hinh_acc_theo_k),
                     ("Hình 09: đánh đổi", hinh_danh_doi), ("Hình 10: véc-tơ kỳ dị", hinh_vec_ky_di),
                     ("Hình 11: ảnh dựng lại", hinh_dung_lai), ("Hình 12: ma trận nhầm lẫn", hinh_nham_lan),
                     ("Hình 13: gom cụm", hinh_gom_cum), ("Hình 14: tâm cụm", hinh_tam_cum),
                     ("Hình 15: k riêng", hinh_k_rieng)]:
        thu(ten, ham)
    print("Hình 01-06: khám phá dữ liệu (analysis/kham_pha.py)")
    from analysis.kham_pha import main as kham_pha
    kham_pha()
    print("\nXong. Mọi hình nằm trong results/hinh/")
