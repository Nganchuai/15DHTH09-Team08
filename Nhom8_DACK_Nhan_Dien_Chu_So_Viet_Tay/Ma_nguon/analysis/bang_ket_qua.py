"""In các bảng kết quả gọn từ results/ (không chạy lại thí nghiệm) và lưu results/bang_ket_qua.md.

Chạy:  python analysis/bang_ket_qua.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

GOC = Path(__file__).resolve().parent.parent
R = GOC / "results"

d = pd.concat([pd.read_csv(R / "quet_k.csv"), pd.read_csv(R / "baseline.csv")])
d["cau_hinh"] = d["cau_hinh"].fillna("")
SO_LAN = d["lan_chay"].nunique()
K_LIST = sorted(int(c.split("=")[1]) for c in d[d.mo_hinh == "svd_tung_lop"].cau_hinh.unique())


def pct(m, s):
    return f"{m * 100:.2f} ± {s * 100:.2f}"


def lay(mo_hinh, cau_hinh):
    return d[(d.mo_hinh == mo_hinh) & (d.cau_hinh == cau_hinh)].sort_values("lan_chay")


def tot_nhat_tren_kiem_dinh(mo_hinh):
    """k tốt nhất chọn trên tập KIỂM ĐỊNH (không phải tập kiểm tra)."""
    return d[d.mo_hinh == mo_hinh].groupby("cau_hinh").acc_kiem_dinh.mean().sort_values(ascending=False).index


def bang_md(tieu_de, hang):
    dong = ["| " + " | ".join(tieu_de) + " |", "|" + "|".join(["---"] * len(tieu_de)) + "|"]
    dong += ["| " + " | ".join(str(c) for c in h) + " |" for h in hang]
    return "\n".join(dong)


def dong_bang1(ten, mo_hinh, cau_hinh):
    x = lay(mo_hinh, cau_hinh)
    return [ten, cau_hinh or "-",
            pct(x.acc_kiem_dinh.mean(), x.acc_kiem_dinh.std()),
            pct(x.acc_kiem_tra.mean(), x.acc_kiem_tra.std()),
            f"{x.t_huan_luyen_s.median():.2f}", f"{x.ms_moi_mau.median():.4f}",
            f"{int(x.so_tham_so.median()):,}"]


svd_tot, svd_nhi = tot_nhat_tren_kiem_dinh("svd_tung_lop")[:2]
pca_tot = tot_nhat_tren_kiem_dinh("pca_chung_tam_lop")[0]
k_td = d[d.mo_hinh == "svd_tung_lop_k_chung_tuong_duong"].cau_hinh.mode()[0]
cau_rieng = d[d.mo_hinh == "svd_tung_lop_k_rieng"].cau_hinh.iloc[0]
cau_lr = d[d.mo_hinh == "truncatedsvd_logreg"].cau_hinh.iloc[0]
cau_knn = d[d.mo_hinh == "knn_784"].cau_hinh.iloc[0]

ghi_chu = (f"Trung bình ± độ lệch chuẩn của {SO_LAN} lần chạy (hạt giống khác nhau, mỗi lần một cách chia "
           "huấn luyện/kiểm định). Cấu hình được CHỌN trên tập kiểm định; độ chính xác báo cáo cuối là "
           "trên tập kiểm tra. Độ lệch chuẩn của tập kiểm tra phản ánh độ nhạy với dữ liệu huấn luyện "
           "(tập kiểm tra 10.000 ảnh giữ nguyên).")

phan = []

# ---- Bảng 1 ----
b1 = [dong_bang1("Đoán lớp đông nhất", "doan_lop_dong_nhat", ""),
      dong_bang1("PCA chung + tâm lớp", "pca_chung_tam_lop", pca_tot),
      dong_bang1("TruncatedSVD + LogReg", "truncatedsvd_logreg", cau_lr),
      dong_bang1("**SVD cắt cụt từng lớp**", "svd_tung_lop", svd_tot),
      dong_bang1("SVD từng lớp, k riêng (năng lượng)", "svd_tung_lop_k_rieng", cau_rieng),
      dong_bang1("SVD từng lớp, k chung cùng ngân sách", "svd_tung_lop_k_chung_tuong_duong", k_td),
      dong_bang1("k-NN trên 784 chiều", "knn_784", cau_knn)]
phan.append("## Bảng 1. So sánh các mô hình\n\n" + bang_md(
    ["Mô hình", "Cấu hình", "Acc kiểm định (%)", "Acc kiểm tra (%)", "T huấn luyện (s)", "ms/mẫu", "Số tham số"], b1)
    + f"\n\n{ghi_chu}")

# ---- Bảng 2: quét k ----
b2 = []
for k in K_LIST:
    s, p = lay("svd_tung_lop", f"k={k}"), lay("pca_chung_tam_lop", f"k={k}")
    b2.append([k, f"{784 / k:.1f}:1", pct(s.acc_kiem_tra.mean(), s.acc_kiem_tra.std()), f"{int(s.so_tham_so.median()):,}",
               f"{s.ms_moi_mau.median():.4f}",
               pct(p.acc_kiem_tra.mean(), p.acc_kiem_tra.std()), f"{int(p.so_tham_so.median()):,}",
               f"{p.ms_moi_mau.median():.4f}"])
phan.append("## Bảng 2. Độ chính xác theo số chiều k và tỉ số nén (tập kiểm tra)\n\n" + bang_md(
    ["k", "Tỉ số nén 784/k", "SVD từng lớp: acc (%)", "tham số", "ms/mẫu", "PCA chung: acc (%)", "tham số", "ms/mẫu"], b2))

# ---- Bảng 3: k riêng từng chữ số ----
kr = pd.read_csv(R / "k_toi_uu_rieng.csv").groupby("chu_so").k_rieng.agg(["mean", "std"])
z = np.load(R / "nham_lan.npz")
acc_td = np.diag(z["cm_k_tuong_duong"]) / z["cm_k_tuong_duong"].sum(1)
acc_ri = np.diag(z["cm_k_rieng"]) / z["cm_k_rieng"].sum(1)
b3 = [[c, f"{kr.loc[c, 'mean']:.1f} ± {np.nan_to_num(kr.loc[c, 'std']):.1f}",
       f"{acc_td[c] * 100:.2f}", f"{acc_ri[c] * 100:.2f}", f"{(acc_ri[c] - acc_td[c]) * 100:+.2f}"]
      for c in range(10)]
phan.append(f"## Bảng 3. k riêng từng chữ số (giữ 90% năng lượng) và độ chính xác từng chữ số\n\n" + bang_md(
    ["Chữ số", "k riêng (tb ± sd)", f"Acc k chung {k_td} (%)", "Acc k riêng (%)", "Chênh (điểm %)"], b3)
    + "\n\nĐộ chính xác từng chữ số tính trên tập kiểm tra, gộp các lần chạy.")

# ---- Bảng 4: kiểm định ghép cặp ----
def so_sanh(ten, a, b):
    xa, xb = lay(*a).acc_kiem_tra.to_numpy(), lay(*b).acc_kiem_tra.to_numpy()
    chenh = (xa - xb) * 100
    try:
        p = wilcoxon(xa, xb).pvalue
    except ValueError:
        p = float("nan")
    return [ten, f"{chenh.mean():+.2f}", f"{(chenh > 0).sum()}/{len(chenh)}", f"{p:.4f}",
            "có" if p < 0.05 else "không"]


A = ("svd_tung_lop", svd_tot)
b4 = [so_sanh(f"SVD từng lớp ({svd_tot}) so với PCA chung ({pca_tot})", A, ("pca_chung_tam_lop", pca_tot)),
      so_sanh("SVD từng lớp so với TruncatedSVD + LogReg", A, ("truncatedsvd_logreg", cau_lr)),
      so_sanh("SVD từng lớp so với k-NN 784 chiều", A, ("knn_784", cau_knn)),
      so_sanh(f"SVD từng lớp: {svd_tot} so với {svd_nhi}", A, ("svd_tung_lop", svd_nhi)),
      so_sanh("k riêng so với k chung cùng ngân sách", ("svd_tung_lop_k_rieng", cau_rieng),
              ("svd_tung_lop_k_chung_tuong_duong", k_td))]
phan.append("## Bảng 4. Kiểm định Wilcoxon ghép cặp (độ chính xác tập kiểm tra, cùng hạt giống)\n\n" + bang_md(
    ["So sánh", "Chênh TB (điểm %)", "Số lần A hơn B", "p", "p < 0,05"], b4)
    + f"\n\nVới {SO_LAN} lần chạy ghép cặp, p nhỏ nhất có thể đạt là {2 / 2 ** SO_LAN:.4f}.")


# ---- Bảng 5-7: gom cụm và cặp hay lẫn (cần đã chạy experiments/phan_tich.py) ----
def so3(x):
    return f"{x.mean():.3f} ± {(x.std() if len(x) > 1 else 0.0):.3f}"


if (R / "gom_cum.csv").exists():
    g = pd.read_csv(R / "gom_cum.csv")
    b5 = [[kg, len(x), so3(x.ari_huan_luyen), so3(x.ari_kiem_tra), f"{x.thoi_gian_s.median():.1f}"]
          for kg, x in g.groupby("khong_gian", sort=False)]
    phan.append("## Bảng 5. Gom cụm k-means 10 cụm: ARI so với nhãn thật\n\n" + bang_md(
        ["Không gian", "Số lần chạy", "ARI huấn luyện", "ARI kiểm tra", "T gom cụm (s)"], b5)
        + "\n\nARI = 1 là cụm trùng hoàn toàn nhãn thật, ARI = 0 là ngang ngẫu nhiên. "
          "ARI kiểm tra: gán ảnh kiểm tra vào tâm cụm gần nhất đã học trên tập huấn luyện.")

    bang = np.load(R / "gom_cum_bang.npz")["bang_pca"]
    ten_pca = g.khong_gian.iloc[0]
    b6a = []
    for c in range(10):
        ty_le = bang[c] / bang[c].sum()
        tt = np.argsort(-ty_le)
        b6a.append([c, f"cụm {tt[0]}", f"{ty_le[tt[0]] * 100:.1f}", f"cụm {tt[1]}", f"{ty_le[tt[1]] * 100:.1f}"])
    phan.append(f"## Bảng 6a. Mỗi chữ số rơi vào những cụm nào ({ten_pca}, lần chạy 0, tập huấn luyện)\n\n"
                + bang_md(["Chữ số", "Cụm chính", "% ảnh", "Cụm thứ hai", "% ảnh"], b6a)
                + "\n\nChữ số bị tách làm hai cụm khi cả hai cột % đều lớn.")
    b6b = []
    for j in range(10):
        cot = bang[:, j]
        tong = max(int(cot.sum()), 1)
        tt = np.argsort(-cot)
        b6b.append([f"cụm {j}", tong, tt[0], f"{cot[tt[0]] / tong * 100:.1f}", tt[1], f"{cot[tt[1]] / tong * 100:.1f}"])
    phan.append(f"## Bảng 6b. Thành phần của từng cụm ({ten_pca}, lần chạy 0)\n\n"
                + bang_md(["Cụm", "Số ảnh", "Chữ số chính", "% cụm", "Chữ số thứ hai", "% cụm"], b6b)
                + "\n\nHai chữ số bị gộp làm một cụm khi cột % của chữ số thứ hai cũng lớn.")

if (R / "cap_hay_lan.csv").exists():
    c = pd.read_csv(R / "cap_hay_lan.csv")
    b7 = [[f"{int(r.that)} → {int(r.doan)}", int(r.so_anh), f"{r.ty_le_cua_lop_that * 100:.2f}",
           f"{r.sai_so_tb_lop_that:.3f}", f"{r.sai_so_tb_lop_doan:.3f}", f"{r.ty_so:.2f}",
           f"{r.ty_le_lop_doan_thang * 100:.1f}"] for r in c.itertuples()]
    phan.append("## Bảng 7. Các cặp hay lẫn và sai số dựng lại chéo\n\n" + bang_md(
        ["Thật → đoán", "Số ảnh nhầm", "% ảnh lớp thật", "Sai số TB trên lớp thật", "Sai số TB trên lớp đoán",
         "Tỉ số đoán/thật", "% ảnh lớp đoán dựng tốt hơn"], b7)
        + "\n\nSố ảnh nhầm gộp các lần chạy (k cố định); sai số dựng lại ||x - V^T V x|| của ảnh kiểm tra "
          "lần chạy 0. Tỉ số gần 1 nghĩa là không gian con của hai chữ số dựng lại ảnh gần như ngang nhau.")

van_ban = "\n\n".join(phan) + "\n"
(R / "bang_ket_qua.md").write_text(van_ban, encoding="utf-8")
print(van_ban)
print("Đã lưu results/bang_ket_qua.md")
