"""B2: Khám phá và trực quan hoá MNIST. Sinh 6 hình khác loại vào results/hinh/.

Chạy từ thư mục gốc dự án:  python analysis/kham_pha.py
"""
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.nap import nap_mnist, chia_chuan
from experiments.cau_hinh import HAT_GIONG

THU_MUC_HINH = GOC / "results" / "hinh"
THU_MUC_HINH.mkdir(parents=True, exist_ok=True)


def luu(fig, ten):
    duong_dan = THU_MUC_HINH / ten
    fig.savefig(duong_dan, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> đã lưu {duong_dan.relative_to(GOC)}")


def main():
    X, y = nap_mnist()
    X_tr, X_te, y_tr, y_te = chia_chuan(X, y)  # chỉ khám phá trên tập huấn luyện
    rng = np.random.default_rng(HAT_GIONG)

    # ---- Hình 1: lưới 10 x 10 ảnh mẫu (mỗi hàng một chữ số) ----
    print("Hình 1: lưới ảnh mẫu")
    fig, truc = plt.subplots(10, 10, figsize=(8, 8))
    for c in range(10):
        chi_so = rng.choice(np.where(y_tr == c)[0], 10, replace=False)
        for j, i in enumerate(chi_so):
            truc[c, j].imshow(X_tr[i].reshape(28, 28), cmap="gray_r")
            truc[c, j].axis("off")
        truc[c, 0].set_title(f"chữ số {c}", fontsize=7, loc="left")
    fig.suptitle("Hình 1. 10 ảnh mẫu ngẫu nhiên của mỗi chữ số (tập huấn luyện)")
    luu(fig, "01_luoi_anh_mau.png")

    # ---- Hình 2: ảnh trung bình của từng chữ số ----
    print("Hình 2: ảnh trung bình từng chữ số")
    fig, truc = plt.subplots(2, 5, figsize=(9, 4))
    for c in range(10):
        a = truc[c // 5, c % 5]
        a.imshow(X_tr[y_tr == c].mean(axis=0).reshape(28, 28), cmap="gray_r")
        a.set_title(f"chữ số {c}")
        a.set_xlabel("cột điểm ảnh (px)", fontsize=7)
        a.set_ylabel("hàng (px)", fontsize=7)
    fig.suptitle("Hình 2. Ảnh trung bình của mỗi chữ số (thang xám 0-1)")
    fig.tight_layout()
    luu(fig, "02_anh_trung_binh.png")

    # ---- Hình 3: biểu đồ cột số mẫu mỗi chữ số ----
    print("Hình 3: số mẫu mỗi chữ số")
    dem = np.bincount(y_tr, minlength=10)
    fig, a = plt.subplots(figsize=(7, 4))
    cot = a.bar(range(10), dem, color="#4C72B0", edgecolor="black")
    a.bar_label(cot, fontsize=8)
    a.axhline(len(y_tr) / 10, color="red", linestyle="--", label="mức cân bằng tuyệt đối (10%)")
    a.set_xticks(range(10))
    a.set_xlabel("Chữ số (nhãn lớp)")
    a.set_ylabel("Số ảnh huấn luyện (ảnh)")
    a.set_title("Hình 3. Phân bố lớp trong tập huấn luyện")
    a.legend()
    luu(fig, "03_so_mau_moi_chu_so.png")

    # ---- Hình 4: điểm ảnh luôn bằng 0 trên toàn bộ dữ liệu ----
    print("Hình 4: điểm ảnh luôn bằng 0")
    luon_0 = (X.max(axis=0) == 0)
    fig, a = plt.subplots(figsize=(4.5, 4.5))
    a.imshow(luon_0.reshape(28, 28), cmap="Reds")
    a.set_xlabel("Cột điểm ảnh (px)")
    a.set_ylabel("Hàng điểm ảnh (px)")
    a.set_title(f"Hình 4. Điểm ảnh luôn = 0 ({int(luon_0.sum())}/784, màu đỏ)")
    luu(fig, "04_diem_anh_luon_0.png")

    # ---- Hình 5: phân bố cường độ điểm ảnh (trục y log) ----
    print("Hình 5: phân bố cường độ điểm ảnh")
    dem_cd, mep = np.histogram(X_tr.ravel(), bins=50, range=(0, 1))
    fig, a = plt.subplots(figsize=(7, 4))
    a.bar(mep[:-1], dem_cd, width=np.diff(mep), align="edge", color="#55A868", edgecolor="black")
    a.set_yscale("log")
    a.set_xlabel("Cường độ điểm ảnh (thang 0-1, đã chia 255)")
    a.set_ylabel("Số điểm ảnh (điểm, thang log)")
    a.set_title("Hình 5. Phân bố cường độ điểm ảnh, tập huấn luyện")
    luu(fig, "05_phan_bo_cuong_do.png")

    # ---- Hình 6: phân tán PCA 2 chiều tô màu theo chữ số ----
    # PCA tự viết qua SVD, khớp CHỈ trên tập huấn luyện (không rò rỉ)
    print("Hình 6: phân tán PCA 2D")
    mu = X_tr.mean(axis=0)
    mau_pca = rng.choice(len(X_tr), 10000, replace=False)
    Xc = X_tr[mau_pca] - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    ty_le = s ** 2 / (s ** 2).sum()
    Z = Xc @ Vt[:2].T
    nhan = y_tr[mau_pca]
    fig, a = plt.subplots(figsize=(7, 6))
    sc = a.scatter(Z[:, 0], Z[:, 1], c=nhan, cmap="tab10", s=4, alpha=0.6)
    for c in range(10):  # ghi số tại tâm cụm để không chỉ dựa vào màu
        t = Z[nhan == c].mean(axis=0)
        a.text(t[0], t[1], str(c), fontsize=14, fontweight="bold",
               bbox=dict(facecolor="white", alpha=0.8, boxstyle="round"))
    a.set_xlabel(f"Thành phần chính 1 ({ty_le[0]:.1%} phương sai)")
    a.set_ylabel(f"Thành phần chính 2 ({ty_le[1]:.1%} phương sai)")
    a.set_title("Hình 6. Phân tán PCA 2D của 10.000 ảnh huấn luyện")
    fig.colorbar(sc, ax=a, label="Chữ số")
    luu(fig, "06_phan_tan_pca2d.png")

    # ---- Số liệu thật để viết nhận xét trong báo cáo ----
    print("\nSỐ LIỆU ĐỂ VIẾT NHẬN XÉT (chép vào báo cáo):")
    print(f"  Lớp đông nhất: chữ số {dem.argmax()} ({dem.max()} ảnh); "
          f"ít nhất: chữ số {dem.argmin()} ({dem.min()} ảnh); "
          f"tỉ lệ đông/ít = {dem.max() / dem.min():.2f}")
    print(f"  Điểm ảnh luôn = 0 trên toàn bộ 70.000 ảnh: {int(luon_0.sum())}/784 "
          f"({luon_0.mean():.1%})")
    print(f"  Tỉ lệ điểm ảnh bằng đúng 0 (tập huấn luyện): {(X_tr == 0).mean():.1%}")
    print(f"  Tỉ lệ điểm ảnh > 0,9 (nét đậm): {(X_tr > 0.9).mean():.1%}")
    print(f"  PCA 2 thành phần giữ {ty_le[:2].sum():.1%} phương sai; "
          f"10 thành phần giữ {ty_le[:10].sum():.1%}")
    tam = np.array([Z[nhan == c].mean(axis=0) for c in range(10)])
    cach = np.linalg.norm(tam[:, None] - tam[None], axis=2)
    np.fill_diagonal(cach, np.inf)
    i, j = np.unravel_index(cach.argmin(), cach.shape)
    print(f"  Hai tâm cụm gần nhau nhất trên mặt phẳng PCA 2D: chữ số {i} và {j}")


if __name__ == "__main__":
    main()
