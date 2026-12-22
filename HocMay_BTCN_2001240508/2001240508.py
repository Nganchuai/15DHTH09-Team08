# -*- coding: utf-8 -*-
"""
BÀI TẬP CÁ NHÂN – HỌC MÁY – LỚP 15DHTH09 – HK1 2026-2027
Sinh viên : Trương Quốc Toản      MSSV: 2001240508
Bộ dữ liệu: D59 – ilpd (UCI Indian Liver Patient Dataset)
File      : BTCN_2001240508.csv
Phần B    : biến mục tiêu hồi quy  = V8
Phần C    : biến mục tiêu phân lớp = nhan

Cách chạy : đặt file BTCN_2001240508.csv cùng thư mục với file này, rồi
            python 2001240508.py
            (hoặc: python 2001240508.py <đường_dẫn_tới_file_csv>)
Kết quả   : bảng (.csv) và hình (.png) được ghi vào thư mục "ketqua"
            nằm cạnh file này; các số liệu chính được in ra màn hình.

Ghi chú   : mọi con số (trừ cột thời gian huấn luyện) giống hệt nhau ở
            mỗi lần chạy, vì hạt giống ngẫu nhiên được đặt ở đầu file và
            truyền vào mọi bước có yếu tố ngẫu nhiên.
"""

# THƯ VIỆN, HẠT GIỐNG, ĐƯỜNG DẪN ------------------------------------
import random
import sys
import time
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      
import matplotlib.pyplot as plt

from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold,
                                     cross_val_score, cross_validate,
                                     validation_curve)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             f1_score, accuracy_score, balanced_accuracy_score,
                             roc_auc_score, confusion_matrix, classification_report)

SEED = 508          # bốn chữ số cuối MSSV 2001240508 là "0508" -> số 508
random.seed(SEED)
np.random.seed(SEED)

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
args = [a for a in sys.argv[1:] if a.lower().endswith(".csv")]
CSV = Path(args[0]) if args else BASE / "BTCN_2001240508.csv"
OUT = BASE / "ketqua"
OUT.mkdir(exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix",
                     "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
                     "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
                     "legend.labelcolor": "black"})
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
W = 6.3  # bề rộng hình (inch) = bề rộng trang A4 trừ lề

def tieu_de(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# %% PHẦN A. CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ ---------------------------------
tieu_de("PHẦN A1. ĐỌC DỮ LIỆU GỐC")
raw = pd.read_csv(CSV)
print("Số hàng, số cột:", raw.shape)
print("Kiểu từng cột:\n", raw.dtypes)

tieu_de("PHẦN A2. BẢNG KIỂM KÊ CHẤT LƯỢNG (trên file gốc)")
cot_so = raw.select_dtypes("number").columns.tolist()
kiem_ke = pd.DataFrame({
    "kieu": raw.dtypes.astype(str),
    "so_o_khuyet": raw.isna().sum(),
    "ti_le_khuyet_%": (raw.isna().mean() * 100).round(2),
    "so_gia_tri_khac_nhau": raw.nunique(),          # không tính ô khuyết
}).join(raw[cot_so].agg(["min", "max", "mean", "median", "std"]).T)  # std mẫu (ddof=1)
kiem_ke.index.name = "cot"
print(kiem_ke.round(4).to_string())
print("Tổng số bản ghi trùng lặp hoàn toàn:", raw.duplicated().sum())
kiem_ke.round(4).to_csv(OUT / "bang_kiem_ke.csv", encoding="utf-8-sig")

tieu_de("PHẦN A3. NGOẠI LAI: QUY TẮC 1,5×IQR VÀ ĐIỂM Z (|z| > 3)")
dac_trung_so = ["V1", "V4", "V5", "V6", "V8", "V9"]
dong = []
for c in dac_trung_so:
    s = raw[c].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    m_iqr = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
    m_z = ((s - s.mean()) / s.std()).abs() > 3
    dong.append(dict(cot=c, Q1=q1, Q3=q3, can_duoi=q1 - 1.5 * iqr, can_tren=q3 + 1.5 * iqr,
                     IQR_ngoai_lai=int(m_iqr.sum()), Z_ngoai_lai=int(m_z.sum()),
                     ca_hai=int((m_iqr & m_z).sum())))
ngoai_lai = pd.DataFrame(dong)
print(ngoai_lai.round(3).to_string(index=False))
ngoai_lai.round(3).to_csv(OUT / "bang_ngoai_lai.csv", index=False, encoding="utf-8-sig")

tieu_de("PHẦN A4. XỬ LÝ DỮ LIỆU")
d = raw.drop_duplicates().reset_index(drop=True)          # (1) bỏ dòng trùng lặp
print("Sau khi bỏ trùng lặp:", d.shape)
loi_V9 = d["V9"] > d["V8"]                                # (2) albumin > protein toàn phần: vô lý
print("Số giá trị V9 (albumin) lớn hơn V8 (protein toàn phần):", int(loi_V9.sum()),
      d.loc[loi_V9, "V9"].round(2).tolist())
d_truoc_sua = d.copy()                                    # giữ lại để vẽ hình 4
d.loc[loi_V9, "V9"] = np.nan                              # -> coi là ô khuyết
print("Ô khuyết còn lại (sẽ điền trong Pipeline, chỉ học từ tập huấn luyện):")
print(d.isna().sum().to_dict())
print("SỐ HÀNG CÒN LẠI SAU XỬ LÝ:", len(d))
print("Tỉ lệ lớp nhan:", d["nhan"].value_counts(normalize=True).round(4).to_dict())

tieu_de("PHẦN A5. TƯƠNG QUAN GIỮA CÁC ĐẶC TRƯNG")
dt = d.copy()
dt["V2_nam"] = (dt["V2"] == "Male").astype(float).where(dt["V2"].notna())
cot_tq = dac_trung_so + ["V2_nam", "nhan"]
pearson = dt[cot_tq].corr(method="pearson")
spearman = dt[cot_tq].corr(method="spearman")
print("Spearman:\n", spearman.round(2).to_string())
cap = sorted(((abs(spearman.loc[a, b]), a, b) for a, b in itertools.combinations(cot_tq, 2)), reverse=True)[:5]
print("5 cặp tương quan mạnh nhất (Spearman | Pearson):")
for _, a, b in cap:
    print(f"  {a:7s}-{b:7s}  {spearman.loc[a, b]:+.2f} | {pearson.loc[a, b]:+.2f}")

# ---- Các biểu đồ phần A ----
# Hình 1: histogram biến mục tiêu hồi quy
fig, ax = plt.subplots(figsize=(W, 2.8))
ax.hist(d["V8"], bins=25, color="#4C72B0", edgecolor="white")
ax.axvline(d["V8"].median(), color="#333333", ls="--", lw=1)
ax.text(d["V8"].median() + 0.08, ax.get_ylim()[1] * 0.9, f"trung vị = {d['V8'].median():.1f}", fontsize=8)
ax.set_xlabel("Protein toàn phần V8 (g/dL)")
ax.set_ylabel("Số bệnh nhân (người)")
ax.set_title("Biến mục tiêu hồi quy V8 phân phối gần đối xứng quanh 6,5 g/dL")
fig.savefig(OUT / "hinh1_hist_V8.png"); plt.close(fig)

# Hình 2: boxplot ba chỉ số men gan (thang log)
fig, ax = plt.subplots(figsize=(W, 2.8))
ax.boxplot([d["V4"], d["V5"], d["V6"].dropna()], orientation="horizontal", widths=0.5,
           flierprops=dict(marker="o", ms=3, alpha=0.5, mfc="#C44E52", mec="none"),
           medianprops=dict(color="black"))
ax.set_yticks([1, 2, 3], ["V4 bilirubin trực tiếp\n(mg/dL)", "V5 phosphatase kiềm\n(IU/L)",
                          "V6 men gan ALT\n(IU/L)"])
ax.set_xscale("log")
ax.set_xlabel("Giá trị xét nghiệm (thang log, đơn vị theo từng cột)")
ax.set_title("Ba chỉ số men gan lệch phải mạnh, nhiều điểm vượt râu 1,5×IQR")
fig.savefig(OUT / "hinh2_box_men.png"); plt.close(fig)

# Hình 3: biểu đồ cột tỉ lệ nhãn theo giới tính
ct = pd.crosstab(d["V2"].fillna("Thiếu").replace({"Male": "Nam", "Female": "Nữ"}), d["nhan"]).loc[["Nam", "Nữ", "Thiếu"]]
fig, ax = plt.subplots(figsize=(W, 2.8))
x = np.arange(len(ct)); w = 0.38
b1 = ax.bar(x - w / 2, ct[1], w, color="#4C72B0", label="nhãn 1")
b2 = ax.bar(x + w / 2, ct[2], w, color="#DD8452", hatch="//", edgecolor="white", label="nhãn 2")
ax.bar_label(b1, fontsize=7, padding=1); ax.bar_label(b2, fontsize=7, padding=1)
ax.set_xticks(x, ct.index)
ax.set_xlabel("Giới tính (V2)"); ax.set_ylabel("Số bệnh nhân (người)")
ax.set_title("Nhãn 1 chiếm khoảng 70% ở cả nam lẫn nữ: dữ liệu mất cân bằng")
ax.legend(loc="upper right")
fig.savefig(OUT / "hinh3_bar_nhan.png"); plt.close(fig)

# Hình 4: phân tán V9 – V8, đánh dấu 3 giá trị lỗi
fig, ax = plt.subplots(figsize=(W, 3.0))
m = d_truoc_sua["V9"] > d_truoc_sua["V8"]
ax.scatter(d_truoc_sua.loc[~m, "V9"], d_truoc_sua.loc[~m, "V8"], s=10, alpha=0.5, color="#4C72B0", label="hợp lệ")
ax.scatter(d_truoc_sua.loc[m, "V9"], d_truoc_sua.loc[m, "V8"], s=40, marker="s", facecolors="none",
           edgecolors="#C44E52", lw=1.3, label=f"lỗi: V9 > V8 ({int(m.sum())} dòng)")
ax.plot([0, 18], [0, 18], ls=":", color="grey", lw=1)
ax.text(9.6, 9.0, "V8 = V9", fontsize=7, color="black")
ax.set_xlim(0.5, 18.5); ax.set_ylim(2.5, 10)
ax.set_xlabel("Albumin V9 (g/dL)"); ax.set_ylabel("Protein toàn phần V8 (g/dL)")
ax.set_title("V8 tăng theo V9; 3 giá trị albumin vượt protein toàn phần là lỗi")
ax.legend(loc="lower right")
fig.savefig(OUT / "hinh4_scatter_V9_V8.png"); plt.close(fig)

# Hình 5: heatmap tương quan Spearman
C = spearman.loc[cot_tq, cot_tq].values
fig, ax = plt.subplots(figsize=(W, 4.6))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.6)   # màu nhạt để chữ đen dễ đọc
for i in range(len(cot_tq)):
    for j in range(len(cot_tq)):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black")
ax.set_xticks(range(len(cot_tq)), cot_tq, rotation=45, ha="right")
ax.set_yticks(range(len(cot_tq)), cot_tq)
cb = fig.colorbar(im, ax=ax, fraction=0.04)
cb.set_label("Hệ số Spearman (không đơn vị)")
ax.set_title("Cặp mạnh nhất V8–V9 (0,78); các cặp còn lại đều yếu (|r| ≤ 0,42)")
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(OUT / "hinh5_heatmap_tuongquan.png"); plt.close(fig)


# %% TIỀN XỬ LÝ DÙNG CHUNG CHO PHẦN B VÀ C ---------------------------------
def tao_tien_xu_ly(cot_so):
    """Điền trung vị + chuẩn hoá cho cột số; điền giá trị phổ biến + one-hot cho V2.
    Nằm trong Pipeline nên chỉ được fit trên dữ liệu huấn luyện."""
    return ColumnTransformer([
        ("so", Pipeline([("dien", SimpleImputer(strategy="median")),
                         ("chuan", StandardScaler())]), cot_so),
        ("chu", Pipeline([("dien", SimpleImputer(strategy="most_frequent")),
                          ("ma", OneHotEncoder(drop="if_binary"))]), ["V2"]),
    ])


# %% PHẦN B. HỒI QUY V8 ------------------------------------------------------
tieu_de("PHẦN B. HỒI QUY V8")
Xr = d.drop(columns=["V8", "nhan"])                 # biến độc lập: mọi cột trừ V8 và nhan
yr = d["V8"]
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
print("Train:", Xr_tr.shape, " Test:", Xr_te.shape)
cot_so_B = ["V1", "V4", "V5", "V6", "V9"]

mo_hinh_B = {"OLS": LinearRegression()}
for a in [0.1, 1, 10, 100]:
    mo_hinh_B[f"Ridge alpha={a}"] = Ridge(alpha=a)
for a in [0.001, 0.01, 0.1, 0.5]:
    mo_hinh_B[f"Lasso alpha={a}"] = Lasso(alpha=a, max_iter=10000)

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
dong_B, da_khop_B = [], {}
for ten, mh in mo_hinh_B.items():
    pl = Pipeline([("tien_xu_ly", tao_tien_xu_ly(cot_so_B)), ("mo_hinh", mh)])
    cv = cross_val_score(pl, Xr_tr, yr_tr, cv=kf, scoring="r2")
    t0 = time.perf_counter(); pl.fit(Xr_tr, yr_tr); t = time.perf_counter() - t0
    yp = pl.predict(Xr_te)
    mse = mean_squared_error(yr_te, yp)
    he_so = pl.named_steps["mo_hinh"].coef_
    dong_B.append(dict(mo_hinh=ten, MSE=mse, RMSE=np.sqrt(mse), MAE=mean_absolute_error(yr_te, yp),
                       R2=r2_score(yr_te, yp), R2_CV_tb=cv.mean(), R2_CV_dlc=cv.std(),
                       so_he_so_khac_0=int((np.abs(he_so) > 1e-10).sum()),
                       tg_huan_luyen_ms=t * 1000))
    da_khop_B[ten] = pl
bang_B = pd.DataFrame(dong_B)
print(bang_B.round(4).to_string(index=False))
bang_B.round(4).to_csv(OUT / "bang_hoi_quy.csv", index=False, encoding="utf-8-sig")

ten_dt = da_khop_B["OLS"].named_steps["tien_xu_ly"].get_feature_names_out()
print("Hệ số (trên dữ liệu đã chuẩn hoá):")
print(pd.DataFrame({k: da_khop_B[k].named_steps["mo_hinh"].coef_
                    for k in ["OLS", "Ridge alpha=100", "Lasso alpha=0.1"]}, index=ten_dt).round(4))

# VIF: kiểm tra đa cộng tuyến trên tập huấn luyện đã chuẩn hoá
Z = pd.DataFrame(da_khop_B["OLS"].named_steps["tien_xu_ly"].transform(Xr_tr), columns=ten_dt)
vif = {c: 1 / (1 - LinearRegression().fit(Z.drop(columns=c), Z[c]).score(Z.drop(columns=c), Z[c])) for c in ten_dt}
print("VIF:", {k: round(v, 2) for k, v in vif.items()})

# Hình 6: dự đoán theo giá trị thật và phần dư (OLS)
yp = da_khop_B["OLS"].predict(Xr_te); phan_du = yr_te - yp
lo, hi = min(yr_te.min(), yp.min()) - 0.2, max(yr_te.max(), yp.max()) + 0.2
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.9))
a1.scatter(yr_te, yp, s=12, alpha=0.6, color="#4C72B0", label=f"tập kiểm tra ({len(yr_te)} dòng)")
a1.plot([lo, hi], [lo, hi], ls="--", color="grey", lw=1, label="y = x (dự đoán đúng)")
a1.set_xlim(lo, hi); a1.set_ylim(lo, hi); a1.legend(loc="upper left")
a1.set_xlabel("V8 thật (g/dL)"); a1.set_ylabel("V8 dự đoán (g/dL)")
a1.set_title(f"Dự đoán bám đường y = x (R² = {r2_score(yr_te, yp):.3f})")
a2.scatter(yp, phan_du, s=12, alpha=0.6, color="#4C72B0")
a2.axhline(0, color="grey", ls="--", lw=1)
a2.set_xlabel("V8 dự đoán (g/dL)"); a2.set_ylabel("Phần dư = thật − dự đoán (g/dL)")
a2.set_title("Phần dư rải đều quanh 0")
a1.text(-0.18, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=10)
a2.text(-0.18, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "hinh6_hoiquy_OLS.png"); plt.close(fig)


# %% PHẦN C. PHÂN LỚP nhan ---------------------------------------------------
tieu_de("PHẦN C. PHÂN LỚP nhan")
Xc = d.drop(columns=["nhan"])                       # biến độc lập: mọi cột trừ nhan
yc = d["nhan"]
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.2, random_state=SEED, stratify=yc)
print("Tỉ lệ lớp toàn bộ:", yc.value_counts().to_dict(), yc.value_counts(normalize=True).round(4).to_dict())
print("Train:", yc_tr.value_counts().to_dict(), " Test:", yc_te.value_counts().to_dict())
cot_so_C = ["V1", "V4", "V5", "V6", "V8", "V9"]

def pl_C(mh):
    return Pipeline([("tien_xu_ly", tao_tien_xu_ly(cot_so_C)), ("mo_hinh", mh)])

mo_hinh_C = {
    "Dummy (luôn đoán nhãn 1)": DummyClassifier(strategy="most_frequent"),
    "Hồi quy logistic": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Rừng ngẫu nhiên (mặc định)": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                         random_state=SEED, n_jobs=1),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
DO_DO = {"f1_macro": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc"}

def danh_gia_C(ten, pl):
    cv = cross_validate(pl, Xc_tr, yc_tr, cv=skf, scoring=DO_DO, return_train_score=True)
    t0 = time.perf_counter(); pl.fit(Xc_tr, yc_tr); t = time.perf_counter() - t0
    yp = pl.predict(Xc_te); pr = pl.predict_proba(Xc_te)[:, 1]     # xác suất nhãn 2
    print(f"\n{ten} – ma trận nhầm lẫn (hàng = thật 1,2; cột = dự đoán 1,2):")
    print(confusion_matrix(yc_te, yp, labels=[1, 2]))
    print(classification_report(yc_te, yp, digits=3, zero_division=0))
    return dict(mo_hinh=ten,
                F1macro_CV_tb=cv["test_f1_macro"].mean(), F1macro_CV_dlc=cv["test_f1_macro"].std(),
                F1macro_train_CV=cv["train_f1_macro"].mean(),
                Acc_CV_tb=cv["test_accuracy"].mean(), Acc_CV_dlc=cv["test_accuracy"].std(),
                AUC_CV_tb=cv["test_roc_auc"].mean(), AUC_CV_dlc=cv["test_roc_auc"].std(),
                F1macro_test=f1_score(yc_te, yp, average="macro"), Acc_test=accuracy_score(yc_te, yp),
                BalAcc_test=balanced_accuracy_score(yc_te, yp), AUC_test=roc_auc_score(yc_te, pr),
                tg_huan_luyen_ms=t * 1000)

dong_C, da_khop_C = [], {}
for ten, mh in mo_hinh_C.items():
    pl = pl_C(mh)
    dong_C.append(danh_gia_C(ten, pl))
    da_khop_C[ten] = pl

# Hình 7: ma trận nhầm lẫn của hai thuật toán
fig, axes = plt.subplots(1, 2, figsize=(W, 2.9))
for ax, ten, chu in zip(axes, ["Hồi quy logistic", "Rừng ngẫu nhiên (mặc định)"], "ab"):
    cm = confusion_matrix(yc_te, da_khop_C[ten].predict(Xc_te), labels=[1, 2])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1.6 * cm.max())   # màu nhạt để chữ đen dễ đọc
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9, color="black")
    ax.set_xticks([0, 1], ["nhãn 1", "nhãn 2"]); ax.set_yticks([0, 1], ["nhãn 1", "nhãn 2"])
    ax.set_xlabel("Nhãn dự đoán (số bệnh nhân)"); ax.set_ylabel("Nhãn thật (số bệnh nhân)")
    ax.set_title(f"{ten.split(' (')[0]}: bắt {cm[1, 1]}/{cm[1].sum()} ca nhãn 2")
    ax.text(-0.25, 1.02, chu, transform=ax.transAxes, fontweight="bold", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(OUT / "hinh7_ma_tran_nham_lan.png"); plt.close(fig)


# %% PHẦN D. ĐƯỜNG CONG KIỂM CHỨNG, BẢNG TỔNG HỢP ---------------------------
tieu_de("PHẦN D1. ĐƯỜNG CONG KIỂM CHỨNG: max_depth CỦA RỪNG NGẪU NHIÊN")
do_sau = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
diem_tr, diem_cv = validation_curve(
    pl_C(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1)),
    Xc_tr, yc_tr, param_name="mo_hinh__max_depth", param_range=do_sau, cv=skf, scoring="f1_macro")
vc = pd.DataFrame({"max_depth": do_sau, "F1_train_tb": diem_tr.mean(1), "F1_CV_tb": diem_cv.mean(1),
                   "F1_CV_dlc": diem_cv.std(1), "khoang_cach": diem_tr.mean(1) - diem_cv.mean(1)})
print(vc.round(4).to_string(index=False))
vc.round(4).to_csv(OUT / "bang_duong_cong_kiem_chung.csv", index=False, encoding="utf-8-sig")
i_tot = int(vc["F1_CV_tb"].idxmax())
DEPTH_CHON = do_sau[i_tot]
print("max_depth chọn (điểm F1-macro kiểm định chéo cao nhất):", DEPTH_CHON)
# Vùng dưới khớp: bên trái điểm chọn, điểm CV thấp hơn mức cao nhất quá 0,02 (cả train lẫn CV đều thấp).
# Vùng quá khớp: bên phải điểm chọn, điểm CV thấp hơn mức cao nhất quá 0,02 trong khi điểm train tiến tới 1.
nguong = vc["F1_CV_tb"].max() - 0.02
duoi_khop = [k for k in do_sau[:i_tot] if vc.set_index("max_depth").loc[k, "F1_CV_tb"] < nguong]
qua_khop = [k for k in do_sau[i_tot + 1:] if vc.set_index("max_depth").loc[k, "F1_CV_tb"] < nguong]
print("Vùng dưới khớp (max_depth):", duoi_khop, " Vùng quá khớp (max_depth):", qua_khop)

# Hình 8: đường cong kiểm chứng
fig, ax = plt.subplots(figsize=(W, 3.0))
ax.plot(do_sau, vc["F1_train_tb"], "o-", color="#DD8452", ms=4, label="điểm huấn luyện")
ax.plot(do_sau, vc["F1_CV_tb"], "s-", color="#4C72B0", ms=4, label="điểm kiểm định chéo (±1 đlc)")
ax.fill_between(do_sau, vc["F1_CV_tb"] - vc["F1_CV_dlc"], vc["F1_CV_tb"] + vc["F1_CV_dlc"],
                color="#4C72B0", alpha=0.15, lw=0)
if duoi_khop:
    ax.axvspan(0.5, max(duoi_khop) + 0.5, color="grey", alpha=0.15, lw=0)
    ax.text(0.7, 0.97, "dưới khớp:\ncả hai điểm thấp", transform=ax.get_xaxis_transform(),
            va="top", fontsize=7, color="black")
if qua_khop:
    ax.axvspan(min(qua_khop) - 0.5, do_sau[-1] + 0.5, color="#C44E52", alpha=0.08, lw=0)
    ax.text(min(qua_khop) - 0.3, 0.97, "quá khớp: điểm train → 1,\nđiểm CV giảm", transform=ax.get_xaxis_transform(),
            va="top", fontsize=7, color="black")
ax.axvline(DEPTH_CHON, color="black", ls=":", lw=1)
ax.text(DEPTH_CHON + 0.2, 0.05, f"chọn max_depth = {DEPTH_CHON}",
        transform=ax.get_xaxis_transform(), fontsize=8)
ax.set_xlim(0.5, do_sau[-1] + 0.5)
ax.set_ylim(0.45, 1.15)
ax.set_xticks(do_sau)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("Độ sâu tối đa của cây max_depth (số tầng)")
ax.set_ylabel("F1-macro (không đơn vị)")
ax.set_title("Rừng ngẫu nhiên: khoảng cách train – kiểm định chéo tăng nhanh khi cây sâu hơn")
ax.legend(loc="center right")
fig.savefig(OUT / "hinh8_duong_cong_kiem_chung.png"); plt.close(fig)

# Rừng ngẫu nhiên với max_depth đã chọn
ten_rf = f"Rừng ngẫu nhiên (max_depth={DEPTH_CHON})"
pl = pl_C(RandomForestClassifier(n_estimators=300, max_depth=DEPTH_CHON, class_weight="balanced",
                                 random_state=SEED, n_jobs=1))
dong_C.append(danh_gia_C(ten_rf, pl))
da_khop_C[ten_rf] = pl
bang_C = pd.DataFrame(dong_C)
print(bang_C.round(4).to_string(index=False))
bang_C.round(4).to_csv(OUT / "bang_phan_lop.csv", index=False, encoding="utf-8-sig")

tieu_de("PHẦN D2. BẢNG TỔNG HỢP MỌI MÔ HÌNH")
tong_hop = pd.concat([
    pd.DataFrame({"phan": "B – hồi quy V8", "mo_hinh": bang_B["mo_hinh"],
                  "do_do_chinh": "R² (KFold 5 phần trên train)",
                  "CV_tb": bang_B["R2_CV_tb"], "CV_dlc": bang_B["R2_CV_dlc"],
                  "tren_tap_kiem_tra": bang_B["R2"], "tg_huan_luyen_ms": bang_B["tg_huan_luyen_ms"]}),
    pd.DataFrame({"phan": "C – phân lớp nhan", "mo_hinh": bang_C["mo_hinh"],
                  "do_do_chinh": "F1-macro (Stratified 5 phần trên train)",
                  "CV_tb": bang_C["F1macro_CV_tb"], "CV_dlc": bang_C["F1macro_CV_dlc"],
                  "tren_tap_kiem_tra": bang_C["F1macro_test"], "tg_huan_luyen_ms": bang_C["tg_huan_luyen_ms"]}),
], ignore_index=True)
print(tong_hop.round(4).to_string(index=False))
tong_hop.round(4).to_csv(OUT / "bang_tong_hop.csv", index=False, encoding="utf-8-sig")

tot_B = bang_B.loc[bang_B["R2_CV_tb"].idxmax(), "mo_hinh"]
tot_C = bang_C.loc[bang_C["F1macro_CV_tb"].idxmax(), "mo_hinh"]
print("\nHồi quy – mô hình có R² kiểm định chéo cao nhất:", tot_B)
print("Phân lớp – mô hình có F1-macro kiểm định chéo cao nhất:", tot_C)
print("\nXong. Bảng và hình nằm trong:", OUT)
