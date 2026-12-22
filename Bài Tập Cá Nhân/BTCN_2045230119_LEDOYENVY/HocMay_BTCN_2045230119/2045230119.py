# BTCN Hoc may - Le Do Yen Vy - MSSV 2045230119 - Bo D67 kick
# Khai bao AI: khung ma duoc tro ly AI ho tro soan; em da doc va hieu tung dong.
import time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold,
                                     cross_val_score, validation_curve)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             confusion_matrix, classification_report, f1_score)
warnings.filterwarnings("ignore")

SEED = 119                      # 4 chu so cuoi MSSV: 0119
np.random.seed(SEED)
CSV = "BTCN_2045230119.csv"
REG_TARGET, CLS_TARGET = "WarrantyCost", "nhan"

# =================== A. DU LIEU & KHAM PHA ===================
df = pd.read_csv(CSV)
print("So hang, so cot:", df.shape); print(df.dtypes)

num_cols = df.select_dtypes("number").columns.tolist()
inv = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "so_o_khuyet": df.isna().sum(),
    "ti_le_khuyet_%": (df.isna().mean()*100).round(2),
    "so_gia_tri_khac_nhau": df.nunique(),
})
desc = df[num_cols].describe().T
for c, n in [("min","nho_nhat"),("max","lon_nhat"),("mean","trung_binh"),("std","do_lech_chuan")]:
    inv[n] = desc[c]
inv["trung_vi"] = df[num_cols].median()
inv.to_csv("bang_kiem_ke.csv"); print(inv.to_string())
print("Tong o khuyet:", int(df.isna().sum().sum()))
print("Ban ghi trung lap hoan toan:", int(df.duplicated().sum()))

# Ngoai lai: IQR va z-score
rows = []
for c in [c for c in num_cols if c != CLS_TARGET]:
    s = df[c].dropna()
    if s.nunique() < 3 or s.std() == 0: continue
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    n_iqr = int(((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum())
    n_z = int((((s - s.mean())/s.std()).abs() > 3).sum())
    rows.append((c, n_iqr, n_z, "cung ket luan" if (n_iqr>0)==(n_z>0) else "khac ket luan"))
out = pd.DataFrame(rows, columns=["cot","ngoai_lai_IQR","ngoai_lai_z>3","so_sanh"])
out.to_csv("ngoai_lai.csv", index=False); print(out.to_string())

# Xu ly: bo trung lap; bo cot khuyet >50% (hoac coi 'Missing' la hang muc - tu quyet va ghi ly do);
# bo cot dinh danh; doi ngay thanh so. Dien khuyet nam TRONG pipeline (chi hoc tren train).
data = df.drop_duplicates().copy()
drop = [c for c in data.columns if data[c].isna().mean() > 0.5]
drop += [c for c in ["RefId", "VNST", "VNZIP1"] if c in data.columns]
if "PurchDate" in data.columns:
    data["PurchDate"] = pd.to_datetime(data["PurchDate"], errors="coerce").map(lambda d: d.toordinal() if pd.notna(d) else np.nan)
data = data.drop(columns=drop)
data = data.dropna(subset=[REG_TARGET, CLS_TARGET])
print("Cot bo:", drop, "| So hang con lai:", len(data))

# >= 4 bieu do khac loai
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
data[REG_TARGET].plot.hist(bins=40, ax=ax[0,0]); ax[0,0].set(title="Phan bo WarrantyCost", xlabel="WarrantyCost (USD)", ylabel="So xe")
data[CLS_TARGET].value_counts().sort_index().plot.bar(ax=ax[0,1]); ax[0,1].set(title="Ti le lop nhan", xlabel="nhan (0=tot, 1=xe hong)", ylabel="So xe")
data.boxplot(column=REG_TARGET, by=CLS_TARGET, ax=ax[1,0]); ax[1,0].set(title="WarrantyCost theo nhan", xlabel="nhan", ylabel="WarrantyCost (USD)")
ncols = [c for c in data.select_dtypes("number").columns if c not in (CLS_TARGET,)]
corr = data[ncols].corr()
im = ax[1,1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); fig.colorbar(im, ax=ax[1,1])
ax[1,1].set_xticks(range(len(ncols))); ax[1,1].set_xticklabels(ncols, rotation=90, fontsize=6)
ax[1,1].set_yticks(range(len(ncols))); ax[1,1].set_yticklabels(ncols, fontsize=6); ax[1,1].set_title("Tuong quan Pearson")
plt.tight_layout(); plt.savefig("hinh_A.png", dpi=130); plt.close()
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
print("Cap tuong quan manh |r|>0.7:\n", pairs[pairs.abs() > 0.7].sort_values(key=abs, ascending=False))

# Tien xu ly chung
def make_pre(X):
    n = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in n and X[c].nunique() <= 20]   # cot hang muc it lop
    return ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), n),
        ("c", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])

# =================== B. HOI QUY ===================
Xr = data.drop(columns=[REG_TARGET, CLS_TARGET]); yr = data[REG_TARGET]
Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
models = {"LinearRegression": LinearRegression()}
for a in [0.1, 1, 10, 100]: models[f"Ridge a={a}"] = Ridge(alpha=a)
for a in [0.01, 0.1, 1, 10]: models[f"Lasso a={a}"] = Lasso(alpha=a, max_iter=20000)
reg_rows, reg_fit = [], {}
for name, m in models.items():
    p = Pipeline([("pre", make_pre(Xtr)), ("m", m)])
    t0 = time.time(); p.fit(Xtr, ytr); tt = time.time()-t0
    pr = p.predict(Xte); mse = mean_squared_error(yte, pr)
    cv = cross_val_score(Pipeline([("pre", make_pre(Xtr)), ("m", m)]), Xtr, ytr, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2")
    reg_rows.append([name, mse, np.sqrt(mse), mean_absolute_error(yte, pr), r2_score(yte, pr), cv.mean(), cv.std(), tt])
    reg_fit[name] = pr
reg = pd.DataFrame(reg_rows, columns=["mo_hinh","MSE","RMSE","MAE","R2_test","R2_CV_tb","R2_CV_std","thoi_gian_s"])
reg.to_csv("ket_qua_hoi_quy.csv", index=False); print(reg.round(4).to_string())
best = reg.sort_values("R2_test").iloc[-1]["mo_hinh"]; pr = reg_fit[best]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(yte, pr, s=8, alpha=.5); lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "r--")
ax[0].set(title=f"Du doan vs that ({best})", xlabel="WarrantyCost that (USD)", ylabel="WarrantyCost du doan (USD)")
ax[1].scatter(pr, yte-pr, s=8, alpha=.5); ax[1].axhline(0, c="r")
ax[1].set(title="Bieu do phan du", xlabel="Du doan (USD)", ylabel="Phan du (USD)")
plt.tight_layout(); plt.savefig("hinh_B.png", dpi=130); plt.close()

# =================== C. PHAN LOP ===================
print("Ti le lop nhan:\n", data[CLS_TARGET].value_counts(normalize=True))
Xc = data.drop(columns=[CLS_TARGET]); yc = data[CLS_TARGET]
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.2, random_state=SEED, stratify=yc)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
clfs = {"LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=SEED, n_jobs=-1)}
cls_rows = []
for name, m in clfs.items():
    mk = lambda: Pipeline([("pre", make_pre(Xtr)), ("m", m)])
    f1 = cross_val_score(mk(), Xtr, ytr, cv=skf, scoring="f1_macro")
    auc = cross_val_score(mk(), Xtr, ytr, cv=skf, scoring="roc_auc")
    p = mk(); t0 = time.time(); p.fit(Xtr, ytr); tt = time.time()-t0
    yp = p.predict(Xte)
    print(name, "\n", confusion_matrix(yte, yp), "\n", classification_report(yte, yp))
    cls_rows.append([name, f1.mean(), f1.std(), auc.mean(), auc.std(), f1_score(yte, yp, average="macro"), tt])
cls = pd.DataFrame(cls_rows, columns=["mo_hinh","F1macro_CV_tb","F1macro_CV_std","AUC_CV_tb","AUC_CV_std","F1macro_test","thoi_gian_s"])
print(cls.round(4).to_string())

# =================== D. DUONG CONG KIEM CHUNG ===================
depths = [1, 2, 3, 5, 8, 12, 16]
pipe = Pipeline([("pre", make_pre(Xtr)), ("m", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1))])
tr_s, cv_s = validation_curve(pipe, Xtr, ytr, param_name="m__max_depth", param_range=depths, cv=skf, scoring="f1_macro")
plt.figure(figsize=(7, 5))
plt.plot(depths, tr_s.mean(1), "o-", label="Train"); plt.plot(depths, cv_s.mean(1), "s-", label="CV 5-fold")
plt.fill_between(depths, cv_s.mean(1)-cv_s.std(1), cv_s.mean(1)+cv_s.std(1), alpha=.2)
plt.xlabel("max_depth (RandomForest)"); plt.ylabel("F1 macro"); plt.title("Duong cong kiem chung"); plt.legend()
plt.savefig("hinh_D.png", dpi=130); plt.close()
print(pd.DataFrame({"depth": depths, "train": tr_s.mean(1), "cv": cv_s.mean(1)}).round(4))

# Bang tong hop
final = pd.concat([
    reg.rename(columns={"R2_CV_tb":"do_do_chinh_tb","R2_CV_std":"do_lech_chuan_CV"})[["mo_hinh","do_do_chinh_tb","do_lech_chuan_CV","thoi_gian_s"]].assign(do_do="R2 (CV)"),
    cls.rename(columns={"F1macro_CV_tb":"do_do_chinh_tb","F1macro_CV_std":"do_lech_chuan_CV"})[["mo_hinh","do_do_chinh_tb","do_lech_chuan_CV","thoi_gian_s"]].assign(do_do="F1 macro (CV)")])
final.to_csv("bang_tong_hop.csv", index=False); print(final.round(4).to_string())
