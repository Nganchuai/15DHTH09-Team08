# ============================================================
# PHẦN A (THÀNH VIÊN 1) + PHẦN B - MẢNG PHÂN LỚP (THÀNH VIÊN 2)
# File gộp - chạy từ đầu đến cuối trong 1 notebook
# ============================================================

# %% [1] IMPORT & THIẾT LẬP (gộp từ cả 2 thành viên, bỏ phần trùng)
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, validation_curve
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

RANDOM_STATE = 42
MAU_LOP = ['#377eb8', '#e41a1c']   # màu cố định: lớp đầu = xanh, lớp sau = đỏ (dùng cho mọi biểu đồ)
np.random.seed(RANDOM_STATE)

# %% [2] TẢI DỮ LIỆU
d = fetch_openml("gina_agnostic", version=1, as_frame=True, parser="auto")
X, y = d.data, d.target

print("Kích thước X:", X.shape)          # đề bài ghi 3.468 x 970
print("Đối chiếu đề bài:", "KHỚP" if X.shape == (3468, 970) else f"LỆCH, đề ghi (3468, 970), tải được {X.shape}")
print("Phân bố nhãn y:")
print(y.value_counts())
print("\n--- Mô tả gốc (đọc để viết lại bằng lời của nhóm) ---")
print(d.DESCR[:2000])

# Mã hoá nhãn về 0/1 (dùng cho biểu đồ và mô hình)
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("\nÁnh xạ nhãn:", dict(zip(le.classes_, le.transform(le.classes_))))

# %% [3] BẢNG KIỂM KÊ (tóm tắt vì có 970 cột)
n_missing = int(X.isnull().sum().sum())
print("Tổng giá trị khuyết:", n_missing)
print("Số cột có khuyết:", int((X.isnull().sum() > 0).sum()))
print("\nKiểu dữ liệu:")
print(X.dtypes.value_counts())

desc = X.describe().T
print("\nThống kê mô tả tổng hợp trên 970 cột (mean/std/min/max của từng cột):")
print(desc[['mean', 'std', 'min', 'max']].describe())

n_unique = X.nunique()
print("\nSố giá trị khác nhau trung bình mỗi cột:", round(n_unique.mean(), 1))
print("Số cột hằng số (chỉ 1 giá trị):", int((n_unique == 1).sum()))
print("Số cột nhị phân (2 giá trị):", int((n_unique == 2).sum()))
print("Tỉ lệ số 0 trung bình toàn bảng:", round(float((X == 0).mean().mean()), 4))
print("Số dòng trùng lặp:", int(X.duplicated().sum()))

# Bảng kiểm kê đầy đủ 970 cột (đưa vào phụ lục báo cáo)
inventory = pd.DataFrame({
    "kieu_du_lieu": X.dtypes.astype(str),
    "so_gia_tri_khac_nhau": n_unique,
    "so_o_khuyet": X.isnull().sum(),
}).join(desc[['mean', 'std', 'min', '25%', '50%', '75%', 'max']])
inventory.to_csv("bang_kiem_ke_970_cot.csv", encoding="utf-8-sig")
print("Đã lưu bang_kiem_ke_970_cot.csv")

# %% [4] TỈ LỆ LỚP — Biểu đồ 1/6
class_counts = y.value_counts()
print(class_counts)
print("Tỉ lệ %:\n", (class_counts / len(y) * 100).round(2))

plt.figure(figsize=(5, 4))
class_counts.plot(kind='bar', color=['#377eb8', '#e41a1c'])
plt.title("Biểu đồ 1: Phân bố lớp - gina_agnostic")
plt.xlabel("Lớp")
plt.ylabel("Số lượng mẫu")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("bieu_do_1_ti_le_lop.png", dpi=150)
plt.show()

# %% [5] HISTOGRAM — Biểu đồ 2/6
# Lấy 3 cột đầu để xem hình dạng phân phối (dữ liệu ẩn danh nên chọn tuỳ ý)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for i, col in enumerate(X.columns[:3]):
    axes[i].hist(X[col], bins=30, color='#4daf4a')
    axes[i].set_title(f"Biểu đồ 2.{i+1}: Phân phối {col}")
    axes[i].set_xlabel("Giá trị")
    axes[i].set_ylabel("Tần suất")
plt.tight_layout()
plt.savefig("bieu_do_2_histogram.png", dpi=150)
plt.show()

# %% [6] BOXPLOT phát hiện ngoại lai — Biểu đồ 3/6
fig, ax = plt.subplots(figsize=(8, 4))
X.iloc[:, :10].boxplot(ax=ax)
ax.set_title("Biểu đồ 3: Boxplot 10 đặc trưng đầu - phát hiện ngoại lai")
ax.set_ylabel("Giá trị")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("bieu_do_3_boxplot.png", dpi=150)
plt.show()

# Định lượng ngoại lai theo quy tắc IQR (1.5 x IQR) trên toàn bộ 970 cột
Q1, Q3 = X.quantile(0.25), X.quantile(0.75)
IQR = Q3 - Q1
is_outlier = (X.lt(Q1 - 1.5 * IQR)) | (X.gt(Q3 + 1.5 * IQR))
outlier_ratio = is_outlier.mean()
print("Tỉ lệ ngoại lai (IQR) trung bình mỗi cột: %.2f%%" % (outlier_ratio.mean() * 100))
print("Số cột có > 5%% ngoại lai: %d" % int((outlier_ratio > 0.05).sum()))
rows_with_outlier = int(is_outlier.any(axis=1).sum())
print("Số bản ghi có ít nhất 1 ô ngoại lai: %d / %d (%.1f%%)"
      % (rows_with_outlier, len(X), rows_with_outlier / len(X) * 100))
print("Số bản ghi bị xoá/sửa: 0 (giữ nguyên)")
# Quyết định: GIỮ ngoại lai (dữ liệu ẩn danh, không đủ cơ sở để coi là lỗi);
# StandardScaler không loại bỏ ngoại lai -> ghi rõ trong báo cáo.

# %% [7] HEATMAP TƯƠNG QUAN — Biểu đồ 4/6
# Ma trận 970x970 quá lớn để vẽ -> minh hoạ bằng 30 cột đầu
corr_sample = X.iloc[:, :30].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr_sample, cmap='coolwarm', center=0)
plt.title("Biểu đồ 4: Ma trận tương quan (mẫu 30 cột đầu)")
plt.tight_layout()
plt.savefig("bieu_do_4_heatmap.png", dpi=150)
plt.show()

# Thống kê tương quan trên TOÀN BỘ 970 cột (cột hằng số cho NaN -> bị bỏ qua)
print("Đang tính ma trận tương quan đầy đủ...")
full_corr = X.corr().abs().values
iu = np.triu_indices_from(full_corr, k=1)
vals = full_corr[iu]
mask = ~np.isnan(vals) & (vals > 0.9)
cols = X.columns
high_corr_pairs = [(cols[i], cols[j], float(v))
                   for i, j, v in zip(iu[0][mask], iu[1][mask], vals[mask])]
print(f"Số cặp cột có |tương quan| > 0.9: {len(high_corr_pairs)}")
print(f"|tương quan| trung bình giữa mọi cặp cột: {np.nanmean(vals):.4f}")
pd.DataFrame(high_corr_pairs, columns=["cot_1", "cot_2", "abs_r"]) \
    .sort_values("abs_r", ascending=False).to_csv("cap_tuong_quan_tren_0.9.csv", index=False)
print("Đã lưu cap_tuong_quan_tren_0.9.csv (toàn bộ các cặp)")
for pair in sorted(high_corr_pairs, key=lambda t: -t[2])[:10]:
    print(pair)

# %% [8a] PCA 2D — Biểu đồ 5/6 (chỉ để trực quan hoá, KHÔNG dùng giảm chiều cho mô hình)
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(StandardScaler().fit_transform(X))
plt.figure(figsize=(6, 5))
for cls, color in zip(le.classes_, MAU_LOP):
    m = (y.astype(str) == str(cls)).values
    plt.scatter(X_pca[m, 0], X_pca[m, 1], c=color, alpha=0.5, s=10, label=f"Lớp {cls}")
plt.title("Biểu đồ 5: PCA 2D - cấu trúc tổng thể dữ liệu")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% phương sai)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% phương sai)")
plt.legend()
plt.tight_layout()
plt.savefig("bieu_do_5_pca.png", dpi=150)
plt.show()
print("Tổng phương sai giải thích bởi 2 thành phần: %.2f%%" % (pca.explained_variance_ratio_.sum() * 100))

# %% [8] CHỌN 2 ĐẶC TRƯNG QUAN TRỌNG NHẤT — Biểu đồ 6/6 (BẮT BUỘC)
# Dữ liệu ẩn danh -> dùng feature_importances_ của Random Forest (khách quan)
rf_selector = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
rf_selector.fit(X.fillna(X.median()), y_encoded)   # fillna chỉ phòng hờ, dữ liệu gốc không khuyết
importances = pd.Series(rf_selector.feature_importances_, index=X.columns)
top2 = importances.sort_values(ascending=False).index[:2]
print("2 đặc trưng có importance cao nhất:", list(top2))
print(importances[top2])
print("Tổng importance của 2 đặc trưng này: %.4f" % importances[top2].sum())

plt.figure(figsize=(6, 5))
for cls, color in zip(le.classes_, MAU_LOP):
    m = (y.astype(str) == str(cls)).values
    plt.scatter(X.loc[m, top2[0]], X.loc[m, top2[1]], c=color, alpha=0.5, s=10, label=f"Lớp {cls}")
plt.legend()
plt.title(f"Biểu đồ 6: {top2[0]} vs {top2[1]}\n(chọn theo Random Forest importance)")
plt.xlabel(top2[0])
plt.ylabel(top2[1])
plt.tight_layout()
plt.savefig("bieu_do_6_scatter_2dac_trung.png", dpi=150)
plt.show()
# Biểu đồ 7 (loại biểu đồ thứ 6: violin) - phân phối 2 đặc trưng theo lớp
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, col in zip(axes, top2):
    order = [str(c) for c in le.classes_]
    sns.violinplot(x=y.astype(str), y=X[col], hue=y.astype(str), ax=ax, order=order, hue_order=order,
                   palette=dict(zip(order, MAU_LOP)), cut=0, legend=False)
    ax.set_title(f"Biểu đồ 7: {col} theo lớp")
    ax.set_xlabel("Lớp")
    ax.set_ylabel("Giá trị")
plt.tight_layout()
plt.savefig("bieu_do_7_violin.png", dpi=150)
plt.show()
# Báo cáo: căn cứ chọn = feature_importances_ của RF, không dựa kiến thức miền.

# %% [9] TIỀN XỬ LÝ: KHUYẾT + CHUẨN HOÁ (StandardScaler)
if n_missing > 0:
    X_clean = X.fillna(X.median())
    print(f"Đã điền {n_missing} giá trị khuyết bằng median")
else:
    X_clean = X.copy()
    print("Không có giá trị khuyết -> bỏ qua bước điền khuyết")
print("Toàn bộ cột là số -> không cần mã hoá biến hạng mục")

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_clean), columns=X.columns)

print("Sau chuẩn hoá: mean trung bình = %.4f | std trung bình = %.4f"
      % (X_scaled.mean().mean(), X_scaled.std(ddof=0).mean()))
print("Hình dạng X_scaled:", X_scaled.shape)
# Lưu ý: nhóm nên đặt StandardScaler trong Pipeline khi làm cross-validation
# (Phần B) để tránh rò rỉ dữ liệu; X_scaled ở đây phục vụ EDA và gom cụm.
# (Đã BỎ đoạn lưu/đọc du_lieu_da_xu_ly.npz vì X_scaled, y_encoded đã có sẵn
#  trong cùng notebook này, không cần ghi ra rồi đọc lại.)


# ============================================================
# PHẦN B - MẢNG PHÂN LỚP (THÀNH VIÊN 2)
# ============================================================

# %% [10] STRATIFIED 5-FOLD CROSS-VALIDATION
# Stratified giúp giữ tỷ lệ hai lớp gần giống nhau ở mỗi fold.
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# %% [11] KHAI BÁO 3 MÔ HÌNH PHÂN LOẠI
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "SVM (RBF)": SVC(
        kernel="rbf",
        random_state=RANDOM_STATE
    )
}

# %% [12] HUẤN LUYỆN + ĐÁNH GIÁ 3 MÔ HÌNH
# Chỉ số:
# - Accuracy
# - F1-Score
# - Thời gian tính toán

results = {}

for name, model in models.items():

    start = time.time()

    cv_result = cross_validate(
        model,
        X_scaled,
        y_encoded,
        cv=skf,
        scoring=["accuracy", "f1"],
        n_jobs=-1
    )

    elapsed = time.time() - start

    results[name] = {
        "Accuracy_mean": cv_result["test_accuracy"].mean(),
        "Accuracy_std": cv_result["test_accuracy"].std(),
        "F1_mean": cv_result["test_f1"].mean(),
        "F1_std": cv_result["test_f1"].std(),
        "Time_sec": elapsed
    }

    print(
        f"{name}: "
        f"Accuracy = {results[name]['Accuracy_mean']:.4f} "
        f"± {results[name]['Accuracy_std']:.4f} | "
        f"F1 = {results[name]['F1_mean']:.4f} "
        f"± {results[name]['F1_std']:.4f} | "
        f"Thời gian = {elapsed:.2f}s"
    )

# %% [13] BẢNG SO SÁNH 3 MÔ HÌNH
results_df = pd.DataFrame(results).T

print("\n" + "=" * 70)
print("BẢNG SO SÁNH 3 MÔ HÌNH")
print("=" * 70)
print(results_df.round(4))

results_df.round(4).to_csv(
    "ket_qua_3_mo_hinh.csv",
    encoding="utf-8-sig"
)

print("\nĐã lưu: ket_qua_3_mo_hinh.csv")

# %% [14] TÌM MÔ HÌNH TỐT NHẤT
best_acc = results_df["Accuracy_mean"].idxmax()
best_f1 = results_df["F1_mean"].idxmax()
fastest = results_df["Time_sec"].idxmin()

print("\nMô hình Accuracy cao nhất:", best_acc)
print("Mô hình F1-Score cao nhất:", best_f1)
print("Mô hình chạy nhanh nhất:", fastest)

# %% [15] VALIDATION CURVE - RANDOM FOREST
# Kiểm tra ảnh hưởng của max_depth đến:
# - điểm huấn luyện (Training score)
# - điểm kiểm chứng (Validation score)

param_range = [2, 4, 6, 8, 10, 15, 20, None]

train_scores, validation_scores = validation_curve(
    RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    X_scaled,
    y_encoded,
    param_name="max_depth",
    param_range=param_range,
    cv=skf,
    scoring="accuracy",
    n_jobs=-1
)

# %% [16] TỔNG HỢP KẾT QUẢ VALIDATION CURVE
depth_labels = [
    "2", "4", "6", "8", "10", "15", "20", "None"
]

vc_results = pd.DataFrame({
    "max_depth": depth_labels,
    "Train_mean": train_scores.mean(axis=1),
    "Train_std": train_scores.std(axis=1),
    "Validation_mean": validation_scores.mean(axis=1),
    "Validation_std": validation_scores.std(axis=1)
})

vc_results["Gap_train_validation"] = (
    vc_results["Train_mean"] -
    vc_results["Validation_mean"]
)

print("\n" + "=" * 70)
print("VALIDATION CURVE - RANDOM FOREST")
print("=" * 70)
print(vc_results.round(4))

vc_results.round(4).to_csv(
    "ket_qua_validation_curve.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu: ket_qua_validation_curve.csv")

# %% [17] XÁC ĐỊNH max_depth CHO VALIDATION ACCURACY CAO NHẤT
best_index = validation_scores.mean(axis=1).argmax()
best_depth = param_range[best_index]
best_validation = validation_scores.mean(axis=1)[best_index]

print("\nmax_depth có Validation Accuracy cao nhất:", best_depth)
print(f"Validation Accuracy cao nhất: {best_validation:.4f}")

# %% [18] VẼ BIỂU ĐỒ 8 - VALIDATION CURVE
# (đổi số từ "Biểu đồ 7" thành "Biểu đồ 8" để không trùng với biểu đồ violin ở trên)
# None được đặt tại vị trí 25 chỉ để dễ hiển thị trên trục X.
param_range_plot = [
    p if p is not None else 25
    for p in param_range
]

plt.figure(figsize=(8, 5))

plt.plot(
    param_range_plot,
    train_scores.mean(axis=1),
    "o-",
    label="Điểm huấn luyện"
)

plt.plot(
    param_range_plot,
    validation_scores.mean(axis=1),
    "o-",
    label="Điểm kiểm chứng"
)

plt.fill_between(
    param_range_plot,
    train_scores.mean(axis=1) - train_scores.std(axis=1),
    train_scores.mean(axis=1) + train_scores.std(axis=1),
    alpha=0.15
)

plt.fill_between(
    param_range_plot,
    validation_scores.mean(axis=1) - validation_scores.std(axis=1),
    validation_scores.mean(axis=1) + validation_scores.std(axis=1),
    alpha=0.15
)

plt.xlabel("max_depth (25 = không giới hạn)")
plt.ylabel("Accuracy")
plt.title("Biểu đồ 8: Đường cong kiểm chứng - Random Forest")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "bieu_do_8_validation_curve.png",
    dpi=150
)

plt.show()

# %% [19] IN THÔNG TIN PHỤC VỤ VIẾT BÁO CÁO
print("\n" + "=" * 70)
print("GỢI Ý NHẬN XÉT")
print("=" * 70)

print(
    f"- Accuracy cao nhất trong 3 mô hình: {best_acc} "
    f"({results_df.loc[best_acc, 'Accuracy_mean']:.4f})"
)

print(
    f"- F1-Score cao nhất trong 3 mô hình: {best_f1} "
    f"({results_df.loc[best_f1, 'F1_mean']:.4f})"
)

print(
    f"- Mô hình có thời gian tính toán thấp nhất: {fastest} "
    f"({results_df.loc[fastest, 'Time_sec']:.2f}s)"
)

print(
    f"- Random Forest đạt Validation Accuracy cao nhất tại "
    f"max_depth = {best_depth}, "
    f"với Accuracy = {best_validation:.4f}"
)

print(
    "- Khi max_depth tăng, nếu Training Accuracy tiếp tục tăng rất cao "
    "trong khi Validation Accuracy không tăng tương ứng hoặc giảm, "
    "đó là dấu hiệu Overfitting."
)

print(
    "- Khi max_depth quá nhỏ và cả Training Accuracy lẫn Validation Accuracy "
    "đều thấp, đó là dấu hiệu Underfitting."
)
# ============================================================
# PHẦN B (PHẦN 2) - THÀNH VIÊN 3: GOM CỤM + TRẢ LỜI CÂU HỎI
#                                  NGHIÊN CỨU RIÊNG
# File này nối tiếp ngay sau "gop_thanhvien1_thanhvien2.py"
# trong CÙNG 1 notebook — dùng thẳng các biến đã có sẵn trong
# bộ nhớ: X_scaled, y_encoded, RANDOM_STATE, results_df.
# KHÔNG cần đọc lại file nào (không còn npz/csv trung gian).
# ============================================================

# %% [20] IMPORT RIÊNG CHO PHẦN GOM CỤM
# (các import chung như numpy, pandas, matplotlib đã có ở Ô [1] phía trên,
#  ở đây chỉ thêm 3 hàm mới của sklearn chưa được import trước đó)
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

# %% [21] GOM CỤM VỚI 2 THUẬT TOÁN KHÁC NGUYÊN LÝ
# 1) K-means: gán mỗi điểm vào cụm có TÂM (centroid) gần nhất,
#    cập nhật tâm lặp lại cho tới khi ổn định. Giả định cụm có dạng hình cầu.
kmeans = KMeans(
    n_clusters=2,          # thử 2 cụm trước, vì bài toán gốc có 2 lớp (chẵn/lẻ)
    random_state=RANDOM_STATE,
    n_init=10              # chạy 10 lần với tâm khởi tạo khác nhau, lấy kết quả tốt nhất
)
kmeans_labels = kmeans.fit_predict(X_scaled)

# 2) Agglomerative Clustering: xuất phát từ mỗi điểm là 1 cụm riêng,
#    rồi LẦN LƯỢT GỘP 2 cụm gần nhau nhất lại, cho tới khi còn đúng
#    số cụm mong muốn. Khác nguyên lý với K-means (không dựa vào tâm cụm
#    mà dựa vào khoảng cách/liên kết giữa các điểm).
agglo = AgglomerativeClustering(n_clusters=2)
agglo_labels = agglo.fit_predict(X_scaled)

print("Đã gom cụm xong với K-means và Agglomerative Clustering (k=2)")

# %% [22] ĐÁNH GIÁ NỘI TẠI (không cần biết nhãn thật)
# Silhouette score: đo mỗi điểm "gần cụm của nó" hơn hay "gần cụm khác" hơn.
#   Giá trị từ -1 đến 1, CÀNG GẦN 1 CÀNG TỐT (cụm tách biệt rõ ràng).
# Davies-Bouldin: đo độ "chồng lấn" trung bình giữa các cặp cụm.
#   CÀNG NHỎ CÀNG TỐT (ngược chiều với silhouette).
sil_kmeans = silhouette_score(X_scaled, kmeans_labels)
db_kmeans = davies_bouldin_score(X_scaled, kmeans_labels)

sil_agglo = silhouette_score(X_scaled, agglo_labels)
db_agglo = davies_bouldin_score(X_scaled, agglo_labels)

print("K-means            : Silhouette = %.4f | Davies-Bouldin = %.4f" % (sil_kmeans, db_kmeans))
print("Agglomerative       : Silhouette = %.4f | Davies-Bouldin = %.4f" % (sil_agglo, db_agglo))
# Nhận xét mẫu (sửa theo số liệu thật của bạn):
# - Nếu silhouette gần 0 -> các cụm không tách biệt rõ, ranh giới mờ nhạt.
# - Với dữ liệu 970 chiều ẩn danh, silhouette thường THẤP hơn dữ liệu ít chiều,
#   vì "lời nguyền chiều cao" (curse of dimensionality) làm khoảng cách giữa
#   các điểm trở nên gần như nhau -> khó phân biệt cụm rõ ràng.

# %% [23] SO KHỚP CỤM VỚI NHÃN THẬT (chẵn/lẻ) — ARI
# Adjusted Rand Index (ARI): so sánh 2 cách CHIA NHÓM (cụm tự tìm ra vs.
# nhãn thật), không quan tâm tên nhãn, chỉ quan tâm "2 điểm có được xếp
# chung nhóm giống nhau ở cả 2 cách chia hay không".
#   ARI = 1   -> cụm trùng khớp hoàn toàn với nhãn thật
#   ARI = 0   -> cụm không liên quan gì đến nhãn thật (như chia ngẫu nhiên)
#   ARI < 0   -> còn tệ hơn chia ngẫu nhiên
ari_kmeans = adjusted_rand_score(y_encoded, kmeans_labels)
ari_agglo = adjusted_rand_score(y_encoded, agglo_labels)

print("\nSo khớp với nhãn thật (ARI):")
print("K-means ARI       :", round(ari_kmeans, 4))
print("Agglomerative ARI :", round(ari_agglo, 4))
# Đây là số liệu CHÍNH để trả lời câu hỏi nghiên cứu riêng của đề tài:
# "gom cụm có phát hiện được cấu trúc nào khi không có tri thức miền không?"
# -> ARI thấp (gần 0) nghĩa là KHÔNG: cấu trúc tự nhiên của dữ liệu (nhìn
#    theo khoảng cách hình học) không trùng với ranh giới chẵn/lẻ mà con
#    người gán nhãn — ranh giới đó có thể chỉ "nhìn thấy được" khi có nhãn
#    hướng dẫn (học có giám sát), chứ không tự lộ ra khi gom cụm không giám sát.

# %% [24] BÀN VỀ CÁCH CHỌN SỐ CỤM — Biểu đồ 9
# Thử nhiều giá trị k khác nhau, vẽ silhouette score theo từng k.
# k cho silhouette CAO NHẤT thường được coi là lựa chọn số cụm hợp lý nhất.
sil_scores_by_k = []
k_range = range(2, 7)

for k in k_range:
    km_k = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels_k = km_k.fit_predict(X_scaled)
    sil_scores_by_k.append(silhouette_score(X_scaled, labels_k))
    print(f"k = {k}: silhouette = {sil_scores_by_k[-1]:.4f}")

best_k = list(k_range)[int(np.argmax(sil_scores_by_k))]
print(f"\n-> k có silhouette cao nhất: k = {best_k}")

plt.figure(figsize=(6, 4))
plt.plot(list(k_range), sil_scores_by_k, 'o-', color='#4daf4a')
plt.axvline(best_k, color='gray', linestyle='--', alpha=0.6,
            label=f"k tốt nhất = {best_k}")
plt.xlabel("Số cụm k")
plt.ylabel("Hệ số bóng (silhouette)")
plt.title("Biểu đồ 9: Chọn số cụm k bằng hệ số bóng")
plt.legend()
plt.tight_layout()
plt.savefig("bieu_do_9_chon_so_cum.png", dpi=150)
plt.show()
# Nhận xét mẫu: nếu best_k = 2, kết quả CỦNG CỐ rằng dữ liệu có xu hướng
# chia tự nhiên thành 2 nhóm (dù ARI ở bước [23] có thể vẫn thấp -> nghĩa
# là CÓ 2 nhóm tự nhiên, nhưng KHÔNG PHẢI là nhóm chẵn/lẻ theo nhãn gốc).
# Nếu best_k khác 2, nghĩa là cấu trúc "tự nhiên" nhất của dữ liệu (theo
# khoảng cách hình học) không phải là chia đôi — cần nói rõ trong báo cáo.

# %% [25] TỔNG HỢP TOÀN BỘ KẾT QUẢ — TRẢ LỜI CÂU HỎI NGHIÊN CỨU RIÊNG
# Ghép kết quả phân lớp (results_df, có sẵn từ phần Thành viên 2)
# và kết quả gom cụm (vừa tính ở trên) để viết phần trả lời cuối báo cáo.
print("=" * 70)
print("TÓM TẮT TOÀN BỘ KẾT QUẢ - PHỤC VỤ TRẢ LỜI CÂU HỎI NGHIÊN CỨU")
print("=" * 70)

print("\n--- Kết quả phân lớp (Thành viên 2) ---")
print(results_df.round(4))

print("\n--- Kết quả gom cụm (Thành viên 3) ---")
clustering_summary = pd.DataFrame({
    "Silhouette": [sil_kmeans, sil_agglo],
    "Davies_Bouldin": [db_kmeans, db_agglo],
    "ARI_voi_nhan_that": [ari_kmeans, ari_agglo],
}, index=["K-means", "Agglomerative"])
print(clustering_summary.round(4))
clustering_summary.round(4).to_csv("ket_qua_gom_cum.csv", encoding="utf-8-sig")
print("\nĐã lưu: ket_qua_gom_cum.csv")

print("\n" + "=" * 70)
print("KHUNG TRẢ LỜI CÂU HỎI NGHIÊN CỨU RIÊNG (viết lại bằng số liệu thật)")
print("=" * 70)
print(f"""
Câu hỏi: "970 đặc trưng đã bị ẩn danh hoàn toàn, không thể chọn đặc trưng
bằng hiểu biết chuyên ngành. Trong tình huống mù này, thuật toán nào vẫn
hoạt động tốt, và ta có thể tin kết quả tới đâu khi không diễn giải được
mô hình?"

1) Thuật toán phân lớp nào hoạt động tốt nhất trong tình huống mù?
   -> {best_acc} đạt accuracy trung bình {results_df.loc[best_acc, 'Accuracy_mean']:.4f}
      (± {results_df.loc[best_acc, 'Accuracy_std']:.4f}) qua 5-fold CV.

2) Có thể tin kết quả tới đâu khi không diễn giải được mô hình?
   -> Random Forest và SVM đạt accuracy cao nhưng là mô hình "hộp đen":
      không thể nói ĐẶC TRƯNG NÀO khiến mẫu được phân vào lớp nào theo
      nghĩa vật lý (vì không biết ý nghĩa của 970 cột). Có thể tin về mặt
      THỐNG KÊ (độ lệch chuẩn nhỏ qua 5 fold -> kết quả ổn định), nhưng
      KHÔNG thể tin về mặt GIẢI THÍCH NGUYÊN NHÂN.

3) Gom cụm có phát hiện được cấu trúc nào khi không có tri thức miền?
   -> ARI giữa cụm và nhãn thật: K-means = {ari_kmeans:.4f}, Agglomerative = {ari_agglo:.4f}.
      {"ARI khá thấp, cho thấy cấu trúc hình học tự nhiên của dữ liệu KHÔNG" if max(ari_kmeans, ari_agglo) < 0.3 else "ARI khá cao, cho thấy cấu trúc hình học tự nhiên của dữ liệu CÓ"}
      trùng khớp rõ với ranh giới chẵn/lẻ. Số cụm "tự nhiên" nhất theo
      silhouette là k = {best_k}.
""")