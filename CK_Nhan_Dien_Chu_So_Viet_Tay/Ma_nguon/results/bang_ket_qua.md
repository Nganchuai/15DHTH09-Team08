## Bảng 1. So sánh các mô hình

| Mô hình | Cấu hình | Acc kiểm định (%) | Acc kiểm tra (%) | T huấn luyện (s) | ms/mẫu | Số tham số |
|---|---|---|---|---|---|---|
| Đoán lớp đông nhất | - | 11.23 ± 0.00 | 11.35 ± 0.00 | 0.00 | 0.0000 | 1 |
| PCA chung + tâm lớp | k=80 | 80.98 ± 0.36 | 81.93 ± 0.07 | 1.99 | 0.0014 | 64,304 |
| TruncatedSVD + LogReg | k=200,C=0.1 | 92.23 ± 0.25 | 92.35 ± 0.07 | 3.45 | 0.0007 | 158,810 |
| **SVD cắt cụt từng lớp** | k=20 | 95.29 ± 0.36 | 95.72 ± 0.04 | 2.27 | 0.0196 | 156,800 |
| SVD từng lớp, k riêng (năng lượng) | nang_luong>=0.9 | 92.93 ± 0.35 | 93.41 ± 0.11 | 2.27 | 0.0205 | 241,080 |
| SVD từng lớp, k chung cùng ngân sách | k=31 | 95.42 ± 0.37 | 95.78 ± 0.05 | 2.27 | 0.0204 | 243,040 |
| k-NN trên 784 chiều | n=1 | 97.36 ± 0.13 | 96.80 ± 0.07 | 0.01 | 0.3722 | 42,336,000 |

Trung bình ± độ lệch chuẩn của 10 lần chạy (hạt giống khác nhau, mỗi lần một cách chia huấn luyện/kiểm định). Cấu hình được CHỌN trên tập kiểm định; độ chính xác báo cáo cuối là trên tập kiểm tra. Độ lệch chuẩn của tập kiểm tra phản ánh độ nhạy với dữ liệu huấn luyện (tập kiểm tra 10.000 ảnh giữ nguyên).

## Bảng 2. Độ chính xác theo số chiều k và tỉ số nén (tập kiểm tra)

| k | Tỉ số nén 784/k | SVD từng lớp: acc (%) | tham số | ms/mẫu | PCA chung: acc (%) | tham số | ms/mẫu |
|---|---|---|---|---|---|---|---|
| 1 | 784.0:1 | 81.89 ± 0.05 | 7,840 | 0.0224 | 30.53 ± 0.06 | 1,578 | 0.0008 |
| 2 | 392.0:1 | 87.19 ± 0.05 | 15,680 | 0.0186 | 43.61 ± 0.08 | 2,372 | 0.0009 |
| 5 | 156.8:1 | 92.62 ± 0.08 | 39,200 | 0.0188 | 64.11 ± 0.08 | 4,754 | 0.0009 |
| 10 | 78.4:1 | 94.86 ± 0.03 | 78,400 | 0.0189 | 75.33 ± 0.08 | 8,724 | 0.0010 |
| 20 | 39.2:1 | 95.72 ± 0.04 | 156,800 | 0.0196 | 80.31 ± 0.06 | 16,664 | 0.0009 |
| 40 | 19.6:1 | 95.65 ± 0.05 | 313,600 | 0.0211 | 81.55 ± 0.08 | 32,544 | 0.0011 |
| 80 | 9.8:1 | 93.62 ± 0.06 | 627,200 | 0.0243 | 81.93 ± 0.07 | 64,304 | 0.0014 |

## Bảng 3. k riêng từng chữ số (giữ 90% năng lượng) và độ chính xác từng chữ số

| Chữ số | k riêng (tb ± sd) | Acc k chung k=31 (%) | Acc k riêng (%) | Chênh (điểm %) |
|---|---|---|---|---|
| 0 | 21.0 ± 0.0 | 99.08 | 92.93 | -6.15 |
| 1 | 11.7 ± 0.5 | 99.30 | 87.55 | -11.74 |
| 2 | 40.0 ± 0.0 | 94.12 | 96.47 | +2.35 |
| 3 | 36.5 ± 0.5 | 93.94 | 91.92 | -2.02 |
| 4 | 36.0 ± 0.0 | 97.37 | 98.44 | +1.07 |
| 5 | 41.5 ± 0.5 | 93.51 | 96.94 | +3.43 |
| 6 | 27.0 ± 0.0 | 96.74 | 93.25 | -3.50 |
| 7 | 28.0 ± 0.0 | 93.97 | 91.48 | -2.49 |
| 8 | 38.0 ± 0.0 | 94.88 | 96.28 | +1.41 |
| 9 | 28.0 ± 0.0 | 94.37 | 90.19 | -4.18 |

Độ chính xác từng chữ số tính trên tập kiểm tra, gộp các lần chạy.

## Bảng 4. Kiểm định Wilcoxon ghép cặp (độ chính xác tập kiểm tra, cùng hạt giống)

| So sánh | Chênh TB (điểm %) | Số lần A hơn B | p | p < 0,05 |
|---|---|---|---|---|
| SVD từng lớp (k=20) so với PCA chung (k=80) | +13.79 | 10/10 | 0.0020 | có |
| SVD từng lớp so với TruncatedSVD + LogReg | +3.37 | 10/10 | 0.0020 | có |
| SVD từng lớp so với k-NN 784 chiều | -1.08 | 0/10 | 0.0020 | có |
| SVD từng lớp: k=20 so với k=40 | +0.07 | 10/10 | 0.0020 | có |
| k riêng so với k chung cùng ngân sách | -2.36 | 0/10 | 0.0020 | có |

Với 10 lần chạy ghép cặp, p nhỏ nhất có thể đạt là 0.0020.

## Bảng 5. Gom cụm k-means 10 cụm: ARI so với nhãn thật

| Không gian | Số lần chạy | ARI huấn luyện | ARI kiểm tra | T gom cụm (s) |
|---|---|---|---|---|
| pca_k50 | 5 | 0.360 ± 0.001 | 0.371 ± 0.005 | 3.5 |
| pixel_784 | 5 | 0.373 ± 0.020 | 0.380 ± 0.021 | 20.3 |

ARI = 1 là cụm trùng hoàn toàn nhãn thật, ARI = 0 là ngang ngẫu nhiên. ARI kiểm tra: gán ảnh kiểm tra vào tâm cụm gần nhất đã học trên tập huấn luyện.

## Bảng 6a. Mỗi chữ số rơi vào những cụm nào (pca_k50, lần chạy 0, tập huấn luyện)

| Chữ số | Cụm chính | % ảnh | Cụm thứ hai | % ảnh |
|---|---|---|---|---|
| 0 | cụm 5 | 48.1 | cụm 7 | 41.8 |
| 1 | cụm 9 | 55.2 | cụm 2 | 44.1 |
| 2 | cụm 6 | 70.3 | cụm 9 | 6.2 |
| 3 | cụm 3 | 63.6 | cụm 8 | 17.1 |
| 4 | cụm 4 | 54.8 | cụm 0 | 33.3 |
| 5 | cụm 3 | 32.4 | cụm 8 | 25.9 |
| 6 | cụm 1 | 83.2 | cụm 9 | 4.5 |
| 7 | cụm 0 | 60.0 | cụm 4 | 28.9 |
| 8 | cụm 8 | 59.6 | cụm 3 | 19.0 |
| 9 | cụm 4 | 48.6 | cụm 0 | 41.4 |

Chữ số bị tách làm hai cụm khi cả hai cột % đều lớn.

## Bảng 6b. Thành phần của từng cụm (pca_k50, lần chạy 0)

| Cụm | Số ảnh | Chữ số chính | % cụm | Chữ số thứ hai | % cụm |
|---|---|---|---|---|---|
| cụm 0 | 7993 | 7 | 42.3 | 9 | 27.8 |
| cụm 1 | 5153 | 6 | 85.9 | 2 | 3.7 |
| cụm 2 | 4991 | 1 | 53.6 | 5 | 14.2 |
| cụm 3 | 6631 | 3 | 52.9 | 5 | 23.8 |
| cụm 4 | 8052 | 4 | 35.8 | 9 | 32.3 |
| cụm 5 | 2831 | 0 | 90.6 | 6 | 3.4 |
| cụm 6 | 4219 | 2 | 89.3 | 3 | 4.7 |
| cụm 7 | 2911 | 0 | 76.6 | 5 | 9.8 |
| cụm 8 | 5814 | 8 | 53.9 | 5 | 21.8 |
| cụm 9 | 5405 | 1 | 62.0 | 3 | 7.1 |

Hai chữ số bị gộp làm một cụm khi cột % của chữ số thứ hai cũng lớn.

## Bảng 7. Các cặp hay lẫn và sai số dựng lại chéo

| Thật → đoán | Số ảnh nhầm | % ảnh lớp thật | Sai số TB trên lớp thật | Sai số TB trên lớp đoán | Tỉ số đoán/thật | % ảnh lớp đoán dựng tốt hơn |
|---|---|---|---|---|---|---|
| 2 → 8 | 243 | 2.35 | 3.970 | 6.033 | 1.52 | 2.8 |
| 5 → 3 | 203 | 2.28 | 3.733 | 4.937 | 1.32 | 2.9 |
| 3 → 8 | 188 | 1.86 | 3.677 | 5.142 | 1.40 | 2.6 |
| 7 → 2 | 182 | 1.77 | 3.018 | 5.309 | 1.76 | 2.0 |
| 7 → 9 | 176 | 1.71 | 3.018 | 4.248 | 1.41 | 2.4 |
| 9 → 4 | 151 | 1.50 | 3.077 | 4.166 | 1.35 | 2.3 |
| 4 → 9 | 96 | 0.98 | 3.384 | 4.557 | 1.35 | 1.0 |
| 3 → 5 | 133 | 1.32 | 3.677 | 4.856 | 1.32 | 1.7 |
| 7 → 1 | 121 | 1.18 | 3.018 | 5.836 | 1.93 | 1.7 |
| 1 → 7 | 0 | 0.00 | 1.752 | 4.275 | 2.44 | 0.0 |

Số ảnh nhầm gộp các lần chạy (k cố định); sai số dựng lại ||x - V^T V x|| của ảnh kiểm tra lần chạy 0. Tỉ số gần 1 nghĩa là không gian con của hai chữ số dựng lại ảnh gần như ngang nhau.
