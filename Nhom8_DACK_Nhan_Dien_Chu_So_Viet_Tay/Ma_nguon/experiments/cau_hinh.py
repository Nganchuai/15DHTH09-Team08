"""MỌI siêu tham số ở một chỗ, không rải rác trong mã."""

# --- tái lập ---
HAT_GIONG = 20262027
SO_LAN_CHAY = 10            # mỗi lần chạy một cách chia huấn luyện/kiểm định khác nhau;
                            # hạt giống = HAT_GIONG + 0, 1, ..., SO_LAN_CHAY - 1
TY_LE_KIEM_DINH = 0.1       # tách từ 60.000 ảnh huấn luyện để chọn k

# --- độ đo chốt từ giai đoạn 0, không đổi về sau ---
DO_DO_CHINH = "accuracy"    # 10 lớp gần cân bằng (tỉ lệ đông/ít = 1,24)

# --- thí nghiệm quét k ---
DANH_SACH_K = [1, 2, 5, 10, 20, 40, 80]
NGUONG_NANG_LUONG = 0.90    # k riêng: k nhỏ nhất giữ được 90% năng lượng của lớp đó
K_RIENG_TOI_DA = 80

# --- đo thời gian: >= 1.000 mẫu, lặp 3 lần lấy trung vị ---
MAU_DO_THOI_GIAN = 2000
LAN_DO_THOI_GIAN = 3

# --- baseline: cấu hình tốt nhất chọn trên tập KIỂM ĐỊNH (xem models/baseline.py) ---
KNN_SO_LANG_GIENG = 1
LOGREG_K = 200
LOGREG_C = 0.1

# --- gom cụm (k-means tự viết) ---
GOM_CUM_K_PCA = 50            # gom cụm trên không gian PCA chung 50 chiều
GOM_CUM_SO_LAN = 5            # số lần chạy (mỗi lần một cách chia + hạt giống khác)
GOM_CUM_SO_KHOI_TAO_PCA = 5   # số lần khởi tạo k-means++ trên không gian PCA
GOM_CUM_SO_KHOI_TAO_GOC = 3   # số lần khởi tạo trên 784 điểm ảnh gốc (mốc đối chứng, chậm hơn)

# --- phân tích nhầm lẫn và ảnh dựng lại ---
K_PHAN_TICH = 20              # k dùng để phân tích cặp hay lẫn (k tốt nhất trên kiểm định)
K_DUNG_LAI = [1, 5, 20, 80]   # các mức k của dãy ảnh dựng lại
SO_CAP_HAY_LAN = 6            # số cặp (thật -> đoán) bị nhầm nhiều nhất
CAP_DE_TAI = [(4, 9), (3, 5), (7, 1)]  # ba cặp đề dự đoán sẽ hay lẫn
