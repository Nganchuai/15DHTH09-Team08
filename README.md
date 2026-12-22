# 15DHTH09 – Nhóm 08 – Học máy

Bài tập và đồ án môn **Học máy**, Trường Đại học Công Thương TP. HCM, Khoa Khoa học Ứng dụng.

- **Lớp:** 15DHTH09 (Thứ 6, tiết 13–15)
- **GVHD:** Nguyễn Tuấn Anh

| Họ và tên | MSSV |
|---|---|
| Lê Đỗ Yến Vy | 2045230119 |
| Lưu Trọng Ngân | 2001240290 |
| Trương Quốc Toản | 2001240508 |

## Nội dung

| Thư mục | Nội dung |
|---|---|
| [`GK_Phan_Biet_Chan_Le_Khong_Biet_Dac_Trung`](GK_Phan_Biet_Chan_Le_Khong_Biet_Dac_Trung) | Đồ án giữa kỳ: phân biệt chữ số chẵn/lẻ khi không biết đặc trưng là gì (đề N16) |
| [`GD1_HR17_H2O_Robot_Hinh_Nguoi`](GD1_HR17_H2O_Robot_Hinh_Nguoi) | Báo cáo giai đoạn 1: kiểm chứng công trình robot hình người H2O (đề HR-17) |
| [`CK_Nhan_Dien_Chu_So_Viet_Tay`](CK_Nhan_Dien_Chu_So_Viet_Tay) | Đồ án cuối kỳ: nhận diện chữ số viết tay bằng SVD cắt cụt (đề DA-10) |
| [`Bài Tập Cá Nhân`](B%C3%A0i%20T%E1%BA%ADp%20C%C3%A1%20Nh%C3%A2n) | Bài tập cá nhân của 3 thành viên (xem bảng dưới) |

**Bài Tập Cá Nhân**

| Thư mục | Sinh viên | Bộ dữ liệu |
|---|---|---|
| [`BTCN_2001240290_LuuTrongNgan`](B%C3%A0i%20T%E1%BA%ADp%20C%C3%A1%20Nh%C3%A2n/BTCN_2001240290_LuuTrongNgan) | Lưu Trọng Ngân | D31, robot bám tường |
| [`BTCN_2045230119_LEDOYENVY`](B%C3%A0i%20T%E1%BA%ADp%20C%C3%A1%20Nh%C3%A2n/BTCN_2045230119_LEDOYENVY) | Lê Đỗ Yến Vy | D67, kick |
| [`HocMay_BTCN_2001240508`](B%C3%A0i%20T%E1%BA%ADp%20C%C3%A1%20Nh%C3%A2n/HocMay_BTCN_2001240508) | Trương Quốc Toản | D59, ilpd |

---

## Đồ án giữa kỳ: Phân biệt chữ số chẵn/lẻ khi không biết đặc trưng

**Dữ liệu:** [`gina_agnostic`](https://www.openml.org/d/1038) trên OpenML, gồm 3.468 mẫu × 970 đặc trưng. Đây là bản ẩn danh của một phần MNIST: tên cột chỉ là `attr0`…`attr969`, nên không biết cột nào ứng với điểm ảnh nào. Nhãn có hai lớp (-1 và 1) ứng với chữ số hàng đơn vị chẵn hoặc lẻ. Dữ liệu không có ô khuyết, không có dòng trùng, 69% số ô bằng 0.

**Câu hỏi nghiên cứu**
1. Khi không chọn được đặc trưng bằng hiểu biết chuyên ngành, thuật toán nào vẫn hoạt động tốt, và tin kết quả được tới đâu?
2. Gom cụm có tự phát hiện được cấu trúc chẵn/lẻ khi không có tri thức miền không?

**Phân lớp** (chuẩn hóa StandardScaler, kiểm định chéo phân tầng 5 phần)

| Mô hình | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 0,8137 ± 0,0149 | 0,8087 ± 0,0146 |
| **Random Forest** | **0,9322 ± 0,0136** | **0,9314 ± 0,0140** |
| SVM (RBF) | 0,9144 ± 0,0126 | 0,9131 ± 0,0133 |

Đường cong kiểm chứng theo `max_depth` của Random Forest: điểm validation cao nhất là 0,9351 ở `max_depth = 15`. Từ độ sâu 15 trở đi, điểm train đạt 1,0 trong khi validation đứng yên, cho thấy mô hình bắt đầu quá khớp.

**Gom cụm** (k = 2)

| Thuật toán | Silhouette | Davies–Bouldin | ARI với nhãn thật |
|---|---|---|---|
| K-means | 0,0615 | 5,4033 | -0,0003 |
| Agglomerative | 0,0679 | 5,4656 | 0,0279 |

**Kết luận**
- Random Forest cho kết quả tốt nhất và ổn định giữa các phần. Có thể tin kết quả về mặt thống kê, nhưng không giải thích được mô hình: feature importance chỉ cho biết cột nào quan trọng, không cho biết cột đó nghĩa là gì.
- Gom cụm **không** tìm ra ranh giới chẵn/lẻ (ARI gần 0). Chẵn/lẻ là khái niệm do con người gán chứ không phải đặc điểm hình dạng: chữ số 2 và 4 không giống nhau dù cùng chẵn. Ranh giới này chỉ lộ ra khi có nhãn dẫn dắt.

**Cấu trúc thư mục**

```
1_MaNguon/        EDA_main.py, 9 biểu đồ và các bảng kết quả (.csv)
2_Bao_cao/        Báo cáo (PDF)
3_PPTX/           Slide thuyết trình
4_Video_BaoCao/   Video báo cáo
```

**Cách chạy**

```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

Mở `1_MaNguon/EDA_main.py` bằng VS Code hoặc Jupyter (file chia ô `# %%`) rồi chạy lần lượt từ trên xuống. Cần có mạng để tải dữ liệu từ OpenML.

**Phân công**

| Thành viên | Phần việc |
|---|---|
| Lê Đỗ Yến Vy | Khám phá dữ liệu, trực quan hóa, tiền xử lý (Chương 1) |
| Trương Quốc Toản | Phân lớp 3 mô hình, đường cong kiểm chứng (Chương 2) |
| Lưu Trọng Ngân | Gom cụm, PCA 2D, tổng hợp và trả lời câu hỏi nghiên cứu |

---

## Báo cáo giai đoạn 1: HR-17 (H2O)

Nghiên cứu và kiểm chứng công trình *Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation* (H2O, [arXiv:2403.04436](https://arxiv.org/abs/2403.04436)), mã nguồn gốc tại [LeCAR-Lab/human2humanoid](https://github.com/LeCAR-Lab/human2humanoid).

- Robot mô phỏng: Unitree H1, chỉ chạy trong mô phỏng, chưa triển khai trên robot thật.
- Môi trường: Ubuntu 20.04 (WSL2), Isaac Gym Preview 4, Python 3.8, PyTorch 2.4.1 + CUDA 12.1, GPU RTX 3050 Laptop 6GB.
- Đã làm: chia tập Train/Validation/Test, huấn luyện PPO 1.000 vòng, đánh giá MPJPE, quét tham số vật lý (ma sát, khối lượng, độ trễ, hệ số PD) và thử dữ liệu ngoài phân phối (OOD).

Chi tiết tiến độ và kết quả nằm trong [`HR17_TIEN_DO_VA_KET_QUA.md`](GD1_HR17_H2O_Robot_Hinh_Nguoi/2_Ma_nguon/HR17_TIEN_DO_VA_KET_QUA.md).

**Video báo cáo HR17** được chia thành 2 phần zip (mỗi phần dưới 100MB) trong `GD1_HR17_H2O_Robot_Hinh_Nguoi/4_Video/`. Tải cả `Video_bao_cao_GD1_HR17.zip` và `Video_bao_cao_GD1_HR17.z01` vào cùng một thư mục, rồi mở file `.zip` bằng 7-Zip hoặc WinRAR để giải nén ra `Video_bao_cao_GD1_HR17.mp4`.
