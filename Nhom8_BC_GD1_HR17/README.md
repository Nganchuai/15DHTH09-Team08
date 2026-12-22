# HR-17: Kiểm chứng công trình H2O trên robot Unitree H1 (mô phỏng)

Báo cáo giai đoạn 1, học phần Học máy, lớp 15DHTH09, Nhóm 8.

- **Thành viên:** Lê Đỗ Yến Vy, Lưu Trọng Ngân, Trương Quốc Toản
- **GVHD:** Nguyễn Tuấn Anh
- **Công trình được kiểm chứng:** *Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation* (H2O), [arXiv:2403.04436](https://arxiv.org/abs/2403.04436)
- **Mã nguồn gốc:** [LeCAR-Lab/human2humanoid](https://github.com/LeCAR-Lab/human2humanoid) (commit 750f1fa)

## Nội dung

| Thư mục | Nội dung |
|---|---|
| [1_Bao_cao](1_Bao_cao) | Báo cáo Word và PDF |
| [2_Ma_nguon](2_Ma_nguon) | Mã nguồn, dữ liệu, checkpoint, log và kết quả |
| [3_PPT](3_PPT) | Slide thuyết trình |
| [4_Video](4_Video) | Video báo cáo (17 phút), zip chia 2 phần để mỗi file dưới 100 MB |

**Xem video:** tải cả hai file `Video_bao_cao_GD1_HR17.z01` và `Video_bao_cao_GD1_HR17.zip` về cùng một thư mục, rồi mở file `.zip` bằng WinRAR hoặc 7-Zip để giải nén ra file `.mp4`. Trình giải nén có sẵn của Windows không mở được zip chia phần.

## Kết quả chính

| Phép đo | Kết quả |
|---|---|
| Validation (10 checkpoint × 4 chuỗi) | 0/40 lượt chạy hết chuỗi; checkpoint 200 trụ lâu nhất, trung bình 1,27 s |
| Test (checkpoint 200, 5 chuỗi) | 0/5 chuỗi; trụ trung bình 1,41 s; MPJPE 0,297 m trên đoạn trước khi ngã |
| Quét tham số vật lý (18 điều kiện × 9 chuỗi) | Không điều kiện nào giúp chạy hết một chuỗi |
| Chuyển động ngoài phân bố (9 chuỗi) | 1/9 chạy hết, là chuỗi chỉ dài 1,4 s |

Chính sách do nhóm huấn luyện (1 môi trường, 24.000 mẫu) chưa bám được chuyển động, nên nhóm **chưa tái lập được** số liệu của bài báo (MPJPE 166,7 mm, tỷ lệ thành công 72,5 %).

## Vị trí các phần nhóm thực hiện trong `2_Ma_nguon`

| Đường dẫn | Nội dung |
|---|---|
| `HR17_DATA_SPLIT/` | Script chia dữ liệu và ba tập Train/Validation/Test |
| `HR17_SIM2SIM/` | Kịch bản đánh giá, quét tham số, tạo OOD; log và bảng kết quả |
| `HR17_SIM2SIM/git_diff_vs_upstream.txt` | Khác biệt so với repository gốc |
| `HR17_TIEN_DO_VA_KET_QUA.md` | Nhật ký tiến độ và kết quả |
| `legged_gym/legged_gym/scripts/evaluate_hr17_full.py` | Bộ đánh giá đầy đủ |
| `legged_gym/logs/h1_teleop/26_11_16_17-27-39_/` | 11 checkpoint, cấu hình và log TensorBoard của lần huấn luyện chính |
| `legged_gym/logs/h2o_evaluation/` | CSV sai số theo từng bước |

## Chạy lại

**Vẽ lại bảng và hình của phần đánh giá từ CSV có sẵn** (không cần GPU, chỉ cần `pandas` và `matplotlib`):

```bash
cd 2_Ma_nguon
python HR17_SIM2SIM/analyze.py
```

**Chạy lại mô phỏng** cần Ubuntu 20.04 (hoặc WSL2), GPU NVIDIA, Python 3.8 và [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym). Isaac Gym phải tải riêng từ NVIDIA, không có trong repository này.

```bash
conda create -n omnih2o python=3.8 && conda activate omnih2o
pip install torch torchvision torchaudio
# cài Isaac Gym Preview 4: cd isaacgym/python && pip install -e .
cd 2_Ma_nguon
pip install -e rsl_rl && pip install -e legged_gym && pip install -e phc
pip install -r requirements.txt

bash HR17_SIM2SIM/run_phase1_validation.sh        # 10 checkpoint trên Validation
bash HR17_SIM2SIM/run_phase2_sweep_ood.sh 200     # Test, quét tham số, OOD
python HR17_SIM2SIM/analyze.py                    # bảng CSV và hình
```

Mô phỏng trên GPU không cho kết quả giống hệt giữa các lần chạy. Chạy lại Test hai lần từ thư mục này đều được 0/5 chuỗi, trụ trung bình 1,33–1,35 s, MPJPE 0,26–0,27 m (báo cáo: 0/5; 1,41 s; 0,297 m); từng chuỗi có thể lệch tới khoảng 0,3 s. Số liệu trong báo cáo lấy từ log và CSV đã lưu trong repository. Nếu gặp lỗi `illegal memory access` lúc khởi tạo Isaac Gym, chạy lại lệnh đó.

Lệnh huấn luyện nằm ở Phụ lục B của báo cáo. README gốc của H2O nằm ở [2_Ma_nguon/README.md](2_Ma_nguon/README.md).

**Lưu ý:** thư mục log `h1:teleop` nhắc trong báo cáo được đổi tên thành `h1_teleop` (cùng `experiment_name` trong `ppo_teleop.yaml`), vì Windows không cho phép dấu hai chấm trong tên thư mục.

## Giấy phép

Mã nguồn gốc của LeCAR-Lab dùng giấy phép [CC BY-NC 4.0](2_Ma_nguon/LICENSE-CC-BY-NC-4.0.md), chỉ dùng cho mục đích phi thương mại.
