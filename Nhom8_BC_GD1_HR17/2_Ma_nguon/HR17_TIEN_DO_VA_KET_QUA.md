# ĐỀ TÀI HR-17 – H2O
## THEO DÕI TIẾN ĐỘ VÀ KẾT QUẢ THỰC NGHIỆM

## 1. Thông tin đề tài

- **Tên đề tài:** Nghiên cứu và kiểm chứng công trình *Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation* (H2O).
- **Mã đề tài:** HR-17.
- **Repository:** https://github.com/LeCAR-Lab/human2humanoid
- **Công trình lựa chọn:** H2O – arXiv:2403.04436.
- **Robot mô phỏng:** Unitree H1.
- **Phạm vi:** Mô phỏng và đánh giá chuyển động; chưa triển khai trên robot thật.
- **Môi trường:** Ubuntu 20.04 trên WSL2, Isaac Gym Preview 4, Python 3.8.20, PyTorch 2.4.1 + CUDA 12.1.
- **Phần cứng:** NVIDIA RTX 3050 Laptop GPU 6 GB.
- **Phương pháp huấn luyện đã thực hiện:** PPO với policy ActorCritic; không thực hiện distillation trong pipeline thực nghiệm này.

## 2. Tóm tắt tiến độ

| Giai đoạn | Nội dung chính | Kết quả |
|---|---|---|
| **Tiến độ 1** | Chuẩn bị môi trường, khảo sát mã nguồn H2O, kiểm tra dữ liệu và chạy thử mô phỏng/đánh giá | Môi trường GPU PhysX hoạt động; mô hình có thể khởi tạo và nạp checkpoint thử; đã xây dựng bước ghi MPJPE sơ bộ |
| **Tiến độ 2** | Chia dữ liệu Train/Validation/Test, khảo sát cấu hình mô phỏng và PPO, xây dựng evaluator | Tạo và kiểm tra ba tập dữ liệu độc lập theo sequence; xác định thông số mô phỏng; evaluator chạy được nhưng phát hiện termination sớm |
| **Tiến độ 3** | Kiểm thử pipeline, huấn luyện PPO chính thức và sàng lọc checkpoint | Hoàn thành 1.000 iterations; đã kiểm tra 5 checkpoint trên motion Validation đầu tiên; chưa hoàn thành đánh giá toàn bộ Validation/Test |
| **Tiến độ 4** | Bộ đánh giá mở rộng, Validation/Test đầy đủ, quét tham số vật lý, OOD, đối chiếu repo gốc | 0 chuỗi hoàn thành (trừ 1 chuỗi OOD dài 1,4 s); kết quả và kịch bản trong `HR17_SIM2SIM/` |

---

# 3. TIẾN ĐỘ 1 – CHUẨN BỊ MÔI TRƯỜNG VÀ KIỂM TRA PIPELINE BAN ĐẦU

## 3.1. Chuẩn bị môi trường thực nghiệm

Đã thực hiện:

- Cài đặt và cấu hình Ubuntu 20.04 trên WSL2.
- Tạo môi trường Conda `omnih2o`.
- Cài đặt Python 3.8.20 và Isaac Gym Preview 4.
- Cài đặt PyTorch 2.4.1 cùng CUDA 12.1.
- Kiểm tra GPU CUDA và thiết lập thư viện để Isaac Gym sử dụng GPU PhysX.

**Kết quả:** Môi trường mô phỏng khởi tạo được GPU PhysX và sử dụng thiết bị CUDA `cuda:0`.

## 3.2. Khảo sát repository và cấu hình H2O

Đã kiểm tra cấu trúc repository `human2humanoid` và lựa chọn pipeline H2O trực tiếp. Pipeline thực nghiệm không sử dụng quy trình OmniH2O Teacher/Student hoặc distillation.

Các thông tin cấu hình đã kiểm tra:

- Actor observation: 138 chiều.
- Critic observation: 215 chiều.
- Số đầu ra điều khiển: 19.
- Policy: `ActorCritic`.
- `distill=False`.
- Đã kiểm tra đường dẫn skeleton H1 và phần cập nhật `projected_gravity` trong `legged_robot.py`.

**Kết quả:** Mô hình ActorCritic có thể được khởi tạo và nạp checkpoint thử nghiệm.

## 3.3. Kiểm tra dữ liệu chuyển động ban đầu

Dữ liệu nguồn được kiểm tra là `stable_punch.pkl`.

- Số chuỗi chuyển động: 29.
- Tần số dữ liệu: 30 FPS.
- Tổng số frame: 3.899.
- Dữ liệu pose có dạng `(số frame, 22, 3)`.
- Dữ liệu vị trí root có dạng `(số frame, 3)`.
- Nội dung chủ yếu thuộc nhóm chuyển động đấm và võ thuật.

**Hạn chế dữ liệu:** Tập chuyển động nguồn chưa đa dạng về loại hành động; do đó chưa đủ cơ sở để kết luận khả năng tổng quát hóa sang các hành động khác như đi bộ hoặc chạy.

## 3.4. Kiểm thử huấn luyện và nạp checkpoint

Đã chạy thử `train_hydra.py` với 4 môi trường, 2 iterations và 24 bước mỗi môi trường. Chương trình tạo checkpoint thử nghiệm:

`legged_gym/logs/h1:teleop/26_11_11_20-44-11_/model_2.pt`

Tiếp theo, đã sử dụng `play_hydra.py` với cấu hình `config_teleop`, bật chế độ đánh giá và nạp checkpoint `model_2.pt`.

**Kết quả kiểm thử:**

- GPU PhysX hoạt động.
- Dữ liệu chuyển động được tải.
- Policy ActorCritic được khởi tạo.
- Checkpoint `model_2.pt` được nạp.
- Pipeline có thể khởi chạy mô phỏng.

Đây là kiểm thử kỹ thuật với 2 iterations, không phải mô hình đã huấn luyện hoàn chỉnh và không dùng để kết luận chất lượng cuối cùng.

## 3.5. Xây dựng bước ghi và thống kê MPJPE sơ bộ

Đã bổ sung chức năng ghi MPJPE ra CSV trong quá trình mô phỏng. Các nội dung kỹ thuật đã kiểm tra gồm:

- Thứ tự các điểm cơ thể giữa robot H1 và dữ liệu chuyển động tham chiếu.
- 20 vị trí cơ thể và 2 điểm mở rộng bàn tay.
- Chỉ số vị trí cha của hai điểm bàn tay: `[15, 19]`.
- Offset điểm bàn tay: `[0.3, 0, 0]`.
- Quy ước quaternion `xyzw`.
- Luồng xử lý trong `post_physics_step()` và vị trí tính MPJPE.

Công thức MPJPE:

\[
MPJPE = \frac{1}{N}\sum_{i=1}^{N}\left\|\hat{p}_i-p_i\right\|_2
\]

Trong đó:

- \(N\): số điểm khớp được đánh giá.
- \(\hat{p}_i\): vị trí điểm khớp dự đoán.
- \(p_i\): vị trí điểm khớp tham chiếu.
- \(\|\cdot\|_2\): khoảng cách Euclid.

CSV ban đầu được lưu tại `legged_gym/logs/h2o_evaluation/mpjpe.csv`, sau đó có bản sao tại `HR17_KET_QUA/mpjpe.csv`.

Các thống kê sơ bộ được ghi nhận ở những lần xử lý khác nhau:

| Lần thống kê | Số mẫu | Mean (m) | Median (m) | Min (m) | Max (m) |
|---|---:|---:|---:|---:|---:|
| Thống kê ban đầu | 315 | 0,1648 | 0,1081 | 0,0428 | 0,6367 |
| Thống kê từ CSV sau đó | 824 | 0,177740 | 0,115629 | 0,042789 | 0,759207 |

**Lưu ý:** Đây là các thống kê thử nghiệm từ checkpoint `model_2.pt` và dữ liệu mô phỏng ban đầu. Chúng không phải kết quả đánh giá chính thức trên Validation hoặc Test. Trong quá trình kiểm tra cũng đã ghi nhận cần xác minh thời điểm lấy vị trí khớp so với thao tác reset môi trường trước khi sử dụng MPJPE làm kết quả chính thức.

Đã tạo biểu đồ mô phỏng `bieu_do_mo_phong.png`; bố cục ban đầu có một số thành phần chồng lấn và được xác định cần cải thiện. Hình này chỉ nên đưa vào báo cáo nếu phiên bản cuối đã được kiểm tra lại.

### Kết luận Tiến độ 1

Đã thiết lập được môi trường mô phỏng, khởi tạo được pipeline H2O, nạp checkpoint thử nghiệm và xây dựng bước ghi nhận MPJPE. Tuy nhiên, kết quả tại giai đoạn này chỉ có ý nghĩa xác nhận pipeline và kiểm tra sơ bộ; chưa phản ánh chất lượng của policy được huấn luyện đầy đủ.

---

# 4. TIẾN ĐỘ 2 – CHUẨN BỊ DỮ LIỆU VÀ XÂY DỰNG QUY TRÌNH ĐÁNH GIÁ

## 4.1. Chia dữ liệu Train, Validation và Test

Đã xây dựng script chia dữ liệu theo từng sequence từ `stable_punch.pkl`, sử dụng seed 42 và kiểm tra không có sequence trùng lặp giữa các tập.

| Tập dữ liệu | Số sequence | Số frame | Tỷ lệ frame |
|---|---:|---:|---:|
| Train | 20 | 2.730 | 70,02% |
| Validation | 4 | 584 | 14,98% |
| Test | 5 | 585 | 15,00% |
| **Tổng** | **29** | **3.899** | **100%** |

Các tệp được tạo trong `HR17_DATA_SPLIT/`:

- `create_split.py`: script tạo các tập dữ liệu.
- `train.pkl`: dữ liệu huấn luyện.
- `validation.pkl`: dữ liệu đánh giá trong quá trình lựa chọn checkpoint.
- `test.pkl`: dữ liệu dành cho đánh giá cuối cùng.
- `split_manifest.json`: thông tin và kết quả chia tập.

Đã đọc lại ba tập, kiểm tra tổng số sequence và xác nhận không có sequence trùng lặp. Dữ liệu gốc `stable_punch.pkl` được giữ nguyên.

**Lưu ý:** Ba tập được tách theo sequence, nhưng đều lấy từ cùng nguồn chuyển động đấm/võ thuật. Vì vậy, việc chia tập này đánh giá khả năng xử lý các sequence chưa thấy trong cùng nhóm hành động, chưa phải kiểm chứng OOD trên nhóm hành động khác.

## 4.2. Khảo sát cấu hình thời gian mô phỏng H1

Các thông số đã kiểm tra:

- `num_envs = 16` trong cấu hình khảo sát.
- `decimation = 4`.
- `sim_params.dt = 0,005` giây.

Thời gian giữa hai bước điều khiển:

\[
dt_{control}=decimation\times dt_{sim}
\]

\[
dt_{control}=4\times0,005=0,02\text{ giây}
\]

Suy ra:

- Tần số mô phỏng vật lý: \(1/0,005=200\) Hz.
- Tần số điều khiển: \(1/0,02=50\) Hz.
- Mỗi bước điều khiển gồm 4 bước mô phỏng vật lý.

## 4.3. Khảo sát cơ chế resampling chuyển động

Đã kiểm tra `motion_teleop.yaml` và mã nguồn `legged_robot.py`.

Cấu hình được khảo sát:

- `resample_motions_for_envs = True`.
- `resample_motions_for_envs_interval_s = 1000`.

Số bước điều khiển giữa hai lần resampling:

\[
N_{resample}=\frac{T_{resample}}{dt_{control}}
=\frac{1000}{0,02}=50.000
\]

Cơ chế được kích hoạt thông qua `common_step_counter`; khi đạt chu kỳ, chương trình gọi `resample_motion()` để lấy mẫu motion và reset các môi trường liên quan.

Như vậy, đây là cơ chế lấy mẫu lại theo chu kỳ cấu hình, không đồng nghĩa với việc đổi motion sau mỗi lần cập nhật PPO.

## 4.4. Khảo sát rollout PPO và cách lấy mẫu motion

Cấu hình rollout được khảo sát:

- `num_steps_per_env = 24`.
- Thời gian một rollout trên mỗi môi trường: \(24\times0,02=0,48\) giây.
- Với 16 môi trường: \(24\times16=384\) transition mỗi rollout.

Trong lần smoke test có ghi đè số môi trường thành 4, nên số transition tương ứng là \(24\times4=96\).

Đã kiểm tra `motion_lib_base.py` và `motion_lib_h1.py`:

- Xác suất lấy mẫu ban đầu được phân phối đồng đều.
- Nếu có 20 sequence Train, xác suất ban đầu mỗi sequence là \(1/20=5\%\).
- Cơ chế lấy mẫu ngẫu nhiên sử dụng `torch.multinomial(..., replacement=True)`, do đó có thể chọn trùng motion trong một lần lấy mẫu.
- Khi `random_sample=False`, chương trình có thể chọn motion tuần tự dựa trên `start_idx`.

Các nội dung này giúp xác định cách motion được nạp vào môi trường, nhưng không tự chứng minh rằng mọi sequence Train đều được sử dụng với tần suất bằng nhau trong toàn bộ quá trình huấn luyện.

## 4.5. Xây dựng evaluator HR-17

Đã tạo script `legged_gym/legged_gym/scripts/evaluate_hr17.py` để đánh giá MPJPE trên các motion thuộc tập Validation.

Evaluator được thiết lập để:

- Nạp checkpoint theo run và số checkpoint được chỉ định.
- Nạp motion từ file được truyền qua cấu hình.
- Chạy mô phỏng với một môi trường đánh giá.
- Ghi MPJPE theo frame ra CSV.
- Theo dõi trạng thái kết thúc motion và phân biệt motion hoàn thành với termination sớm.

Đã kiểm tra evaluator có thể khởi tạo môi trường GPU và nạp checkpoint. Tuy nhiên, lần đánh giá thử với checkpoint smoke test dừng sớm tại motion đầu tiên do gravity termination.

Thông tin chẩn đoán của lần chạy thử evaluator:

- Contact termination: False.
- Gravity termination: True.
- Reference-distance termination: False.
- Motion timeout: False.
- Gravity X: -0,7147; ngưỡng được cấu hình là 0,7.
- Gravity Y: -0,1444.
- MPJPE tại thời điểm dừng: 0,6997 m.
- Motion chưa hoàn thành.

Nguyên nhân trực tiếp được log xác định là thành phần gravity theo trục X vượt ngưỡng termination. Không điều chỉnh hoặc vô hiệu hóa điều kiện termination để biến lần chạy chưa thành công thành kết quả hoàn thành.

### Kết luận Tiến độ 2

Đã hoàn thành việc chia dữ liệu độc lập theo sequence, khảo sát các thông số thời gian mô phỏng và cơ chế lấy mẫu motion, đồng thời xây dựng evaluator phục vụ đánh giá Validation. Evaluator đã nạp được mô hình và chạy mô phỏng nhưng phát hiện hiện tượng gravity termination sớm. Vì vậy, tại thời điểm này chưa có kết quả Validation hoàn chỉnh.

---

# 5. TIẾN ĐỘ 3 – HUẤN LUYỆN PPO VÀ SÀNG LỌC CHECKPOINT

## 5.1. Kiểm thử pipeline huấn luyện

Trước khi huấn luyện chính thức, đã chạy smoke test với:

- Thuật toán: PPO – ActorCritic.
- Số môi trường: 1.
- Số iterations: 2.
- Số bước mỗi iteration: 24.
- Tổng số timesteps: 48.
- Dữ liệu: `HR17_DATA_SPLIT/train.pkl`.
- Thiết bị mô phỏng: GPU PhysX, CUDA `cuda:0`.

Pipeline hoàn tất 2 iterations và tạo các checkpoint `model_0.pt`, `model_1.pt`, `model_2.pt`, cùng các tệp cấu hình `env_cfg.json` và `train_cfg.json`.

Thư mục kết quả:

`legged_gym/logs/h1:teleop/26_11_15_12-15-00_/`

**Ý nghĩa:** Smoke test xác nhận pipeline có thể nạp dữ liệu, thu thập rollout, cập nhật policy và lưu checkpoint. Đây không phải kết quả huấn luyện chính thức.

## 5.2. Huấn luyện PPO chính thức

Đã thực hiện huấn luyện PPO trên tập Train với cấu hình:

| Thông số | Giá trị |
|---|---|
| Robot | Unitree H1 |
| Thuật toán | PPO |
| Policy | ActorCritic |
| Dữ liệu | `HR17_DATA_SPLIT/train.pkl` |
| Số iterations | 1.000 |
| Số bước mỗi iteration | 24 |
| Tổng timesteps theo cấu hình | 24.000 |
| Thiết bị mô phỏng | GPU PhysX, CUDA `cuda:0` |
| Chu kỳ lưu checkpoint | Mỗi 100 iterations |

Thư mục huấn luyện:

`legged_gym/logs/h1:teleop/26_11_16_17-27-39_/`

**Kết quả:**

- Quá trình huấn luyện hoàn tất 1.000 iterations.
- Checkpoint cuối `model_1000.pt` được lưu thành công.
- Các checkpoint trung gian được lưu theo chu kỳ.
- Hai tệp cấu hình `env_cfg.json` và `train_cfg.json` được lưu trong thư mục run.

Việc hoàn thành 1.000 iterations xác nhận quá trình huấn luyện đã chạy hết số vòng lặp được đặt. Điều này không tự chứng minh policy đã hội tụ hoặc đạt chất lượng tracking mong muốn; cần căn cứ vào kết quả đánh giá độc lập.

## 5.3. Phân tích TensorBoard

Các nhóm chỉ số đã được kiểm tra gồm:

- `Train/mean_reward`.
- `Train/mean_episode_length`.
- `Loss/value_function`.
- `Loss/surrogate`.
- `Perf/total_fps`.
- Các thành phần reward liên quan đến tracking và chuyển động.

Một số thống kê theo từng khoảng iterations:

| Khoảng iterations | Mean reward trung bình | Episode length trung bình |
|---|---:|---:|
| 1–100 | -379,227 | 43,67 |
| 101–200 | -405,865 | 39,83 |
| 201–300 | -417,086 | 31,40 |
| 301–400 | -383,769 | 25,40 |
| 401–500 | -471,918 | 27,17 |
| 501–600 | -566,381 | 29,09 |
| 601–700 | -592,964 | 28,87 |
| 701–800 | -606,705 | 26,64 |
| 801–900 | -617,948 | 26,99 |
| 901–1000 | -562,812 | 27,56 |

**Nhận xét:** Mean reward trở nên âm hơn rõ rệt trong các giai đoạn sau khoảng 400–500 iterations; episode length cũng giảm so với giai đoạn đầu. Ở khoảng 901–1000 có dấu hiệu cải thiện tương đối so với giai đoạn 801–900, nhưng chưa trở lại mức đầu quá trình. Các quan sát này cho thấy quá trình học chưa thể được xem là ổn định chỉ dựa trên việc hoàn thành đủ iterations.

Loss của value function có độ lớn và dao động đáng kể. Chỉ số này cần được xem xét cùng cách chuẩn hóa reward/return và các thành phần loss; không nên dùng riêng nó để kết luận nguyên nhân huấn luyện chưa tốt.

## 5.4. Sàng lọc checkpoint trên motion Validation đầu tiên

Sau huấn luyện, đã sàng lọc 5 checkpoint: 100, 200, 300, 400 và 1000. Các checkpoint được thử trên cùng motion Validation đầu tiên.

| Checkpoint | Số frame ghi nhận | MPJPE trung bình (m) | Trạng thái |
|---|---:|---:|---|
| Model 100 | 92 | 0,291465 | Dừng sớm do gravity termination |
| Model 200 | 77 | 0,310558 | Dừng sớm do gravity termination |
| Model 300 | 56 | 0,280490 | Dừng sớm do gravity termination |
| Model 400 | 66 | 0,256987 | Dừng sớm do gravity termination |
| Model 1000 | 46 | 0,385925 | Dừng sớm do gravity termination |

Checkpoint 400 có MPJPE trung bình thấp nhất trong các đoạn dữ liệu đã ghi nhận. Tuy nhiên, checkpoint này cũng bị termination sớm; do đó không thể xem 0,256987 m là điểm số của toàn bộ motion hoặc toàn bộ tập Validation.

Các lần chạy có số frame khác nhau nên các giá trị trung bình trên các đoạn chưa hoàn chỉnh không phải phép so sánh đầy đủ về hiệu năng trên toàn bộ Validation.

**Kết luận sàng lọc:** Chưa có checkpoint nào trong 5 checkpoint hoàn thành motion Validation đầu tiên. Chưa đủ cơ sở chọn một checkpoint là mô hình tốt nhất theo đánh giá hoàn chỉnh.

## 5.5. Trạng thái đánh giá Validation và Test

- Evaluator đã được xây dựng và có thể nạp checkpoint.
- Đã sàng lọc 5 checkpoint trên motion Validation đầu tiên.
- Cả 5 lần đều dừng sớm do gravity termination.
- Chưa hoàn thành đánh giá toàn bộ 4 sequence Validation.
- Chưa có kết quả đánh giá Test chính thức.
- Không điều chỉnh ngưỡng gravity hoặc bỏ qua termination để tạo kết quả hoàn thành giả tạo.

### Kết luận Tiến độ 3

Đã hoàn thành huấn luyện PPO 1.000 iterations và lưu checkpoint. Đã phân tích log TensorBoard và thực hiện sàng lọc checkpoint trên motion Validation đầu tiên. Tuy nhiên, các checkpoint được thử đều dừng sớm do gravity termination, vì vậy chất lượng tracking trên toàn bộ Validation và Test chưa được xác nhận.

---

# TIẾN ĐỘ 4 – ĐÁNH GIÁ ĐẦY ĐỦ, QUÉT THAM SỐ VẬT LÝ VÀ OOD

## Bộ đánh giá mở rộng

- Script mới `legged_gym/legged_gym/scripts/evaluate_hr17_full.py`: chạy mọi chuỗi trong tệp motion, ghi cả kết thúc sớm (thời gian trụ, nguyên nhân, g_x, g_y), không raise.
- Tắt toàn bộ ngẫu nhiên hóa. Phát hiện: `evaluate_hr17.py` cũ chưa tắt `randomize_torque_rfi` và `randomize_motion_ref_xyz`.
- Kiểm tra tái lập: với `+hr17.keep_rfi=true`, checkpoint 100 cho đúng số cũ (MPJPE 0,29146 m; trụ 1,84 s) – log `HR17_SIM2SIM/logs/test_keeprfi_ck100.log`.
- Quét tham số: đặt khoảng ngẫu nhiên hóa về một giá trị `[v, v]` qua `+hr17.friction / mass_scale / pd_scale / delay`.
- Đã đối chiếu với repository gốc (commit 750f1fa): `HR17_SIM2SIM/git_diff_vs_upstream.txt`. Bản gốc có lỗi `projected_gravity` dùng `self.clear`; dự án đã sửa thành `self.gravity_vec`.

## Validation đầy đủ (4 chuỗi × 10 checkpoint, không nhiễu)

| Checkpoint | Hoàn thành | Trụ TB (s) | Tỷ lệ trụ | MPJPE TB (m) | MPJPE 0,4 s đầu (m) |
|---|---:|---:|---:|---:|---:|
| model_100 | 0/4 | 0,97 | 25,5 % | 0,220 | 0,128 |
| model_200 | 0/4 | 1,27 | 31,9 % | 0,258 | 0,146 |
| model_300 | 0/4 | 1,02 | 26,0 % | 0,275 | 0,157 |
| model_400 | 0/4 | 1,00 | 25,6 % | 0,228 | 0,120 |
| model_500 | 0/4 | 0,77 | 18,4 % | 0,266 | 0,150 |
| model_600 | 0/4 | 0,88 | 24,7 % | 0,237 | 0,139 |
| model_700 | 0/4 | 0,60 | 17,7 % | 0,329 | 0,231 |
| model_800 | 0/4 | 0,88 | 21,1 % | 0,317 | 0,167 |
| model_900 | 0/4 | 0,67 | 16,8 % | 0,246 | 0,159 |
| model_1000 | 0/4 | 0,86 | 21,5 % | 0,339 | 0,172 |

Mọi lượt chạy kết thúc do gravity termination. Tiêu chí chọn (đặt trước): thời gian trụ TB lớn nhất → **model_200**.

## Test (chạy 1 lần, model_200)

| Chuỗi | Độ dài (s) | Trụ (s) | Kết thúc | MPJPE TB (m) |
|---|---:|---:|---|---:|
| ACCAD E9 – body hook left | 2,73 | 1,54 | gravity | 0,284 |
| KIT 442 Punch01 | 6,40 | 1,38 | gravity | 0,239 |
| ACCAD E8 – uppercut right | 2,53 | 1,46 | gravity | 0,319 |
| ACCAD E14 – body cross right | 2,43 | 1,02 | gravity | 0,318 |
| KIT 572 punch_right01 | 5,23 | 1,66 | gravity | 0,326 |

Tổng: 0/5 hoàn thành, trụ TB 1,41 s, MPJPE TB 0,297 m.

## Sim2Sim ① – quét tham số vật lý (9 chuỗi held-out)

| Điều kiện | Hoàn thành | Trụ TB (s) | MPJPE 0,4 s đầu (m) |
|---|---:|---:|---:|
| baseline | 0/9 | 1,33 | 0,141 |
| friction_0.25 | 0/9 | 1,13 | 0,144 |
| friction_0.5 | 0/9 | 1,31 | 0,140 |
| friction_0.75 | 0/9 | 1,27 | 0,140 |
| friction_1.5 | 0/9 | 1,36 | 0,140 |
| friction_2.0 | 0/9 | 1,29 | 0,143 |
| mass_0.8 | 0/9 | 1,29 | 0,136 |
| mass_0.9 | 0/9 | 1,27 | 0,135 |
| mass_1.1 | 0/9 | 1,31 | 0,142 |
| mass_1.2 | 0/9 | 1,24 | 0,149 |
| pd_0.7 | 0/9 | 1,44 | 0,150 |
| pd_0.85 | 0/9 | 1,23 | 0,145 |
| pd_1.15 | 0/9 | 1,34 | 0,140 |
| pd_1.3 | 0/9 | 1,12 | 0,146 |
| delay_1 | 0/9 | 1,20 | 0,139 |
| delay_2 | 0/9 | 1,27 | 0,137 |
| delay_3 | 0/9 | 1,37 | 0,123 |
| rfi_on | 0/9 | 1,30 | 0,139 |

## Sim2Sim ② – chuyển động OOD (`HR17_SIM2SIM/create_ood.py`)

| Nhóm | Số chuỗi | Hoàn thành | Trụ TB (s) | MPJPE 0,4 s đầu (m) |
|---|---:|---:|---:|---:|
| Trong phân bố (9 motion held-out) | 9 | 0/9 | 1,33 | 0,141 |
| Đứng yên (giữ tư thế đầu) | 1 | 0/1 | 1,04 | 0,169 |
| Giơ hai tay lên cao | 1 | 0/1 | 1,62 | 0,151 |
| Dang ngang hai tay | 1 | 0/1 | 1,48 | 0,150 |
| Xoay thân ±0,7 rad | 1 | 0/1 | 1,22 | 0,145 |
| Vẫy tay phải | 1 | 0/1 | 1,46 | 0,154 |
| Đấm nhanh ×2 (4 motion Validation) | 4 | 1/4 | 1,26 | 0,139 |

### Kết luận Tiến độ 4

Đã có đánh giá đầy đủ Validation/Test, quét tham số vật lý và OOD, có log và kịch bản chạy lại (`HR17_SIM2SIM/`). Không chuỗi nào được hoàn thành ở Validation, Test và mọi điều kiện quét; trong OOD chỉ chuỗi đấm nhanh ×2 dài 1,4 s chạy hết (ngắn hơn thời gian trụ); chính sách hiện tại chưa giữ được thăng bằng, nên các thí nghiệm Sim2Sim chỉ đo độ nhạy. Chưa chuyển sang bộ mô phỏng thứ hai (MuJoCo).

---

# 6. ĐỐI CHIẾU VỚI YÊU CẦU ĐỀ TÀI

| Yêu cầu | Bằng chứng hiện có | Trạng thái |
|---|---|---|
| Sử dụng robot Unitree H1 trong mô phỏng | Cấu hình H1 Teleop và các lần chạy Isaac Gym | Đã thực hiện |
| Huấn luyện policy điều khiển | PPO ActorCritic, 1.000 iterations, checkpoint được lưu | Đã thực hiện |
| Đo sai số bám chuyển động | Đã xây dựng cách ghi MPJPE và evaluator; có số liệu từng đoạn nhưng các lần đánh giá Validation dừng sớm | Đã triển khai một phần; chưa có đánh giá hoàn chỉnh |
| Tách dữ liệu Train/Validation/Test | 20/4/5 sequence, không trùng lặp | Đã thực hiện |
| Kiểm chứng trên Test | Test 1 lần với model_200: 0/5 hoàn thành (Tiến độ 4) | Đã thực hiện |
| Sim2Sim | Theo đề bài: quét tham số + OOD trong Isaac Gym (Tiến độ 4); chưa chuyển sang MuJoCo | Một phần |
| Quét tham số vật lý | 18 điều kiện × 9 chuỗi held-out (Tiến độ 4) | Đã thực hiện |
| Chuyển động OOD ngoài phân bố huấn luyện | 9 chuyển động tổng hợp (Tiến độ 4) | Đã thực hiện |

## 7. HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 7.1. Hạn chế

1. Tập dữ liệu hiện tại gồm các chuyển động đấm/võ thuật, chưa đa dạng loại hành động.
2. PPO hoàn thành 1.000 iterations nhưng log reward và episode length chưa cho thấy xu hướng cải thiện ổn định.
3. Các checkpoint được sàng lọc đều dừng sớm ở motion Validation đầu tiên do gravity termination.
4. Validation/Test đầy đủ (Tiến độ 4) cho thấy không chuỗi nào được bám hết; chính sách ngã sau khoảng 1–1,5 s.
5. Quét tham số và OOD chỉ chạy một lần, một hạt giống, trong Isaac Gym; OOD là chuyển động tổng hợp; chưa chuyển sang MuJoCo.
6. MPJPE từ smoke test chỉ có giá trị kiểm tra ban đầu; cần bảo đảm thời điểm lấy trạng thái khớp và quy trình reset không làm sai lệch phép đo.

### 7.2. Hướng phát triển

- Kiểm tra nguyên nhân policy làm robot mất ổn định và phân tích các thành phần reward, trạng thái và điều kiện termination.
- Rà soát quy trình lấy mẫu MPJPE, bảo đảm dữ liệu dự đoán và tham chiếu thuộc cùng thời điểm mô phỏng.
- Cải thiện dữ liệu huấn luyện bằng cách bổ sung các nhóm chuyển động phù hợp với phạm vi nghiên cứu.
- Hoàn thiện quy trình đánh giá Validation trước khi thực hiện Test.
- Thiết kế thí nghiệm Sim2Sim và quét tham số vật lý có kiểm soát, ghi lại cấu hình và kết quả cho từng trường hợp.
- Bổ sung motion OOD độc lập với nhóm chuyển động Train để kiểm tra khả năng tổng quát hóa.

---

# 8. DANH MỤC TỆP VÀ MINH CHỨNG CHÍNH

| Tệp/thư mục | Vai trò |
|---|---|
| `HR17_DATA_SPLIT/create_split.py` | Script chia dữ liệu |
| `HR17_DATA_SPLIT/train.pkl` | Tập Train |
| `HR17_DATA_SPLIT/validation.pkl` | Tập Validation |
| `HR17_DATA_SPLIT/test.pkl` | Tập Test |
| `HR17_DATA_SPLIT/split_manifest.json` | Thông tin chia tập |
| `legged_gym/legged_gym/scripts/evaluate_hr17.py` | Script đánh giá HR-17 |
| `legged_gym/logs/h1:teleop/26_11_16_17-27-39_/model_1000.pt` | Checkpoint cuối của lần huấn luyện 1.000 iterations |
| `legged_gym/logs/h1:teleop/26_11_16_17-27-39_/env_cfg.json` | Cấu hình môi trường được lưu |
| `legged_gym/logs/h1:teleop/26_11_16_17-27-39_/train_cfg.json` | Cấu hình huấn luyện được lưu |
| `legged_gym/logs/h2o_evaluation/validation_mpjpe_model*.csv` | CSV sàng lọc các checkpoint |
| `HR17_KET_QUA/mpjpe.csv` | CSV MPJPE thử nghiệm ban đầu |
| `legged_gym/legged_gym/scripts/evaluate_hr17_full.py` | Bộ đánh giá mở rộng (Tiến độ 4) |
| `HR17_SIM2SIM/` | Kịch bản, log, CSV và biểu đồ Validation/Test/quét tham số/OOD |
| `legged_gym/logs/h2o_evaluation/hr17_full/` | CSV từng frame và bảng tổng hợp của bộ đánh giá mở rộng |
| `bieu_do_mo_phong.png` | Biểu đồ mô phỏng; cần dùng bản đã kiểm tra bố cục |

**Lưu ý về minh chứng:** Đường dẫn trong bảng là các đường dẫn đã được ghi nhận trong quá trình thực hiện. Khi bàn giao, cần kiểm tra lại file thực tế trong ZIP hoặc thư mục dự án; không đưa một tệp vào phụ lục nếu tệp đó không có trong bản bàn giao cuối cùng.

---

# 9. KẾT LUẬN CHUNG

Trong quá trình thực hiện HR-17, đã thiết lập môi trường mô phỏng Isaac Gym cho robot Unitree H1, khảo sát mã nguồn H2O, xây dựng bộ dữ liệu Train/Validation/Test theo sequence, triển khai bước ghi MPJPE, xây dựng evaluator và hoàn thành một lần huấn luyện PPO với 1.000 iterations.

Kết quả thực nghiệm cho thấy pipeline huấn luyện có thể chạy hoàn tất và lưu checkpoint. Tuy nhiên, việc hoàn thành huấn luyện không đồng nghĩa với việc mô hình đã đạt chất lượng tracking. Trong các lần sàng lọc, 5 checkpoint được thử đều dừng sớm do gravity termination trên motion Validation đầu tiên. Vì vậy, chưa có kết quả Validation hoặc Test hoàn chỉnh để kết luận mức độ tái lập hiệu năng của công trình.

Tiến độ 4 đã bổ sung đánh giá đầy đủ Validation/Test, quét tham số vật lý (18 điều kiện) và chuyển động OOD (9 chuỗi); mọi kết quả đều xác nhận chính sách chưa giữ được thăng bằng. Đây là những giới hạn cần nêu rõ trong báo cáo và là hướng phát triển tiếp theo.

**Đánh giá tổng quát:** Đã hoàn thành các công việc chuẩn bị, triển khai pipeline, huấn luyện thử nghiệm chính thức và chẩn đoán đánh giá; mục tiêu kiểm chứng định lượng đầy đủ vẫn chưa hoàn thành. Báo cáo cần phân biệt rõ kết quả đã có bằng chứng với các nội dung còn thiếu, bảo đảm tính trung thực và khả năng đối chiếu.

---

## 10. GHI CHÚ TRƯỚC KHI NỘP

1. Kiểm tra lại toàn bộ đường dẫn và sự tồn tại của các tệp minh chứng trong bản ZIP cuối.
2. Chỉ chèn biểu đồ `bieu_do_mo_phong.png` nếu đã kiểm tra nội dung và chú thích.
3. Không sử dụng MPJPE từ `model_2.pt` làm kết quả chính thức.
4. Không gọi MPJPE của các đoạn Validation bị dừng sớm là điểm số toàn bộ Validation.
5. Không ghi rằng đã hoàn thành Test, Sim2Sim, quét tham số vật lý hoặc OOD khi chưa có minh chứng.
6. Nếu có kết quả thực nghiệm mới, bổ sung vào đúng giai đoạn và cập nhật bảng đối chiếu yêu cầu.
7. Trong báo cáo Word, phần mô tả lý thuyết H2O cần trích dẫn bài báo gốc và phân biệt rõ phương pháp trong công trình với những điều chỉnh trong dự án thực nghiệm.
