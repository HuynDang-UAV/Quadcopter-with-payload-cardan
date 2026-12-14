# UAV mang tải treo cứng: SMC + bộ bù học sâu TCN (PX4 X500, mô phỏng SITL)

Đồ án môn Robot và AI (PRRO317129). Máy bay PX4 X500 mang tải treo bằng thanh cứng, móc lệch tâm `(lx, ly)`. Bộ điều khiển
nền là SMC trong Simulink. Đóng góp chính là một mạng TCN nhân quả hai tốc độ (125 Hz) làm hai việc:

- **A. Ước lượng góc lắc tải** `[alpha, beta, d_alpha, d_beta]`, thay cho cảm biến góc lắc.
- **B. Dự đoán mô-men bù** `tau_comp (x, y)` cho các bước 0..10 (0..80 ms) để triệt tiêu mô-men do móc lệch tâm và trễ động cơ.

Trạng thái: **đang thực hiện** (cập nhật 2026-12-14). Kho này chứa mã nguồn, công cụ phân tích và nhật ký thí nghiệm.
Dữ liệu thô, checkpoint (`*.pt`, `*.onnx`), model Simulink (`*.slx`) và tập lệnh MATLAB (`*.m`) **không** nằm trong kho
(xem `.gitignore`); xem mục "Tái tạo" bên dưới.

## 1. Bài toán và định nghĩa thí nghiệm

| Điều kiện | Mô tả |
|---|---|
| **B0** | SMC tư thế **không** bù lệch tâm, không khai báo `lx, ly, mp` (`tau_g` tắt). |
| **B0 + I** | B0 cộng tác động tích phân vào mặt trượt tư thế (`ki = att_param(:,8)`), đối thủ cổ điển công bằng không cần khai báo. |
| **AI** | B0 (hoặc B0 + I) cộng bù TCN (`tcn_comp_enable = 1`). |

Chỉ số chính không phụ thuộc hệ số thời gian k: sai số tư thế tĩnh (`sp - att`), lệch vị trí khi treo (hover offset),
đỉnh roll/pitch lúc cất cánh, swing thật. Mỗi điều kiện có tối thiểu 3 chuyến bay (mục tiêu 5), xen kẽ khi có thể, tham số
đóng băng được ghi trong JSON log. Kết quả âm được báo cáo.

## 2. Phương pháp

- **Mô hình vật lý:** `Training/dynamics_torch.py`, Lagrange 8 bậc tự do (vị trí, rpy, alpha, beta). Sinh tự động từ MATLAB.
- **Nhãn:** mô-men bù = phần dư động lực học ngược `Q_full - Q_nom` với `mp, lx, ly` thật. Nhãn **không phụ thuộc bộ điều khiển**.
- **Tiền xử lý:** `Training/preprocess_dataset_v3.py` (lọc Savitzky-Golay/Butterworth, kiểm tra vật lý, chia theo file, thống kê
  chỉ từ tập huấn luyện). Phiên bản v3 sửa lực kéo rotor trong `T_psi` và thêm kênh vận tốc (21 đầu vào).
- **Mô hình:** `Training/train_tcn_v3.py` (TCN hai tốc độ 64 mẫu @125 Hz và 125 mẫu stride 5, đầu bất định sigma, cổng OOD).
  `Training/train_gru_v1.py` là đối chứng GRU cùng số phép nhân. Suy luận streaming ONNX khớp PyTorch dưới 1e-5.
- **Triển khai:** `WSL File/tcn_node*.py` (ROS 2, cùng giao diện 18 vào / 10 ra), chọn bằng `tcn_model_select`
  (1 v2, 2 v2d, 3 V3, 4 GRU, 5 v2_fast, 6 v3a, 7 v3a_fast).
- **Chiến dịch bay:** `fly_interleaved_tcn.py` (MATLAB Engine + WSL2: PX4 SITL, Gazebo, MicroXRCEAgent, ros_gz_bridge).
- **Phân tích:** `claude_tool/` (báo cáo từng chiến dịch, replay log qua lõi TCN, so sánh offline).

## 3. Kết quả offline (cùng tập kiểm tra, Collect V2, 621.502 hàng, 104 tập)

| Mô hình | Sai số góc RMSE tổng | Trung vị theo tập | Thiên lệch beta theo vx |
|---|---|---|---|
| V2 (dữ liệu cũ, 70 epoch) | 2,66° | 1,04° | -3,36°/(m/s) |
| A0 (công thức v2, dữ liệu mới) | 1,41° | 0,80° | -1,07 |
| A1 = V3 (thêm drag/vận tốc, 100 epoch) | **1,155°** | **0,42°** | +0,04 |
| GRU v1 | 1,074° | - | - |

Giảm sai số mô-men so với dự đoán không: 87,6 % (V2) lên 89,4 % (V3). V3 **kém hơn V2** khi swing lớn hơn 20° (6,7° so với 4,1°)
vì dữ liệu mới chỉ có 2 % hàng trong chế độ này. GRU tốt hơn nhẹ về độ chính xác (không tách khỏi nhiễu seed) nhưng tốn
71 lần số phép tính mỗi bước, nên lập luận chống GRU là chi phí, không phải độ chính xác (chưa đo trên Raspberry Pi 4).
Replay 16 chuyến bay E1: sai số góc lắc 3,30° (V1) xuống 0,88° (V3), tốt hơn trong 16/16 chuyến.

## 4. Kết quả bay (tóm tắt; chi tiết ở `docs/experiments.md`)

| Chiến dịch | Nội dung | Kết quả chính |
|---|---|---|
| E0 | B0 so với V1, mp 0,5, L 1 | sai số tĩnh 6,36° xuống 3,36°, cross-track 1,02 xuống 0,52 m (p < 1e-4) |
| E1 | quỹ đạo hourglass 3D (3 m/s) | cross-track 5,11 xuống 0,92 m (lệch tâm); phát hiện lỗi vận tốc/drag trong đầu vào |
| E2, E3 | 5 mô hình AI so với B0 ở 3 kịch bản | sai số tĩnh 20,0° xuống 3,5-5,0° (lệch tâm); **kết quả âm:** tăng swing 15-31 % khi đồng tâm |
| E4 | khởi động nhanh H6; v3a | t50 của `tau_c` 4,06 s xuống 0,99 s; v3a làm tăng swing (4,14°) |
| E5 | B0 + I (tích phân), TCN tắt | sai số tĩnh 2,67° xuống 0,6-1,0°; ki 16 kém hơn ki 8 |
| E6 | B0 + I so với TCN + I, +0,05/0,06/0,08 | TCN giảm đỉnh cất cánh 28,8° xuống 13,8°; **gain 0,9 bị trôi** (swing 10° với v3a) |
| E7, E8 | +0,08, xen kẽ, quét gain | B0 + I thất bại **10/10**, TCN gain 0,5 thất bại **0/10** (p ~ 1e-5); gain 0,3 thất bại 4/5; cửa sổ gain 0,5-0,7 |

**Kết luận hiện tại:** ở lệch tâm 0,08 m, bộ điều khiển có tích phân không cất cánh được (10/10 thất bại); thêm TCN với gain
được giới hạn thì cất cánh ổn định (0/10), nhưng gain 0,9 làm đầu ra TCN trôi chậm khi đã có tích phân. Phần tích phân gánh
mô-men tĩnh, TCN đóng góp ở giai đoạn cất cánh. Bài học khác: các mô hình AI chưa phân biệt được nhau ở roll/pitch, và khi tải
đồng tâm thì bù học được làm xấu đi (cần giảm phần động của `tau_c`).

## 5. Hướng tiếp theo (chưa thực hiện): "bánh đà" học liên tục

Mục tiêu: bay càng nhiều, mô hình càng tốt, vẫn lấy TCN làm gốc, có cơ chế không làm hỏng mô hình đang chạy.

0. Hạ tầng champion/challenger (bundle bất biến, tập vàng, chế độ bóng, bay thử, rollback).
1. Chẩn đoán độ lợi vòng (đã làm offline: vòng hồi tiếp dương đi qua `sp_eff`, không phải `tau_raw`; độ lợi vòng khoảng `gain x 1,0-1,5`, nên cửa sổ gain 0,5-0,7) và kiểm vật lý `tau_ff = r x T_psi` (đã làm: khớp nhãn tĩnh 4-6 %, giảm 81-93 % mô-men so với không bù).
2. Cỗ máy thu thập: mỗi chuyến bay ngẫu nhiên hoá `mp, L, lx, ly` và gain, log đi thẳng vào tiền xử lý.
3. Tách nhãn thành phần động, huấn luyện có phạt độ nhạy và chưng cất từ champion; đầu ước lượng `(lx, ly, mp)`.
4. (Tùy chọn) huấn luyện khép kín trong mô phỏng khả vi.

## 6. Cấu trúc thư mục

```
Training/            preprocess v2/v3, train TCN v1/v2/v3, train GRU, dynamics_torch, norm_stats của các tập
WSL File/            node ROS 2 (tcn_node*.py), cầu PX4 (px4_matlab_bridge.py)  # chép sang WSL
Collect_data_v1|v2/  bộ điều phối thu thập dữ liệu (MATLAB Engine + WSL2)
claude_tool/         công cụ phân tích, so sánh, báo cáo chiến dịch (chạy từ thư mục gốc)
fly_interleaved_tcn.py   chiến dịch bay tự động
Dataset_Inspector.html   công cụ xem và gộp tập dữ liệu (chạy trong trình duyệt)
matlab_simulink_log/VERSION_LOG.md   mô hình/node nào được dùng cho log nào
CLAUDE.md            ghi chú dự án đầy đủ (quy tắc, kết quả từng chiến dịch)
```

## 7. Tái tạo

Cần: Python (PyTorch, ONNX Runtime, pandas, scipy), MATLAB R2024a có MATLAB Engine cho Python, WSL2 Ubuntu-22.04 với
ROS 2 Humble, PX4-Autopilot (`make px4_sitl gz_x500_payload`), MicroXRCEAgent. Các file `*.slx`, `*.m` và dữ liệu không được
đăng; liên hệ tác giả để nhận. Chạy các công cụ từ thư mục gốc, ví dụ:

```
python Training\preprocess_dataset_v3.py --raw_dir <tập dữ liệu> --out_dir Training\norm_dataset_v3
python Training\train_tcn_v3.py
python claude_tool\integral_report.py --day 20261214 --from_ts 1509
```
