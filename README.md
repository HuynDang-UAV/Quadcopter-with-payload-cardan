<div align="center">

# 🚁 Drone mang tải treo với mạng TCN

**Mạng học sâu giúp drone cất cánh êm và tự biết tải đang lắc thế nào, không cần gắn cảm biến góc lắc**

![PX4](https://img.shields.io/badge/PX4-v1.14_SITL-1f6feb)
![Gazebo](https://img.shields.io/badge/Gazebo-X500_+_tải_treo-f58113)
![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314e)
![Simulink](https://img.shields.io/badge/MATLAB_Simulink-R2024a-e16737)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-125_Hz-005ced)
![PyQt5](https://img.shields.io/badge/Trạm_điều_khiển-PyQt5-41cd52)

<img src="docs/images/phat_lai_chuyen_bay.gif" width="820" alt="Phát lại một chuyến bay số 8">

<sub>Phát lại chuyến bay mô phỏng 10:52 ngày 30/12/2026: tải 0.8 kg, thanh treo 2 m, điểm treo lệch 10 cm theo cả hai trục.<br>
Chấm xanh là vị trí tải do TCN ước lượng, vòng cam là vị trí đo bằng cảm biến khớp.</sub>

</div>

---

## 📌 Mục lục

[🎯 Bài toán](#-bài-toán) •
[✨ Kết quả chính](#-kết-quả-chính) •
[🗺️ Quy trình](#️-quy-trình-tổng-thể) •
[1️⃣ Thu thập](#1️⃣-thu-thập-dữ-liệu) •
[2️⃣ Kiểm tra](#2️⃣-kiểm-tra-dữ-liệu-với-dataset-inspector) •
[3️⃣ Tiền xử lý](#3️⃣-tiền-xử-lý) •
[4️⃣ Huấn luyện](#4️⃣-huấn-luyện) •
[5️⃣ Triển khai](#5️⃣-đưa-mạng-vào-vòng-điều-khiển) •
[6️⃣ Bay với GCS](#6️⃣-bay-thực-nghiệm-với-trạm-điều-khiển) •
[7️⃣ Xem lại](#7️⃣-xem-lại-chuyến-bay-trong-3d) •
[⚡ Dùng thử](#-dùng-thử-không-cần-mô-phỏng) •
[🛠️ Cài đặt](#️-cài-đặt-để-bay-mô-phỏng) •
[⚠️ Giới hạn](#️-giới-hạn)

## 🎯 Bài toán

Drone PX4 X500 mang một tải treo bằng **thanh cứng**. Trong thực tế người dùng hiếm khi treo tải đúng tâm, và điều đó gây ra hai khó khăn:

- ⚖️ **Điểm treo lệch tâm** tạo một moment kéo nghiêng thân, mạnh nhất đúng lúc tải vừa rời mặt đất.
- 🎐 **Tải lắc** theo chuyển động của drone, nhưng drone thường không có cảm biến đo góc lắc.

Bộ điều khiển trượt (SMC, có khâu tích phân) trong Simulink giữ vai trò điều khiển chính. Một mạng **TCN nhân quả** chạy song song ở 125 Hz và làm hai việc:

| | Nhiệm vụ | Dùng để làm gì |
|:-:|---|---|
| 💪 | **Bù moment** do điểm treo lệch | Cộng vào moment roll, pitch của SMC. Người dùng không phải khai báo độ lệch |
| 👁️ | **Cảm biến ảo** cho góc và tốc độ góc lắc của tải | Theo dõi tải khi bay. Hiện chưa đưa vào vòng điều khiển |

## ✨ Kết quả chính

So sánh các chuyến bay có và không có TCN, cùng bộ điều khiển SMC, tải 0.8 kg, thanh treo 1 m và 2 m:

| Điểm treo lệch 0.10 đến 0.14 m | SMC | SMC + TCN |
|---|:-:|:-:|
| 🟢 Số chuyến bay ổn định | 7 / 24 | **24 / 24** |
| 🟠 Số chuyến dao động kéo dài *(tốc độ góc RMS trên 15 °/s)* | 13 | 0 |
| 🔴 Số chuyến bị lật | 4 | 0 |
| Đỉnh sai số tư thế khi cất cánh *(trung bình, bỏ chuyến lật)* | 33.0° | **11.9°** |
| Góc lắc RMS của tải khi cất cánh *(trung bình, bỏ chuyến lật)* | 17.9° | **6.7°** |

<div align="center">
<img src="docs/images/kq_sai_so_tu_the.png" width="720" alt="Sai số tư thế theo độ lệch điểm treo">
</div>

👁️ **Cảm biến ảo**, tính trên 69 chuyến bay có TCN: sai số RMSE 0.70° với góc α và 0.67° với góc β. Nếu coi thanh treo gắn cứng vào thân thì sai số là 2.40°, còn suy từ gia tốc của drone là 2.64°.

<div align="center">
<img src="docs/images/kq_cam_bien_ao.png" width="640" alt="Góc khớp do TCN ước lượng so với cảm biến khớp">
</div>

> [!NOTE]
> **Khi nào TCN không giúp được?** Điểm treo lệch từ 0.08 m trở xuống thì SMC tự giữ được tư thế khi bay quỹ đạo. Ở vùng 0.02 đến 0.08 m, TCN vẫn làm cất cánh êm hơn, nhưng sai số bám vị trí ngang lại tăng từ 0.48 lên 0.56 m. Treo đúng tâm thì hai bên gần như nhau, riêng đỉnh sai số tư thế khi cất cánh tăng từ 1.2° lên 2.4°.

<sub>Số liệu từng chuyến bay: <a href="claude_tool/compare_out/sweep_v5_metrics.csv">sweep_v5_metrics.csv</a>. Các chuyến này dùng node TCN chưa có bộ lọc ở mục 5. Chỉ một phần được bay xen kẽ có và không có TCN.</sub>

## 🗺️ Quy trình tổng thể

```mermaid
flowchart LR
    A["🛰️ Thu thập<br/>600 chuyến bay ngẫu nhiên"] --> B["🔍 Dataset Inspector<br/>cân bằng, vật lý, bất thường"]
    B --> C["🧹 Tiền xử lý<br/>lọc, gán nhãn, chia tập"]
    C --> D["🧠 Huấn luyện<br/>TCN hai tốc độ"]
    D --> E["📦 Triển khai<br/>ONNX + node ROS 2"]
    E --> F["🎮 Bay với GCS<br/>PX4 + Gazebo + Simulink"]
    F --> G["🎬 Xem lại 3D<br/>đánh giá chuyến bay"]
    G ~~~ Z["&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"]
    style Z fill:none,stroke:none
```

## 1️⃣ Thu thập dữ liệu

📂 [`Collect_data_v5/auto_collect_uav_dataset_v5.py`](Collect_data_v5/auto_collect_uav_dataset_v5.py)

Mở file trong VS Code, bấm **Run**. Script tự mở Simulink, PX4 và Gazebo, bay hết chuyến này đến chuyến khác cho đủ số lượng, và tự loại chuyến bị lật hoặc mất tín hiệu góc lắc. Mỗi chuyến có một bộ tham số ngẫu nhiên riêng:

| Tham số | Khoảng | | Tham số | Khoảng |
|---|:-:|---|---|:-:|
| Khối lượng tải | 0.01 – 0.80 kg | | Loại quỹ đạo | 6 loại, mỗi loại 100 chuyến |
| Chiều dài thanh treo | 0.5 – 2.0 m | | Tần số ghi | 125 Hz |
| Độ lệch điểm treo mỗi trục | ± 0.10 m | | Tổng cộng | **600 file, 9.3 giờ** |

Đổi `COLLECT_MODE` sang `"bc_test"` để thu bộ kiểm tra ngoại suy gồm 60 chuyến, điểm treo lệch 0.10 đến 0.12 m. Bộ này **không bao giờ** dùng để huấn luyện.

## 2️⃣ Kiểm tra dữ liệu với Dataset Inspector

📂 [`Dataset_Inspector.html`](Dataset_Inspector.html) là trang web chạy ngay trên máy: không cần cài đặt, không gửi dữ liệu đi đâu. Mở bằng Chrome hoặc Edge rồi chọn thư mục dữ liệu.

<div align="center">
<img src="docs/images/inspector_tong_quan.png" width="49%" alt="Tổng quan bộ dữ liệu V5">
<img src="docs/images/inspector_can_bang.png" width="49%" alt="Phân bố tham số của bộ dữ liệu V5">
</div>

- ✅ **Cân bằng:** tham số có rải đều trong khoảng đã khai báo không, vùng nào còn thiếu.
- 🔬 **Đúng vật lý:** tần số lắc theo chiều dài thanh, lực nâng theo khối lượng tải.
- 🚩 **Bất thường:** đánh dấu file rung, file mất nhãn góc lắc. Có thể chuyển file sang khu cách ly.
- 🧩 **Gộp dữ liệu:** chọn file từ nhiều bộ để lấp những vùng còn thiếu.

## 3️⃣ Tiền xử lý

📂 [`Training/preprocess_dataset_v5.py`](Training/preprocess_dataset_v5.py), chọn `PREPROCESS_MODE` rồi bấm **Run**.

```mermaid
flowchart LR
    A[CSV thô] --> B["Quy độ cao<br/>về mặt đất"] --> C["Giữ đoạn<br/>tải đã rời đất"] --> D["Lọc nhiễu,<br/>kiểm tra vật lý"] --> E["Tính nhãn moment<br/>từ mô hình động lực học"] --> F["Chia tập theo<br/>từng chuyến bay"]
    F ~~~ Z["&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"]
    style Z fill:none,stroke:none
```

- 🏷️ **Nhãn moment** là phần chênh giữa động lực học có tải thật và mô hình danh định ([`dynamics_torch.py`](Training/dynamics_torch.py)), nên không phụ thuộc bộ điều khiển lúc thu.
- 📥 **21 kênh đầu vào:** gia tốc, lực căng thanh treo đã trừ lực cản cánh quạt, tư thế, tốc độ góc, moment, lực đẩy, vận tốc, khối lượng tải ước lượng và chiều dài thanh.
- ✂️ **Chia tập:** 419 chuyến huấn luyện, 90 kiểm định, 90 kiểm tra. Mẫu của một chuyến không bao giờ nằm ở hai tập, và thống kê chuẩn hóa chỉ lấy từ tập huấn luyện.

## 4️⃣ Huấn luyện

📂 [`Training/train_tcn_v5.py`](Training/train_tcn_v5.py)

```mermaid
flowchart LR
    X["21 kênh<br/>125 Hz"] --> F["⚡ Nhánh nhanh<br/>0.5 giây gần nhất"]
    X --> S["🐢 Nhánh chậm<br/>5 giây gần nhất"]
    F --> M["Ghép hai nhánh<br/>+ khối lượng, chiều dài"]
    S --> M
    M --> R["📍 Độ lệch điểm treo"]
    M --> W["👁️ Góc và tốc độ góc lắc"]
    R --> T["💪 Moment bù<br/>= độ lệch × lực căng + phần dư nhỏ"]
    X -. lực căng .-> T
    T ~~~ Z["&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"]
    style Z fill:none,stroke:none
```

Mạng không đoán thẳng moment. Nó tìm **độ lệch điểm treo** trước, rồi nhân với lực căng theo đúng công thức cơ học. Nhờ vậy mạng vẫn làm được khi độ lệch vượt nhẹ ra ngoài vùng đã học.

| Trên tập kiểm tra (90 chuyến mạng chưa thấy) | |
|---|:-:|
| Sai số góc lắc (RMSE) | 0.61° |
| Giảm sai số moment so với không bù | 92.6 % |
| Sai số trung bình khi tìm điểm treo | khoảng 2 mm mỗi trục |
| Kích thước mạng | khoảng 166 nghìn tham số |

<div align="center">
<img src="docs/images/kq_huan_luyen.png" width="640" alt="Quá trình học trên tập kiểm định">
<br><sub>Quá trình học, đo trên tập kiểm định sau mỗi epoch.</sub>
</div>

🧪 **Thử ngoài vùng học** (lệch 0.10 đến 0.12 m, thanh treo không quá 2 m): sai số tìm điểm treo giảm từ 20.9 / 17.0 mm ở bản V4 còn **4.7 / 3.3 mm** ở V5 (trục x / y).

<details>
<summary>🔎 <b>Hàm mất mát vật lý có giúp không?</b> Kết quả đối chứng</summary>
<br>

V5 được huấn luyện hai lần, chỉ khác ở `W_PHYS`. Trong vùng học, có hàm vật lý thì điểm treo chính xác hơn (2.3 so với 3.9 mm, trục x) nhưng moment kém hơn một chút (92.6 so với 93.9 %). Ngoài vùng học, hai bản gần như nhau (4.7 so với 4.8 mm). Vì vậy bước tiến của V5 đến từ **dữ liệu rộng hơn**, không phải từ hàm mất mát vật lý. Mỗi bản mới chạy với một seed.

| Bản | `W_PHYS` | `OUTPUT_DIR` | `DEPLOY_DIR` |
|---|:-:|---|---|
| **V5** (bản bay chính) | `0.5` | `checkpoints_v5` | `Deploy/tcn_deploy_v5` |
| Đối chứng | `0.0` | `checkpoints_v5_nophys` | `Deploy/tcn_deploy_v5_nophys` |

File trong kho đang để cấu hình đối chứng. Muốn huấn luyện lại V5, sửa ba biến trên và đặt tên thư mục mới để không ghi đè checkpoint có sẵn.
</details>

## 5️⃣ Đưa mạng vào vòng điều khiển

Mạng được xuất sang ONNX dạng chạy từng mẫu, rồi chạy trong một node ROS 2: [`tcn_node_v5srgbsched.py`](WSL%20File/tcn_node_v5srgbsched.py), chọn bằng `tcn_model_select = 21`.

<div align="center">
<img src="docs/images/luong_du_lieu.png" width="720" alt="Luồng dữ liệu giữa Windows và WSL2">
</div>

Bản đầu tiên bay được nhưng làm **thân drone rung khi leo cao**. Đầu ra của mạng chưa được lọc nên bị cuốn vào vòng điều khiển. Thêm bộ lọc thông thấp 3 Hz cho giai đoạn cất cánh thì ở điểm treo lệch −0.10 m, mức rung giảm từ 67.5 còn 1.4 °/s:

<div align="center">
<img src="docs/images/kq_bo_loc.png" width="720" alt="Hiệu quả của bộ lọc">
</div>

## 6️⃣ Bay thực nghiệm với trạm điều khiển

📂 [`Ground_Station/app_main.py`](Ground_Station/app_main.py) là trạm điều khiển viết bằng PyQt5, dùng cùng mô hình [`Quad_Pay_SMC_Adaptive_TCN_GCS.slx`](Quad_Pay_SMC_Adaptive_TCN_GCS.slx).

<div align="center">
<img src="docs/images/gcs_bay_lo_trinh.png" width="860" alt="Màn hình bay của trạm điều khiển">
<br><sub>Màn hình bay ở chế độ chạy thử: chuyển động do app tự mô phỏng. Bản đồ © OpenStreetMap contributors.</sub>
</div>

| | Tính năng |
|:-:|---|
| 📍 | **Lộ trình:** bấm chuột phải lên bản đồ để đặt điểm. *Bay bám* đi thẳng qua từng điểm, *Bay mượt* đi theo đường cong |
| ♾️ | **Quỹ đạo có sẵn:** số 8, đồng hồ cát, vòng tròn hoặc elip, xoắn ốc |
| 🕹️ | **Hai cần ảo** hoặc phím W A S D và mũi tên, có giảm lắc cho tải |
| 🧭 | **Điều chỉnh tư thế:** mũi drone tự hướng theo đường bay |
| 📊 | **Theo dõi trực tiếp:** góc lắc của TCN và cảm biến khớp, phần moment do SMC và TCN gánh, điểm treo mà TCN tìm ra |
| 🛟 | **An toàn:** kiểm tra trước khi cất cánh, tự dừng giữ vị trí khi mất kết nối |

**Các bước bay:** nhập thông số tải ở góc phải → **Simulink** → đợi mô hình chạy rồi bấm **Gazebo** → đặt lộ trình → **Bay**. Hạ cánh xong, log tự lưu vào `matlab_simulink_log/`.

<div align="center">
<img src="docs/images/kq_bay_bam_bay_muot.png" width="720" alt="So sánh bay bám và bay mượt trên cùng bốn điểm">
<br><sub>Cùng bốn điểm bay, hai chế độ, mỗi chế độ một chuyến để minh họa. Mũi tên là hướng mũi drone.</sub>
</div>

## 7️⃣ Xem lại chuyến bay trong 3D

📂 [`Display_3D_Trajectory_fixed.html`](Display_3D_Trajectory_fixed.html) đọc log bằng trình duyệt: chọn cùng lúc file `.csv` và `.json` cùng tên.

<div align="center">
<img src="docs/images/display3d_quy_dao.png" width="49%" alt="Quỹ đạo 3D của drone và tải">
<img src="docs/images/display3d_bieu_do.png" width="49%" alt="Biểu đồ cảm biến ảo của TCN so với khớp thật">
</div>

- 🎬 Phát lại drone, thanh treo và tải, so với đường đặt.
- 📈 Các nhóm biểu đồ: cảm biến ảo, moment, vị trí, tư thế, vận tốc. RMSE và R² tính sẵn.
- 💾 Tải biểu đồ về dạng PNG để đưa vào báo cáo.

Trạm điều khiển cũng có trang **Nhật ký** với chức năng tương tự, tiện xem ngay sau khi hạ cánh:

<div align="center">
<img src="docs/images/gcs_xem_lai.png" width="49%" alt="Trang xem lại chuyến bay của trạm điều khiển">
<img src="docs/images/gcs_bieu_do.png" width="49%" alt="Biểu đồ trong trang nhật ký">
</div>

## ⚡ Dùng thử không cần mô phỏng

Kho có sẵn dữ liệu mẫu trong [`Sample_Data/`](Sample_Data). Tải kho về rồi chọn một trong ba cách:

| | Muốn xem | Làm thế nào |
|:-:|---|---|
| 🔍 | Dữ liệu thu thập | Mở `Dataset_Inspector.html`, chọn thư mục `Sample_Data/Dataset_V5_mini` (6 chuyến, mỗi loại quỹ đạo một chuyến) |
| 🎬 | Một chuyến bay thật trong mô phỏng | Mở `Display_3D_Trajectory_fixed.html`, chọn hai file trong `Sample_Data/Chuyen_bay_mau` |
| 🎮 | Trạm điều khiển | `pip install PyQt5 numpy scipy`, đổi `"demo": 0` thành `1` trong `Ground_Station/config.json`, chạy `app_main.py` |

Sáu chuyến mẫu chỉ để làm quen với giao diện. Muốn đánh giá độ cân bằng của dữ liệu thì cần cả bộ 600 chuyến.

## 🛠️ Cài đặt để bay mô phỏng

<details>
<summary><b>Xem các bước</b></summary>
<br>

**Máy tính:** Windows 11 và WSL2 `Ubuntu-22.04`. Dự án được phát triển trên GPU RTX 4060 Laptop.

| Nơi cài | Phần mềm |
|---|---|
| Windows | MATLAB / Simulink R2024a (có ROS Toolbox), Python 3.9 với `matlabengine`, `PyQt5`, `numpy`, `scipy` |
| Windows, để huấn luyện | Python 3.10 với `torch`, `numpy`, `scipy`, `pandas`, `matplotlib`, `onnx`, `onnxruntime` |
| WSL2 | ROS 2 Humble, `px4_msgs`, `ros_gz_bridge`, Micro XRCE-DDS Agent, PX4-Autopilot v1.14, `onnxruntime` |

**1. Chép sang WSL2**

| Từ kho | Đến |
|---|---|
| `WSL File/px4_matlab_bridge.py` | `~/` |
| `WSL File/gcs_gateway.py` và các file `tcn_node_v3.py`, `tcn_node_v4*.py`, `tcn_node_v5*.py` | `~/Tcn_px4_ws/` |
| `Deploy/tcn_deploy_v5/` | `~/Tcn_px4_ws/` |

**2. Thêm mẫu drone vào PX4:** cần airframe `gz_x500_payload` (X500 có khớp cardan và tải treo). File airframe này **chưa có trong kho**. Còn `model.sdf` do [`update_x500_payload_sdf.m`](update_x500_payload_sdf.m) tự ghi theo thông số tải.

**3. Sửa đường dẫn:** tên máy WSL và thư mục PX4 đang ghi cố định trong `simulink_run_callbacks.m`, `tcn_run_callback.m` và các file `InitParam`.

**4. Chọn mô hình Simulink**

| File | Dùng khi |
|---|---|
| `Collect__Quad_Pay_SMC_Adaptive_TCN_V3.slx` | Thu thập dữ liệu V5 (đọc tham số từ `Collect__InitParam_V5.m`) |
| `Quad_Pay_SMC_Adaptive_TCN_V2.slx` | Bay thực nghiệm theo quỹ đạo định sẵn (`InitParam_v2.m`) |
| `Quad_Pay_SMC_Adaptive_TCN_GCS.slx` | Bay bằng trạm điều khiển (`InitParamGcs.m`) |

Số V2, V3 trong tên `.slx` là phiên bản mô hình Simulink, không phải phiên bản mạng. Cả ba đều phục vụ TCN V5.
</details>

## 📁 Cấu trúc thư mục

```text
📦 Quadcopter-with-payload-cardan
├── 🛰️ Collect_data_v5/        thu thập dữ liệu tự động (v1, v2: các bản cũ)
├── 🧠 Training/               tiền xử lý, huấn luyện, mô hình động lực học
│   ├── checkpoints_v5/        mạng V5 đã huấn luyện, lịch sử và biểu đồ
│   └── norm_dataset_v5/       thống kê chuẩn hóa
├── 📦 Deploy/                 mạng đã đóng gói để bay (ONNX + cấu hình)
├── 🐧 WSL File/               node TCN, cầu nối PX4, cổng kết nối trạm điều khiển
├── 🎮 Ground_Station/         trạm điều khiển
├── 📐 *.slx, *.m              bộ điều khiển SMC và tham số
├── 🔍 Dataset_Inspector.html  kiểm tra bộ dữ liệu
├── 🎬 Display_3D_Trajectory_fixed.html   xem lại chuyến bay
├── 🧪 Sample_Data/            dữ liệu mẫu để dùng thử
├── 📊 claude_tool/            script phân tích các đợt bay
└── 📚 docs/                   hình ảnh và ghi chép thực nghiệm
```

💽 Bộ dữ liệu V5 đầy đủ nặng khoảng 2.4 GB nên không nằm trong kho. Cần dùng thì mở một [Issue](../../issues).

## ⚠️ Giới hạn

- 🖥️ Mọi kết quả đều là **mô phỏng** PX4 SITL với Gazebo, chưa bay trên drone thật.
- 🍓 Chưa đo tốc độ chạy trên Raspberry Pi 4.
- 📏 Mạng học với điểm treo lệch tối đa 0.10 m và thanh treo 0.5 đến 2.0 m. Các chuyến bay ở 0.12 và 0.14 m là ngoài vùng học.
- 🎐 Đã thử dùng góc lắc ước lượng để dập lắc chủ động nhưng không thành công: hệ số nhỏ thì không có tác dụng, hệ số lớn thì tải lắc mạnh hơn.

---

<div align="center">
<sub>Đồ án môn Robot và Trí tuệ nhân tạo • Các phiên bản mạng V1 đến V3 vẫn được giữ trong kho để đối chiếu</sub>
</div>
