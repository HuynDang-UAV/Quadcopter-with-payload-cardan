# Nhật ký thí nghiệm (tóm tắt đến 2026-12-14)

Đây là bản rút gọn của mục kết quả trong `CLAUDE.md`. Số liệu: trung bình ± độ lệch chuẩn, kiểm định Welch hai phía nếu
không ghi khác. Log gốc (`matlab_simulink_log/<ngày>/*.csv`) không nằm trong kho; bảng tổng hợp theo chuyến nằm ở
`claude_tool/compare_out/`. Mô hình/node dùng cho từng khoảng giờ: `matlab_simulink_log/VERSION_LOG.md`.

Quy ước: **B0** = SMC tư thế không bù; **B0 + I** = có tích phân; "sai số tĩnh" = trung bình `|sp - att|` ở phần muộn
của chuyến; "đỉnh cất cánh" = max `|roll|, |pitch|` cả chuyến (xảy ra 2-5 s sau khi tải rời đất).

## 1. Dữ liệu và mô hình

| Mục | Nội dung |
|---|---|
| Collect V1 | 1350 file, 12,8 giờ lõi, mạnh (tốc độ P95 tới 4,2 m/s), 49 % đồng tâm (hệ quả lỗi cũ), không đều theo L, lx, ly |
| Collect V2 | 720 file, 9,05 giờ lõi, hiền (tốc độ tối đa 2,7 m/s), phân bố mp, L, lx, ly đều (KS p 0,19-0,55) |
| Merge V3 | 1377 file gộp từ V1 + V2 bằng `Dataset_Inspector.html` mục 7 (TVD tới đích 18,9 % xuống 12,1 %) |
| Phát hiện gốc | Đầu vào `T_psi` chứa lực kéo rotor `-c_d v` (c_d ≈ 0,21 N/(m/s), khớp SDF 0,204): mô hình cũ học "tốc độ = swing" |
| Sửa | v3: `T_psi + c_d v` và 2 kênh vận tốc; drag fit 0,199 so với vật lý 0,204, v giải thích 93,1 % phần dư |

Ablation offline (seed 42, 35 epoch, tập kiểm tra chung): A0 (công thức v2) 1,41°, A1 (+drag) 1,29°, A2 (+mask sp) 1,44°,
A3 (cả hai) 1,29°. Giả thuyết H1 (drag) được ủng hộ; H3 (mask `sp`) không đổi sai số góc và tốn ~10 % sai số mô-men offline.
Một seed, chỉ là sàng lọc; kết quả cuối cần ≥ 3 seed.

## 2. Các chiến dịch bay

### E0 (2026-12-09): B0 so với V1, 5 + 5 xen kẽ, mp 0,5, L 1, lx = 0,02, ly = -0,02
Lệch vị trí 1,69 xuống 0,90 m; sai số tĩnh 6,36° xuống 3,36°; cross-track 1,02 xuống 0,52 m; swing không đổi (p > 0,05).
Cơ chế: mô-men tĩnh của V1 do giá trị DC của `sp_roll/sp_pitch` quyết định, tức bộ bù hoạt động như bộ khuếch đại tỉ lệ,
không phải bộ ước lượng mô-men móc.

### E1 (2026-12-10): hourglass 3D, mp 0,8, L 2, tốc độ trung bình 3 m/s
Lệch tâm: cross-track 5,11 xuống 0,92 m (-82 %, p = 4e-5), sai số tĩnh 14,9° xuống 3,4°. Đồng tâm (n = 3): 0,55 xuống 0,37 m
(p = 0,10, dưới ngưỡng n ≥ 5). Lỗi của V1: sai số swing ≈ -1,45°/(m/s) theo vx (R² 0,94-0,97), nguyên nhân là lực kéo rotor.
Kết quả âm: TCN tăng swing ở băng tần cộng hưởng 0,25-0,9 Hz (x3,1 ở đồng tâm).

### V2-a với bộ lọc (2026-12-09 tối)
`sp_eff = sp + tau_c/G` không lọc là hồi tiếp dương với độ lợi vòng +0,68 và gây mất ổn định; lọc thông thấp 5 s trước khi chia
cho G giữ phục hồi DC và giảm độ lợi nhanh về 0,06. Cross-track 0,20 m (B0 1,02; V1 0,52), n = 3.

### E2-E3 (2026-12-13): 5 mô hình so với B0, xen kẽ theo chu kỳ, 52 chuyến
Sai số tĩnh (độ), B0 so với v2 / v2d / V3 / GRU:

| Kịch bản | B0 | v2 | v2d | V3 | GRU |
|---|---|---|---|---|---|
| S1: mp 0,8, L 2, lx = ly = +0,03 | 20,0 | 3,49 | 3,82 | 4,31 | 4,95 |
| S2: mp 0,5, L 1, lx -0,04, ly +0,04 | 12,9 | 2,54 | 3,36 | 3,63 | 3,93 |
| S3: đồng tâm | 2,67 | 2,34 | 2,04 | 2,82 | 2,72 |

Thứ tự v2 < v2d < V3 < GRU theo kích cỡ mô-men bù được cấp. Ước lượng swing online: V3 0,24-0,48°, GRU 0,37-0,38° so với
v2/v2d 3,3-5,0° (v2 kém hơn dự đoán bằng 0 khi tải chỉ lắc 3°). **Kết quả âm S3:** khi đồng tâm, AI tăng swing thật
2,51° lên 2,89-3,29° (+15 đến +31 %), do phần động của `tau_c`.

### E4 (2026-12-13 đêm): khởi động nhanh H6 và v3a
Rút ngắn ba độ trễ (giữ node 1 s, fade-in 2 s, ramp cổng 5 s) xuống 0,5 s, 0,5 s, 1 s: t50 của `tau_c` 4,06 xuống 0,99 s
(p = 1e-6); sai số tĩnh 10 s đầu sau khi tải rời đất 7,25° xuống 5,56° (p = 6e-5); H6 không bị bác bỏ. v3a: sai số tĩnh 3,63°
(tương đương v2), nhưng swing 4,14° và đỉnh cất cánh 14,95° cao hơn các mô hình khác (p ≤ 0,009).

### Quét lệch tâm với v3a_fast (2026-12-14 sáng)
Trạng thái xác lập tuyến tính theo lệch tâm; ở (-0,06, +0,06) lật 3/3 sau 4,9-9,7 s khi cất cánh. Nguyên nhân chưa tách được.

### E5 (2026-12-14): tích phân tư thế, TCN tắt, 14 chuyến
Đồng tâm: sai số tĩnh B0 2,67° xuống 1,63° (ki 4) và 1,02° (ki 8). Lệch tâm 0,05 (ki 8, n = 5): 0,60 ± 0,03°, mô-men tư thế 0,484
N·m (tích phân gánh toàn bộ mô-men móc). ki 16 (n = 1) kém hơn ki 8: vòng gần mode chậm kém giảm chấn. Tích phân đơn thuần
thắng mọi biến thể TCN về sai số tĩnh, nhưng không xử lý được giai đoạn cất cánh.

### E6 (2026-12-14 chiều): B0 + I so với TCN + I, ki 8
Tại +0,05 (n = 5 mỗi nhóm):

| Nhóm | Sai số tĩnh | Đỉnh cất cánh | Swing thật RMS | Lệch vị trí |
|---|---|---|---|---|
| B0 + I | 0,77 ± 0,02° | 28,8 ± 1,8° | 2,54° | 0,87 m |
| tcn_v2_fast + I (gain 0,9) | 2,43 ± 0,32° | 13,8 ± 0,3° | 3,43° | 1,15 m |
| tcn_v3a_fast + I (gain 0,9) | 10,0 ± 0,6° | 17,1 ± 1,4° | 10,2° | 4,6 m |

B0 + I tại +0,06: 0/3 lật; tại +0,08: **3/3 lật**. Gain 0,9 khiến `tcn_tau_y` trôi 0,18 xuống 0,85 N·m trong khi mô-men tổng cần
giữ nguyên, tích phân bù ngược lại. Giả thuyết: hồi tiếp dương qua `tau_raw`.

### E7-E8 (2026-12-14 tối): +0,08, xen kẽ và quét gain
| Nhóm tại +0,08 | n | Thất bại | Sai số tĩnh | Đỉnh cất cánh |
|---|---|---|---|---|
| B0 + I, ki 8 | 10 | **10/10** | - | 100-180° |
| B0 + I, ki 16 | 4 | 4/4 | 17,4° | 123-180° |
| TCN + I, gain 0,3 | 5 | 4/5 | 6,5° | 49-177° |
| TCN + I, gain 0,5 | 10 | **0/10** | 2,83 ± 0,06° | 32,0 ± 1,3° |
| TCN + I, gain 0,7 | 3 | 0/3 | 1,06 ± 0,18° | 41,6 ± 10,4° |

Cặp xen kẽ E8 (5 so với 5): p = 0,008 (Fisher). Gộp 10 chuyến: p ≈ 1e-5. Độ trôi đầu ra thô: 0,12-0,13 N·m (gain 0,3 và 0,5),
0,11-0,20 (gain 0,7), 0,60-0,63 (gain 0,9, E6 ở +0,05). Cửa sổ gain dùng được với lõi v2c: 0,5-0,7.

## 3. Giới hạn đã biết

- Nhiều khối bay không xen kẽ (E4-E7; quét gain E8 chỉ xen kẽ ở cặp B/T); gain 0,7 chỉ n = 3.
- Mới có một lõi TCN (v2c) được thử ở vòng có tích phân; gain 0,9 ở +0,08 chưa bay.
- Cơ chế trôi (hồi tiếp qua `tau_raw`) là giả thuyết, chưa cô lập.
- Mô phỏng SITL (Gazebo + PX4); chưa có thí nghiệm phần cứng.
- Dữ liệu huấn luyện thu bằng SMC không có tích phân; dữ liệu có tích phân và đoạn cất cánh lệch tâm lớn chưa có.
- Thư mục log của ngày 2026-12-12 hiện rỗng, nên các chuyến E2 đầu tiên không còn trên đĩa.
